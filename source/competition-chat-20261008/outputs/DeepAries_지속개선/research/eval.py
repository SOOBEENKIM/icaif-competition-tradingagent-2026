from pathlib import Path
import sys,json,argparse,contextlib,io
import numpy as np,pandas as pd,torch
H=Path(__file__).resolve().parent;R=H.parents[1];sys.path.insert(0,str(R/'outputs/ICAIF2026_모의대회/agent'))
import replay
from policy import SYMBOLS,optimize
from model import DURATIONS
from joint import Joint,state,HD
from features import metadata
BASE=R/'outputs/ICAIF2026_모의대회'
class Adapter:
 def __init__(self,name,model,meta,force=None,alpha=None,risk=1.):
  self.name=name;self.model=model;self.meta=meta;self.force=force;self.alpha=alpha;self.risk=risk;self.peak=1e6;self.cache={};self.next=-1;self.counter=0
 @torch.inference_mode()
 def decide(self,o):
  currentclock=clock[o['round_id']];px=np.asarray(o['known_prices']);q=np.asarray(o['shares']);cash=o['cash'];st,current,self.peak=state(cash,q,px,self.peak);nav=float(cash+q@px)
  if currentclock<self.next:return dict(action='HOLD',weights=None,cash_weight=None,known_nav=nav,detail=dict(reason='learned_holding_interval',next_clock=self.next))
  day=o['session_date'];m=self.meta[day]
  if day not in self.cache:
   z,p=self.model.encoder(torch.tensor(o['deep_X'],dtype=torch.float32)[None],torch.tensor(m)[None]);self.cache[day]=(z,p)
  z,p=self.cache[day];f=torch.zeros((1,31,147));f[:,:30,:128]=z;f[:,:30,128:131]=p;f[:,:30,131:141]=torch.tensor(m);f[:,:,141:147]=torch.tensor(o['hourly_intraday'])
  logits,values=self.model.heads(f,torch.tensor(st)[None]);a=logits.argmax(1) if self.force is None else torch.tensor([self.force]);_,_,mu,sd=self.model.heads(f,torch.tensor(st)[None],a)
  if self.alpha is not None:
   k=[0,0,1,2][int(a)];prior=self.model.encoder.prior[:,k];mu=((1-self.alpha)*prior+self.alpha*p[0,:,k])*np.sqrt(HD[int(a)]);mu=mu[None]
  cov=self.model.statistical_cov.numpy()*HD[int(a)]/20 if hasattr(self.model,'statistical_cov') else LedoitWolf().fit(np.asarray(o['past_log_returns'])).covariance_*HD[int(a)]
  w,d=optimize(mu[0].numpy(),cov,current,self.risk,getattr(self.model,'allocation_budget',.95));self.next=currentclock+DURATIONS[int(a)];d.update(selected_interval=DURATIONS[int(a)],interval_probabilities=logits.softmax(-1)[0].tolist(),predicted_returns=mu[0].tolist(),next_clock=self.next,no_daily_frequency_rule=True)
  return dict(action='HOLD' if w is None else 'TRADE',weights=None if w is None else dict(zip(SYMBOLS,w.tolist())),cash_weight=None if w is None else float(1-w.sum()),known_nav=nav,detail=d)
from sklearn.covariance import LedoitWolf
clock={}
def load():
 global clock
 snaps=json.loads((H/'mock/snapshots.json').read_text());sch=replay.rows(replay.DATA/'round_schedule.jsonl');clock={r['round_id']:i for i,r in enumerate(sch)}
 e={};c={}
 for r in replay.rows(replay.BULK/'evaluation_future_pricestore/exactexecutionpanel.jsonl'):
  if r['status']=='success' and r['price_open_1m'] is not None:e.setdefault(r['round_id'],{})[r['symbol']]=r['price_open_1m']
 for r in replay.rows(replay.BULK/'evaluation_future_pricestore/sessionclosepanel.jsonl'):c.setdefault(r['session_date'],{})[r['symbol']]=r['vendor_daily_close']
 complete=[r for r in sch if len(e.get(r['round_id'],{}))==30];scenarios={k:[r for r in complete if (k!='complete_11_sessions' or r['session_date']>='2026-09-23')] for k in ['complete_11_sessions','15_sessions_one_round_cancelled']}
 meta={o['session_date']:np.asarray(o['joint_metadata'],np.float32) for o in snaps.values()}
 return scenarios,e,c,snaps,meta

def run(model,name,meta,force=None,alpha=None,risk=1.):
 scenarios,e,c,snaps,_=load();replay.OUT=H/'mock';replay.Agent=lambda n:Adapter(n,model,meta,force,alpha,risk);records=[]
 for scenario,schedule in scenarios.items():
  with contextlib.redirect_stdout(io.StringIO()):r=replay.account(name,scenario,schedule,e,c,snaps)
  controls=json.loads((BASE/'results.json').read_text())['accounts'];group=[v for v in controls if v['scenario']==scenario and v['policy'] in ['cash','equal31_buy_hold','diffolio_LW_RISK25','training_prior_risk_1_budget95']]+[r];rank=replay.rank(group);r['five_cohort_rank']=rank;r['position']=next(i+1 for i,v in enumerate(rank) if v['policy']==name);records.append(r)
 replay.dump(H/'mock'/f'{name}.json',records);print(json.dumps([dict(policy=name,scenario=r['scenario'],cumulative_return=r['cumulative_return'],sharpe_ratio=r['sharpe_ratio'],maximum_drawdown=r['maximum_drawdown'],turnover=r['turnover'],position=r['position']) for r in records]),flush=True);return records
if __name__=='__main__':
 pa=argparse.ArgumentParser();pa.add_argument('--checkpoint');pa.add_argument('--seed',type=int,default=20261010);pa.add_argument('--budget',type=float);pa.add_argument('--force',type=int);args=pa.parse_args();torch.set_num_threads(4);model=Joint()
 if args.checkpoint:
  ck=torch.load(args.checkpoint,weights_only=False)
  if ck.get('prior_anchor'):
   from hybrid_joint import HybridJoint
   model=HybridJoint()
  model.load_state_dict(ck['state_dict']);model.allocation_budget=ck.get('budget',.95)
  if ck.get('round_cost') and args.force is None:args.force=0
 else:model.encoder.load_state_dict(torch.load(H/f'fits/forecast_{args.seed}/checkpoint.pt',weights_only=False)['state_dict'])
 if args.budget is not None:model.allocation_budget=args.budget
 model.eval();_,_,_,_,meta=load()
 if args.checkpoint:run(model,'joint_'+Path(args.checkpoint).parent.name+'_'+Path(args.checkpoint).stem+('_budget'+str(args.budget) if args.budget is not None else '')+('_force'+str(args.force) if args.force is not None else ''),meta,force=args.force)
 else:
  for a in (0.,.1,.25,.5,1.):
   for force in (2,3):run(model,f'forecast_{args.seed}_alpha{a:g}_duration{DURATIONS[force]}',meta,force=force,alpha=a)
