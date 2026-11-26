"""Explicit DeepAries/statistical hybrid. Static alpha ablation kept separate."""
import json,sys,argparse,contextlib,io
from pathlib import Path
import numpy as np,torch
from eval import load,run,Adapter,H,R,Joint,HD,DURATIONS,state,SYMBOLS,optimize
import eval as ev
from sklearn.covariance import LedoitWolf
P=json.loads((R/'outputs/ICAIF2026_모의대회/agent/prior.json').read_text());PRIOR=np.array(P['mean']);COV=np.array(P['covariance']);
class HybridAdapter(Adapter):
 @torch.inference_mode()
 def decide(self,o):
  currentclock=ev.clock[o['round_id']];px=np.asarray(o['known_prices']);q=np.asarray(o['shares']);cash=o['cash'];st,current,self.peak=state(cash,q,px,self.peak);nav=float(cash+q@px)
  if currentclock<self.next:return dict(action='HOLD',weights=None,cash_weight=None,known_nav=nav,detail=dict(reason='learned_holding_interval',next_clock=self.next))
  day=o['session_date'];m=self.meta[day]
  if day not in self.cache:
   z,p=self.model.encoder(torch.tensor(o['deep_X'],dtype=torch.float32)[None],torch.tensor(m)[None]);self.cache[day]=(z,p)
  z,p=self.cache[day];f=torch.zeros((1,31,147));f[:,:30,:128]=z;f[:,:30,128:131]=p;f[:,:30,131:141]=torch.tensor(m);f[:,:,141:147]=torch.tensor(o['hourly_intraday']);logits,v=self.model.heads(f,torch.tensor(st)[None]);a=int(logits.argmax(1)) if self.force is None else self.force
  k=[0,0,1,2][a];delta=(p[0,:,k]-self.model.encoder.prior[:,k]).numpy()*np.sqrt(HD[a]);mu=PRIOR*HD[a]/20+self.alpha*delta
  cov=COV*HD[a]/20;w,d=optimize(mu,cov,current,self.risk,.95);self.next=currentclock+DURATIONS[a]
  d.update(selected_interval=DURATIONS[a],interval_probabilities=logits.softmax(-1)[0].tolist(),neural_residual_coefficient=self.alpha,neural_residual=delta.tolist(),predicted_returns=mu.tolist(),hybrid_statistical_prior=True,neural_backbone='DeepAries20_iTransformer_cross_stock',next_clock=self.next)
  return dict(action='HOLD' if w is None else 'TRADE',weights=None if w is None else dict(zip(SYMBOLS,w.tolist())),cash_weight=None if w is None else float(1-w.sum()),known_nav=nav,detail=d)

def main():
 pa=argparse.ArgumentParser();pa.add_argument('--checkpoint',default=str(H/'fits/joint_20261010_risk1/epoch_64.pt'));args=pa.parse_args();torch.set_num_threads(4);model=Joint();model.load_state_dict(torch.load(args.checkpoint,weights_only=False)['state_dict']);model.eval();scenarios,e,c,snaps,meta=load();ev.replay.OUT=H/'mock';results=[]
 for alpha in (0.,.05,.1,.25,.5,1.):
  for force in (None,):
   name=f'hybrid_epoch{Path(args.checkpoint).stem}_alpha{alpha:g}_learned';ev.replay.Agent=lambda n:HybridAdapter(n,model,meta,force,alpha,1.)
   out=[]
   for scenario,schedule in scenarios.items():
    with contextlib.redirect_stdout(io.StringIO()):r=ev.replay.account(name,scenario,schedule,e,c,snaps)
    controls=json.loads((ev.BASE/'results.json').read_text())['accounts'];group=[v for v in controls if v['scenario']==scenario and v['policy'] in ['cash','equal31_buy_hold','diffolio_LW_RISK25','training_prior_risk_1_budget95']]+[r];rank=ev.replay.rank(group);r['five_cohort_rank']=rank;r['position']=next(i+1 for i,v in enumerate(rank) if v['policy']==name);out.append(r)
   ev.replay.dump(H/'mock'/f'{name}.json',out);results.extend(out);print(json.dumps([dict(policy=name,scenario=r['scenario'],cumulative_return=r['cumulative_return'],sharpe_ratio=r['sharpe_ratio'],maximum_drawdown=r['maximum_drawdown'],turnover=r['turnover'],position=r['position']) for r in out]),flush=True)
 ev.replay.dump(H/'hybrid_sweep.json',results)
if __name__=='__main__':main()
