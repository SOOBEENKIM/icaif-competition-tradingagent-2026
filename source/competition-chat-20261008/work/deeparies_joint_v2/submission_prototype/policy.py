"""Private DeepAries hybrid runtime. Decisions see completed input bars only."""
from pathlib import Path
import argparse,json,numpy as np,pandas as pd,torch
from hybrid_joint import HybridJoint
from joint_model import HD
from model import DURATIONS
from base_optimizer import optimize,constrained,SYMBOLS
ROOT=Path(__file__).resolve().parent
class Agent:
 def __init__(self,name='deeparies_hybrid'):
  if name!='deeparies_hybrid':raise ValueError('Unknown policy')
  self.name=name;self.first=True;self.peak=1e6;self.next_clock=-1;self.cache={};self.config=json.loads((ROOT/'model_config.json').read_text());torch.set_num_threads(4)
  self.model=HybridJoint();self.model.load_state_dict(torch.load(ROOT/'model.pt',map_location='cpu',weights_only=True));self.model.eval()
 @torch.inference_mode()
 def decide(self,o):
  px=np.asarray(o['known_prices'],float);q=np.asarray(o['shares'],float);cash=float(o['cash']);deadline=pd.Timestamp(o['decision_cutoff_utc_exclusive']);asof=pd.Timestamp(o['as_of'])
  if px.shape!=(30,) or q.shape!=(30,) or not np.isfinite(px).all() or not np.isfinite(q).all() or px.min()<=0 or q.min()<0 or not np.isfinite(cash) or cash<0:raise ValueError('Invalid account/input')
  if asof>=deadline or any(pd.Timestamp(t)>=deadline for t in o['known_bar_ends_utc']):raise ValueError('Input cutoff violated')
  nav=float(cash+q@px);current=q*px/nav;self.peak=max(self.peak,nav);clock=int(o.get('decision_clock',0));detail={}
  if self.config['mode']=='learned' and clock<self.next_clock:return dict(action='HOLD',weights=None,cash_weight=None,known_nav=nav,detail=dict(reason='learned_holding_interval',next_clock=self.next_clock))
  st=np.column_stack([np.r_[current,cash/nav],np.full(31,cash/nav),np.full(31,1-nav/self.peak),np.full(31,np.log(nav/1e6))]).astype('float32');day=o['session_date'];m=np.asarray(o['joint_metadata'],np.float32);x=np.asarray(o['deep_X'],np.float32);ex=np.asarray(o['hourly_intraday'],np.float32)
  if x.shape!=(31,20,6) or m.shape!=(30,10) or ex.shape!=(31,6) or not all(np.isfinite(v).all() for v in (x,m,ex)):raise ValueError('Invalid model features')
  if o['daily_last_session']>=day:raise ValueError('Same-day close forbidden')
  identity=(day,__import__('hashlib').sha256(x.tobytes()+m.tobytes()).hexdigest())
  if identity not in self.cache:
   self.cache={identity:self.model.encoder(torch.from_numpy(x)[None],torch.from_numpy(m)[None])}
  z,p=self.cache[identity];f=torch.zeros((1,31,147));f[:,:30,:128]=z;f[:,:30,128:131]=p;f[:,:30,131:141]=torch.from_numpy(m);f[:,:,141:147]=torch.from_numpy(ex);logits,v=self.model.heads(f,torch.from_numpy(st)[None]);a=torch.zeros(1,dtype=torch.long) if self.config['mode']=='round_cost' else logits.argmax(1);_,_,mu,sd=self.model.heads(f,torch.from_numpy(st)[None],a)
  cov=self.model.statistical_cov.numpy()*HD[int(a)]/20;w,detail=optimize(mu[0].numpy(),cov,current,self.config['risk'],self.config['budget']);self.next_clock=clock+DURATIONS[int(a)];self.first=False
  detail.update(reason='conditional_learned_return_and_cost_optimizer',selected_interval=DURATIONS[int(a)],interval_execution_mode=self.config['mode'],predicted_returns=mu[0].tolist(),neural_residual_strength=float(torch.sigmoid(self.model.reliability[[0,0,1,2][int(a)]])),no_daily_frequency_rule=True,no_notional_threshold=True,next_clock=self.next_clock)
  return dict(action='HOLD' if w is None else 'TRADE',weights=None if w is None else dict(zip(SYMBOLS,w.tolist())),cash_weight=None if w is None else float(1-w.sum()),known_nav=nav,detail=detail)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--observation',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args();answer=Agent().decide(json.loads(args.observation.read_text()));args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(answer,ensure_ascii=False,indent=2)+'\n')
