"""After pre-review: synthetic checks and explicitly untrained real-data smoke, no fit."""
from common import *
import numpy as np
import torch
import subprocess,math
import engine,diffusion,driver
class Untrained(diffusion.Predictor):
 def __init__(self,data,budget):
  self.data=data;self.seed=20261004;self.budget=budget;self.version='UNTRAINED_SMOKE';torch.manual_seed(self.seed);self.model=diffusion.JointDenoiser().eval()
  z=np.load(HERE/'prepared_diffusion.npz');self.cm=z['cm'];self.cs=z['cs'];self.ym=z['ym'];self.ys=z['ys'];self.meta={'checkpoint_sha256':'UNTRAINED_RANDOM_INITIALIZATION_NO_FIT'};self.denoising_calls=0;self.generated_samples=0
 def predict(self,j,cache=False):return super().predict(j,False)
class FaultPolicy:
 forward_cost=0
 def __init__(self,hold):self.hold=hold;self.trace=[]
 def target(self,obs,market_scaled):
  if self.decision_j==self.first:target=np.full(30,.5/30)
  elif self.hold:raise engine.PolicyHold('Injected optimizer failure')
  else:target=np.zeros(30)
  self.trace.append({'date':str(self.data.days[self.decision_j]),'submitted_target':target.tolist()});return target
def arithmetic(folder):
 rows=read(folder/'rounds.json')
 for r in rows:
  gross=math.fsum(abs(float(q))*float(p) for q,p in zip(r['delta'],r['prices_raw']));fee=.001*gross
  cash=r['cash_before']-math.fsum(float(q)*float(p) for q,p in zip(r['delta'],r['prices_raw']))-fee
  end=cash+math.fsum(float(q)*float(p) for q,p in zip(r['shares'],r['endpoint_prices_used']))
  assert abs(cash-r['cash'])<1e-6 and abs(fee-r['fee'])<1e-6 and abs(end-r['end_nav'])<1e-6
 return len(rows)
def main():
 b=Budget();b.sync();approval=read(HERE/'pre_review_approval.json')
 for n,h in approval['code'].items():assert sha(HERE/n)==h
 assert not (HERE/'preflight_verification.json').exists(),'No replay'
 d=engine.Data();rng=np.random.default_rng(551);prior=rng.normal(0,.02,(30,30));samples=rng.normal(.001,.02,(64,30));raw,info=diffusion.allocate(samples,prior,np.zeros(30));assert raw is not None and raw.min()>=0 and raw.max()<=.3 and raw.sum()<=1+1e-12
 w=diffusion.blend(np.zeros(30),raw);assert np.allclose(w,.25*raw)
 c,q,delta,gross,fee=engine._rebalance(1e6,np.zeros(30),np.full(30,100.),w);assert abs(c+sum(q*100)-(1e6-fee))<1e-6
 days=driver.calendar(d)['2024_01'][:2];pred=Untrained(d,b)
 smoke=driver.account(d,'D_UNTRAINED_SMOKE',20261004,'smoke',days,diffusion.DiffusionPolicy(d,pred,days),b);arithmetic(HERE/'accounts'/smoke['name'])
 emp=driver.account(d,'EMP_SMOKE',0,'smoke',days,diffusion.DiffusionPolicy(d,None,days,True),b);arithmetic(HERE/'accounts'/emp['name'])
 fixtures=[]
 for hold in [True,False]:
  policy=FaultPolicy(hold);policy.first=int(np.flatnonzero(d.days==days[0])[0]);name='FAULT_OPTIMIZER_HOLD' if hold else 'FAULT_TARGET_CASH'
  result=driver.account(d,name,0,'fixture',days,policy,b,name=name);arithmetic(HERE/'accounts'/name);fixtures.append(result)
 rows=read(HERE/'accounts/FAULT_OPTIMIZER_HOLD/rounds.json');r1=[r for r in rows if r['decision_cutoff'] is not None]
 assert r1[1]['status']=='OPTIMIZATION_FAILED_HOLD' and r1[1]['fee']==0 and r1[1]['shares']==r1[1]['shares_before']
 cashrows=read(HERE/'accounts/FAULT_TARGET_CASH/rounds.json');cashr1=[r for r in cashrows if r['decision_cutoff'] is not None]
 assert cashr1[1]['status']=='REBALANCED' and cashr1[1]['fee']>0 and sum(cashr1[1]['shares'])==0
 # Durable process-level claim before potential account execution; never retry UNKNOWN.
 ops=HERE/'operations_restart';ops.mkdir();script=ops/'claim.py'
 script.write_text("from pathlib import Path\nimport sys,json,os,fcntl\np=Path(sys.argv[1])\nwith p.with_suffix('.lock').open('a+') as f:\n fcntl.flock(f,fcntl.LOCK_EX)\n if p.exists(): print('DUPLICATE_OR_UNKNOWN_BLOCKED');raise SystemExit(0)\n p.write_text(json.dumps({'status':'PENDING'}))\n if sys.argv[2]=='crash':os._exit(17)\n p.write_text(json.dumps({'status':'DONE'}));print('CLAIMED_ONCE')\n")
 events=[]
 for filename,mode in [('done.json','normal'),('done.json','normal'),('pending.json','crash'),('pending.json','normal')]:
  p=subprocess.run([sys.executable,str(script),str(ops/filename),mode],capture_output=True,text=True);events.append({'file':filename,'mode':mode,'returncode':p.returncode,'stdout':p.stdout.strip()})
 assert events[0]['stdout']=='CLAIMED_ONCE' and events[1]['stdout']=='DUPLICATE_OR_UNKNOWN_BLOCKED' and events[2]['returncode']==17 and events[3]['stdout']=='DUPLICATE_OR_UNKNOWN_BLOCKED'
 try:engine.run_account(d,'FAULT_OPTIMIZER_HOLD',None,days,b)
 except FileExistsError:duplicate=True
 else:duplicate=False
 assert duplicate
 dump(HERE/'operations_verification.json',{'status':'PASS','optimizer_failure_actual_engine_HOLD':True,'cash_target_sells_distinct':True,'duplicate_account_replay_blocked':True,'restart_claim_events':events,'scope':'local engine and durable process claim; no broker/live authentication/execute-before-ACK reconciliation claim','new_accounts':2,'financial_model_calls':0})
 dump(HERE/'preflight_verification.json',{'status':'PASS','synthetic_constraints_and_fee_NAV':True,'real_data_smoke_accounts':2,'smoke_diffusion':'actual untrained random-initialized joint architecture, no fit/no performance evidence','smoke_sampling_origins':4,'new_fit_attempts':0,'operations_fixtures':2,'new_LLM_calls':0})
 b.sync();print('PREFLIGHT_PASS',flush=True)
if __name__=='__main__':main()
