"""Shared30stock+cash officialclock researchproxy ledger, originaldata read only."""
from pathlib import Path
import json,importlib.util,time
import numpy as np,pandas as pd
from common import H,R,Budget,write,sha,now
spec=importlib.util.spec_from_file_location('preserved_fee_ledger',R/'experiments/model_comparison_v1_20261003/ledger.py');feeledger=importlib.util.module_from_spec(spec);spec.loader.exec_module(feeledger)
from allocators_gradient import gop,bl,validate
from agent import decision
from risk_policy import risk_target, POLICY_MODELS
SIGNALS={}
_CACHE=None

def account(tag,days,weights=None,model=None,samples=None,fee=.001,control=None,stop_after=None,resume=False,policy='daily_full'):
 folder=H/'accounts'/tag
 if (folder/'sealed.json').exists():raise FileExistsError('Noduplicateaccount '+tag)
 if folder.exists() and not resume:raise FileExistsError('Partialaccount needs explicit resume '+tag)
 budget=Budget();budget.use('accounts',1,tag+(' resumed' if resume else ''));start=time.monotonic();folder.mkdir(parents=True,exist_ok=resume)
 def fingerprint(v):
  hh=__import__('hashlib').sha256()
  for d in days:
   hh.update(d.encode());a=None if v is None else v[d];hh.update(b'NONE' if a is None else np.ascontiguousarray(a).tobytes())
  return hh.hexdigest()
 identity={'days':list(days),'model':model,'fee':fee,'control':control,'policy':policy,'weights_hash':fingerprint(weights),'samples_hash':fingerprint(samples),'engine':sha(__file__),'allocator':sha(H/'allocators_gradient.py'),'agent':sha(H/'agent.py'),'risk_policy':sha(H/'risk_policy.py'),'original_risk_policy':sha(H/'original_risk_policy.py'),'signals_policy':sha(H/'signals.py'),'quotes':sha(H/'quotes.npz'),'features':sha(H/'features.npz'),'fee_ledger':sha(R/'experiments/model_comparison_v1_20261003/ledger.py')}
 if resume:assert json.loads((folder/'identity.json').read_text())==identity,'RESUME_IDENTITY_MISMATCH'
 else:write('accounts/'+tag+'/identity.json',identity)
 global _CACHE
 if _CACHE is None:
  quote_file=np.load(H/'quotes.npz');feature_file=np.load(H/'features.npz');z={key:quote_file[key] for key in quote_file.files};f={key:feature_file[key] for key in ['days','symbols','lastclose','valid','history']};quote_file.close();feature_file.close();_CACHE=(z,f)
 z,f=_CACHE;dates=np.asarray([s[:10] for s in z['times']]);indices=np.flatnonzero(np.isin(dates,days));syms=f['symbols'];q=np.zeros(30);cash=1000000.;rows=[];marks=[];targetpath={};failed=0
 daily_map={str(d):j for j,d in enumerate(f['days'])};last=np.full(30,np.nan);ages=np.zeros(30,int);begin=0
 if resume:
  state=json.loads((folder/'restart_state.json').read_text());q=np.asarray(state['shares']);cash=state['cash'];last=np.asarray(state['last'],float);ages=np.asarray(state['ages']);rows=state['rows'];marks=state['marks'];targetpath=state['targetpath'];failed=state['failed'];begin=state['next_position']
 def clean(x):
  if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
  if isinstance(x,list):return [clean(v) for v in x]
  if isinstance(x,(float,np.floating)):return float(x) if np.isfinite(x) else None
  if isinstance(x,np.integer):return int(x)
  return x
 def mark(i,field,update=True):
  nonlocal last,ages
  p=z['quotes'][i,:,field].copy();ok=np.isfinite(p)&(p>0);newages=np.where(ok,0,ages+1);newlast=np.where(ok,p,last);used=np.where(ok,p,np.where(newages<=35,newlast,np.nan));held=q!=0
  if update:last=newlast;ages=newages
  if not np.isfinite(used[held]).all():raise ArithmeticError('Missingheldmark')
  return p,used,float(cash+np.dot(q[held],used[held]))
 for pos in range(begin,len(indices)):
  i=indices[pos]
  budget.check_time(extra_seconds=time.monotonic()-start)
  d=dates[i];rid=1+list(np.unique(z['times'][dates==d])).index(z['times'][i]);j=daily_map[d];raw=z['quotes'][i,:,0];desired=None;allocation_detail=None;status='HOLD_SHARES'
  if rid==1:
   if model=='B0':desired=np.zeros(30)
   elif model=='B1':desired=np.full(30,1/30) if pos==0 else None
   elif model=='B2':desired=np.full(30,1/30)
   elif weights is not None:desired=np.asarray(weights[d]) if weights[d] is not None else None
   elif model in POLICY_MODELS:
    pc=f['lastclose'][j];held=q!=0
    if not np.isfinite(pc[held]).all() or not f['valid'][j]:status='INVALID_PAST_INPUT_HOLD'
    else:
     old=q*np.nan_to_num(pc)/(cash+np.dot(q[held],pc[held]))
     desired,allocation_detail=risk_target(model,samples[d],old,SIGNALS[d]);status=allocation_detail['action'];failed+=int(allocation_detail.get('solver_failed',False))
   elif policy=='weekly_full' and list(days).index(d)%5!=0:status='SCHEDULED_HOLD'
   else:
    pc=f['lastclose'][j];held=q!=0
    if not np.isfinite(pc[held]).all():status='STALE_PAST_HOLD'
    elif not f['valid'][j]:status='INVALID_INPUT_HOLD'
    else:
     old=q*np.nan_to_num(pc)/(cash+np.dot(q[held],pc[held]));s=samples[d]
     desired,allocation_detail=gop(s,old) if model=='D' else bl(s,f['history'][j]);status='OPTIMIZER_FAILED_HOLD' if desired is None else 'TARGET_WEIGHTS';failed+=int(desired is None)
     if desired is not None and policy.startswith('daily_partial25'):
      desired=np.minimum(.25*desired+.75*old,.3)
      allocation_detail['partial_target_fraction']=.25
      allocation_detail['drifted_stock_cap_excess_to_cash']=True
      if policy=='daily_partial25_div50':
       desired=.5*desired+.5*desired.sum()/30
       allocation_detail['equal_weight_blend']=.5
       allocation_detail['stock_exposure_preserved_by_blend']=True
      elif policy=='daily_partial25_adaptive_div':
       base=desired.copy();uniform=np.full(30,base.sum()/30);hold=np.log1p(s@old).mean()
       def netgain(rho):
        w=(1-rho)*base+rho*uniform;cost=.001*np.abs(w-old).sum();gross=1+s@w-cost
        return (float(np.log(gross).mean()-hold) if gross.min()>0 else -1e30),w
       gain0,_=netgain(0.)
       allocation_detail['expected_gain_base_true_L1']=gain0
       allocation_detail['gain_retention_fraction']=.5
       if gain0<=0:desired=None;status='NONPOSITIVE_BASE_GAIN_HOLD';allocation_detail['adaptive_diversification_fraction']=0.
       else:
        floor=.5*gain0;gain50,w50=netgain(.5)
        if gain50>=floor:rho=.5;desired=w50;chosen_gain=gain50
        else:
         lo,hi=0.,.5
         for _ in range(32):
          mid=(lo+hi)/2;gain,_=netgain(mid)
          if gain>=floor:lo=mid
          else:hi=mid
         rho=lo;chosen_gain,desired=netgain(rho)
        allocation_detail['adaptive_diversification_fraction']=float(rho)
        allocation_detail['expected_gain_selected_true_L1']=chosen_gain
        allocation_detail['minimum_retained_expected_gain']=floor
        allocation_detail['expected_fee_selected']=float(.001*np.abs(desired-old).sum())
      elif policy=='daily_partial25_gainhold':
       from allocators_gradient import objective
       improvement=objective(old,s,old)[0]-objective(desired,s,old)[0]
       allocation_detail['after_cost_log_gain']=float(improvement)
       if improvement<=0:desired=None;status='NONPOSITIVE_EXPECTED_GAIN_HOLD'
   if desired is not None:
    desired=validate(desired)
    if control=='matched':desired=np.full(30,desired.sum()/30)
    desired=decision(tag,f'official-{d}-r{rid}',desired)
    targetpath[d]=desired.tolist()
   else:targetpath[d]=None
  p,used,pre=mark(i,0);beforecash=cash;beforeq=q.copy();delta=np.zeros(30);gross=cost=0.
  if desired is not None:
   if np.isfinite(raw).all() and (raw>0).all():cash,q,delta,gross,cost=feeledger.rebalance(cash,q,raw,desired,fee);status='TARGET_EXECUTED'
   else:status='EXECUTION_MISSING_HOLD'
  final=pos==len(indices)-1;dayend=final or dates[indices[pos+1]]!=d
  # Closing observation occurs before an overnight endpoint, even if nextopen ismissing.
  if dayend:cp,cu,cn=mark(i,3)
  endpoint=i if final else indices[pos+1]
  if final:ep,eu,end=cp,cu,cn
  else:ep,eu,end=mark(endpoint,0,update=False)
  tm=f'{d} {9+rid-1:02}:30' if rid>1 else d+' 09:30';early=len(indices[dates[indices]==d])<7;close=d+(' 13:00' if early else ' 16:00')
  etime=close if final else dates[endpoint]+(' 09:30' if dates[endpoint]!=d else f' {9+rid:02}:30')
  exposure=float(np.dot(q[q!=0],used[q!=0])/(cash+np.dot(q[q!=0],used[q!=0])))
  rows.append({'round_id':f'official-{d}-r{rid}','time':tm,'raw_price_label':str(z['times'][i]),'cutoff':d+' 09:09' if rid==1 else None,'status':status,'cash_before':beforecash,'shares_before':beforeq.tolist(),'cash':cash,'shares':q.tolist(),'delta':delta.tolist(),'prices_raw':np.where(np.isfinite(p),p,np.nan).tolist(),'prices_used':used.tolist(),'pre_nav':pre,'end_nav':end,'endpoint_time':etime,'endpoint_prices':eu.tolist(),'gross':gross,'fee':cost,'target_weights':desired.tolist() if desired is not None else None,'cash_target':float(1-desired.sum()) if desired is not None else None,'return':end/pre-1,'exposure':exposure,'optimizer':allocation_detail})
  marks.append({'time':etime,'nav':end})
  if dayend:
   marks.append({'time':close,'nav':cn,'raw_close_label':str(z['times'][i])})
  if stop_after is not None or resume:
   write('accounts/'+tag+'/restart_state.json',clean({'next_position':pos+1,'shares':q.tolist(),'cash':cash,'last':last.tolist(),'ages':ages.tolist(),'rows':rows,'marks':marks,'targetpath':targetpath,'failed':failed}))
  if stop_after is not None and pos+1==stop_after:
   budget.duration('account_time',time.monotonic()-start,tag+' partial');return {'account':tag,'status':'PARTIAL','next_position':pos+1}
 points={p['time']:p for p in marks};nav=np.array([1e6]+[points[t]['nav'] for t in sorted(points)]);rr=np.array([p['return'] for p in rows]);sd=rr.std(ddof=1) if len(rr)>1 else 0.;summary={'account':tag,'model':model,'K':len(rows),'CR':rows[-1]['end_nav']/1e6-1,'Sharpe':42*rr.mean()/sd if sd else 0.,'MDD':float(np.max(1-nav/np.maximum.accumulate(nav))),'turnover':np.mean([p['gross']/p['pre_nav'] for p in rows]),'fees':sum(p['fee'] for p in rows),'exposure':np.mean([p['exposure'] for p in rows]),'optimizer_fallback_days':failed,'fee_rate':fee,'status':'COMPLETE'}
 # Missingraw observations retainnull and do not becomeimputedexecutionprices.
 def clean(x):
  if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
  if isinstance(x,list):return [clean(v) for v in x]
  if isinstance(x,(float,np.floating)):return float(x) if np.isfinite(x) else None
  if isinstance(x,np.integer):return int(x)
  return x
 write('accounts/'+tag+'/rounds.json',clean(rows));write('accounts/'+tag+'/marks.json',marks);write('accounts/'+tag+'/target_path.json',targetpath);write('accounts/'+tag+'/summary.json',clean(summary));write('accounts/'+tag+'/internal_plan.json',[{'round_id':r['round_id'],'action':'TARGET' if r['target_weights'] is not None else 'HOLD_SHARES','cash_target':r['cash_target'],'status':r['status']} for r in rows]);write('accounts/'+tag+'/sealed.json',{'status':'COMPLETE','noimplicitrerun':True,'identity':identity,'artifact_hashes':{n:sha(folder/n) for n in ['rounds.json','marks.json','target_path.json','summary.json','internal_plan.json']}});budget.check_time(extra_seconds=time.monotonic()-start);budget.duration('account_time',time.monotonic()-start,tag);return summary
