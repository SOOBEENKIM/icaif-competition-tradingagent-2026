"""Shared30stock+cash officialclock researchproxy ledger, originaldata read only."""
from pathlib import Path
import json,importlib.util,time
import numpy as np,pandas as pd
from common import H,R,Budget,write
spec=importlib.util.spec_from_file_location('preserved_fee_ledger',R/'experiments/model_comparison_v1_20261003/ledger.py');feeledger=importlib.util.module_from_spec(spec);spec.loader.exec_module(feeledger)
from allocators import gop,bl,validate

def account(tag,days,weights=None,model=None,samples=None,fee=.001,control=None):
 folder=H/'accounts'/tag
 if folder.exists():raise FileExistsError('Noduplicateaccount '+tag)
 budget=Budget();budget.use('accounts',1,tag);start=time.monotonic();folder.mkdir(parents=True)
 z=np.load(H/'quotes.npz');f=np.load(H/'features.npz');dates=np.asarray([s[:10] for s in z['times']]);indices=np.flatnonzero(np.isin(dates,days));syms=f['symbols'];q=np.zeros(30);cash=1000000.;rows=[];marks=[];targetpath={};failed=0
 daily_map={str(d):j for j,d in enumerate(f['days'])};last=np.full(30,np.nan);ages=np.zeros(30,int)
 def mark(i,field,update=True):
  nonlocal last,ages
  p=z['quotes'][i,:,field].copy();ok=np.isfinite(p)&(p>0);newages=np.where(ok,0,ages+1);newlast=np.where(ok,p,last);used=np.where(ok,p,np.where(newages<=35,newlast,np.nan));held=q!=0
  if update:last=newlast;ages=newages
  if not np.isfinite(used[held]).all():raise ArithmeticError('Missingheldmark')
  return p,used,float(cash+np.dot(q[held],used[held]))
 for pos,i in enumerate(indices):
  budget.check_time(extra_seconds=time.monotonic()-start)
  d=dates[i];rid=1+list(np.unique(z['times'][dates==d])).index(z['times'][i]);j=daily_map[d];raw=z['quotes'][i,:,0];desired=None;decision=None;status='HOLD_SHARES'
  if rid==1:
   if model=='B0':pass
   elif model=='B1':desired=np.full(30,1/30) if pos==0 else None
   elif model=='B2':desired=np.full(30,1/30)
   elif weights is not None:desired=np.asarray(weights[d]) if weights[d] is not None else None
   else:
    pc=f['lastclose'][j];held=q!=0
    if not np.isfinite(pc[held]).all():status='STALE_PAST_HOLD'
    elif not f['valid'][j]:status='INVALID_INPUT_HOLD'
    else:
     old=q*np.nan_to_num(pc)/(cash+np.dot(q[held],pc[held]));s=samples[d]
     desired,decision=gop(s,old) if model=='D' else bl(s,f['history'][j]);status='OPTIMIZER_FAILED_HOLD' if desired is None else 'TARGET_WEIGHTS';failed+=int(desired is None)
   if desired is not None:
    desired=validate(desired)
    if control=='matched':desired=np.full(30,desired.sum()/30)
    targetpath[d]=desired.tolist()
   else:targetpath[d]=None
  p,used,pre=mark(i,0);beforecash=cash;beforeq=q.copy();delta=np.zeros(30);gross=cost=0.
  if desired is not None:
   if np.isfinite(raw).all() and (raw>0).all():cash,q,delta,gross,cost=feeledger.rebalance(cash,q,raw,desired,fee);status='TARGET_EXECUTED'
   else:status='EXECUTION_MISSING_HOLD'
  final=pos==len(indices)-1;endpoint=i if final else indices[pos+1];ep,eu,end=mark(endpoint,3 if final else 0,update=False)
  tm=f'{d} {9+rid-1:02}:30' if rid>1 else d+' 09:30';early=len(indices[dates[indices]==d])<7;close=d+(' 13:00' if early else ' 16:00')
  etime=close if final else dates[endpoint]+(' 09:30' if dates[endpoint]!=d else f' {9+rid:02}:30')
  exposure=float(np.dot(q[q!=0],used[q!=0])/(cash+np.dot(q[q!=0],used[q!=0])))
  rows.append({'round_id':f'official-{d}-r{rid}','time':tm,'raw_price_label':str(z['times'][i]),'cutoff':d+' 09:09' if rid==1 else None,'status':status,'cash_before':beforecash,'shares_before':beforeq.tolist(),'cash':cash,'shares':q.tolist(),'delta':delta.tolist(),'prices_raw':np.where(np.isfinite(p),p,np.nan).tolist(),'prices_used':used.tolist(),'pre_nav':pre,'end_nav':end,'endpoint_time':etime,'endpoint_prices':eu.tolist(),'gross':gross,'fee':cost,'target_weights':desired.tolist() if desired is not None else None,'cash_target':float(1-desired.sum()) if desired is not None else None,'return':end/pre-1,'exposure':exposure,'optimizer':decision})
  marks.append({'time':etime,'nav':end})
  if final or dates[indices[pos+1]]!=d:
   cp,cu,cn=mark(i,3);marks.append({'time':close,'nav':cn,'raw_close_label':str(z['times'][i])})
 points={p['time']:p for p in marks};nav=np.array([1e6]+[points[t]['nav'] for t in sorted(points)]);rr=np.array([p['return'] for p in rows]);sd=rr.std(ddof=1) if len(rr)>1 else 0.;summary={'account':tag,'model':model,'K':len(rows),'CR':rows[-1]['end_nav']/1e6-1,'Sharpe':42*rr.mean()/sd if sd else 0.,'MDD':float(np.max(1-nav/np.maximum.accumulate(nav))),'turnover':np.mean([p['gross']/p['pre_nav'] for p in rows]),'fees':sum(p['fee'] for p in rows),'exposure':np.mean([p['exposure'] for p in rows]),'optimizer_fallback_days':failed,'fee_rate':fee,'status':'COMPLETE'}
 # Missingraw observations retainnull and do not becomeimputedexecutionprices.
 def clean(x):
  if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
  if isinstance(x,list):return [clean(v) for v in x]
  if isinstance(x,(float,np.floating)):return float(x) if np.isfinite(x) else None
  if isinstance(x,np.integer):return int(x)
  return x
 write('accounts/'+tag+'/rounds.json',clean(rows));write('accounts/'+tag+'/marks.json',marks);write('accounts/'+tag+'/target_path.json',targetpath);write('accounts/'+tag+'/summary.json',clean(summary));write('accounts/'+tag+'/sealed.json',{'status':'COMPLETE','noimplicitrerun':True});budget.check_time(extra_seconds=time.monotonic()-start);budget.duration('account_time',time.monotonic()-start,tag);return summary
