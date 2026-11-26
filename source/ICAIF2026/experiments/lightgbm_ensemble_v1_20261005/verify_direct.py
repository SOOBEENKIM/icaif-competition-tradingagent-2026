"""Separate formulas for saved accounts; no model training/inference or trades."""
import json
from pathlib import Path
import numpy as np
from common import H, read, write, sha

def check_account(folder, quotes, indices):
    rows=json.loads((folder/'rounds.json').read_text());summary=json.loads((folder/'summary.json').read_text());seal=json.loads((folder/'sealed.json').read_text())
    assert all(sha(folder/n)==v for n,v in seal['artifact_hashes'].items())
    state=np.full(30,np.nan);age=np.zeros(30,int);q=np.zeros(30);cash=1e6;marks={};rr=[];tt=[];fees=[]
    errors={k:0. for k in ['shares','cash','fee','gross','pre_nav','end_nav','return','prices','target_weights','mark_nav']}
    def observe(raw, update=False):
        nonlocal state,age
        good=np.isfinite(raw)&(raw>0);a=np.where(good,0,age+1);s=np.where(good,raw,state);used=np.where(good,raw,np.where(a<=35,s,np.nan))
        if update:state,age=s,a
        return used
    def err(k, v):
        assert np.isfinite(v),(folder.name,k,v)
        errors[k]=max(errors[k],float(v))
    for pos,r in enumerate(rows):
        i=indices[r['raw_price_label']];raw=quotes[i,:,0];used=observe(raw,True);before=np.array(r['shares_before']);after=np.array(r['shares']);delta=np.array(r['delta'])
        err('shares',np.max(np.abs(before-q)));err('cash',abs(r['cash_before']-cash))
        held=q!=0;pre=cash+q[held]@used[held];err('pre_nav',abs(pre-r['pre_nav']))
        mask=delta!=0;gross=float(np.abs(delta[mask])@raw[mask]);fee=summary['fee_rate']*gross
        cash-=float(delta[mask]@raw[mask])+fee;q=q+delta
        err('gross',abs(gross-r['gross']));err('fee',abs(fee-r['fee']));err('cash',abs(cash-r['cash']));err('shares',np.max(np.abs(q-after)))
        assert cash>=-1e-6 and q.min()>=-1e-9
        if r['target_weights'] is not None and r['status']=='TARGET_EXECUTED':
            w=np.array(r['target_weights']);assert w.min()>=0 and w.max()<=.3+1e-10 and w.sum()<=1+1e-10
            actual=q*raw/(pre-fee);err('target_weights',np.max(np.abs(actual-w)))
        dayend=pos==len(rows)-1 or rows[pos+1]['time'][:10]!=r['time'][:10]
        if dayend:
            close=observe(quotes[i,:,3],True);held=q!=0;close_nav=cash+q[held]@close[held]
            ct=r['time'][:10]+(' 13:00' if r['raw_price_label'][11:16]<'15:00' else ' 16:00');marks[ct]=float(close_nav)
        if pos==len(rows)-1:end=float(close_nav)
        else:
            nexti=indices[rows[pos+1]['raw_price_label']];endp=observe(quotes[nexti,:,0]);held=q!=0;end=float(cash+q[held]@endp[held])
        err('end_nav',abs(end-r['end_nav']));ret=end/pre-1;err('return',abs(ret-r['return']));rr.append(ret);tt.append(gross/pre);fees.append(fee);marks[r['endpoint_time']]=end
    saved_marks={r['time']:r['nav'] for r in json.loads((folder/'marks.json').read_text())}
    assert marks.keys()==saved_marks.keys(),(folder.name,'valuation times differ')
    for t,v in marks.items():err('mark_nav',abs(v-saved_marks[t]))
    nv=np.array([1e6]+[marks[t] for t in sorted(marks)]);rr=np.array(rr);sd=rr.std(ddof=1)
    computed={'CR':end/1e6-1,'Sharpe':float(np.sqrt(252*7)*rr.mean()/sd) if sd else 0.,'MDD':float(np.max(1-nv/np.maximum.accumulate(nv))),'turnover':float(np.mean(tt)),'fees':sum(fees)}
    metrics={k:abs(v-summary[k]) for k,v in computed.items()}
    # NAV summation order differs by machine precision. Propagate that verified
    # return error through mean/std; do not use a blanket looser Sharpe tolerance.
    saved=np.asarray([r['return'] for r in rows]);saved_sd=saved.std(ddof=1)
    e=errors['return'];ds=e*np.sqrt(len(rr)/(len(rr)-1));lower=min(sd,saved_sd)-ds
    sharpe_bound=0. if e==0 else (42*(e/lower+max(abs(rr.mean()),abs(saved.mean()))*ds/lower**2) if lower>0 else float('inf'))
    assert np.isfinite(sharpe_bound),'Sharpe unresolved at floating NAV resolution'
    tolerances={k:1e-7 for k in computed};tolerances['Sharpe']=max(1e-7,sharpe_bound+1e-12)
    assert max(errors.values())<1e-7 and all(metrics[k]<=tolerances[k] for k in metrics),(folder.name,errors,metrics,tolerances)
    return {'account':folder.name,'rounds':len(rows),'errors':errors,'metric_errors':metrics,'metric_tolerances':tolerances,'Sharpe_floating_return_error_bound':sharpe_bound,'metrics':computed,'passed':True}

def main():
    z=np.load(H/'quotes.npz');indices={t:i for i,t in enumerate(z['times'])};quotes=z['quotes']
    accounts=[check_account(p.parent,quotes,indices) for p in sorted((H/'accounts').glob('*/sealed.json'))]
    source=read('preregistration.json');preserved={p:sha(p)==v for p,v in source['protected_hashes'].items()};assert all(preserved.values())
    freeze=read('freeze.json');assert all(sha(H/n)==v for n,v in freeze['source_hashes'].items())
    fit_checks=[]
    for p in sorted((H/'fits').glob('*/completed.json')):
        c=json.loads(p.read_text());assert sha(p.parent/'checkpoint.pt')==c['checkpoint_sha256']
        cutoff='2023-09-29' if c['stage']=='development' else '2024-12-31';assert c['scaler']['max_label_end']<=cutoff
        fit_checks.append({'fit':p.parent.name,'label_end':c['scaler']['max_label_end'],'checkpoint_hash_match':True})
    forecast_checks=[]
    for folder in sorted((H/'forecasts').glob('*')):
        arrays=[np.load(p)['samples'] for p in folder.glob('*.npz')];values=np.stack(arrays)
        assert values.shape[1:]==(100,30) and np.isfinite(values).all() and (values>-1).all()
        forecast_checks.append({'forecasts':folder.name,'origins':len(arrays),'shape_per_origin':[100,30],'invalid':0,'minimum':float(values.min()),'maximum':float(values.max())})
    out={'passed':True,'new_fits':0,'new_inference':0,'new_accounts':0,'account_count':len(accounts),'rounds':sum(a['rounds'] for a in accounts),'max_error':max(max(a['errors'].values()) for a in accounts),'accounts':accounts,'fit_checks':fit_checks,'forecast_checks':forecast_checks,'protected_inputs_unchanged':preserved,'schema_and_bounds':'executed target weights checked; local fake team identifiers; no real submission','caveats':['hourly proxy price/time semantics inherited','historical macro vintages not certified PIT','2025 already seen','same author uses separate calculations; no independent research worker claimed']}
    write('verification.json',out);print(json.dumps({k:out[k] for k in ['passed','account_count','rounds','max_error']},indent=2))

if __name__=='__main__':main()
