"""Frozen DIV decomposition: diagnostic counterfactuals, never live orders."""
from pathlib import Path
import json,sys
import numpy as np,pandas as pd
from scipy.stats import spearmanr
from common import H,R,V6,BUNDLE,BASE,read,write,sha,now,Budget
SEEDS=[20261004,20261005]
KINDS=['HIST','D_MEAN_HIST_RESID','HIST_MEAN_D_RESID','D_FLAT_MEAN']
METRICS=['CR','Sharpe','MDD','turnover']
def npz(p):
    with np.load(p,allow_pickle=False) as z: return {k:z[k] for k in z.files}
def csv(n,rows): pd.DataFrame(rows).to_csv(H/n,index=False)
def register():
    assert not (H/'preregistration.json').exists(),'Already registered: use --resume'
    protected={}
    for root in [V6,BUNDLE,BASE]:
        for p in root.rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts:protected[str(p)]=sha(p)
    p=R/'data/raw/hourly_market_data_2021_2026.parquet';protected[str(p)]=sha(p)
    reg={'started_utc':now().isoformat(),'limits':{'fits':0,'accounts':72,'origins':3600,'wall_seconds':5400},
      'seeds':SEEDS,'lookback_observed_joint_returns':63,'samples':100,
      'variants':{'HIST':'past63 joint simple returns: mean and centered deterministic residuals',
      'D_MEAN_HIST_RESID':'exact arithmetic Diffolio mean; same centered historical joint residuals as HIST',
      'HIST_MEAN_D_RESID':'past63 mean; centered frozen Diffolio joint residuals',
      'D_FLAT_MEAN':'all30 means equal to Diffolio market average; Diffolio centered joint residuals'},
      'policy':'Unchanged v6 DIV, risk signal, 25% update, caps, fees, JSON, account engine. No new model fit or LLM.',
      'history_cutoff':'Each observed return endpoint must be strictly before decision day. No same-day R1 open in inputs.',
      'evaluation':'2024/2025 annual plus same4 first15-day windows; both years already seen; not fresh holdout',
      'rank_universe':['B0','B1','B2','EW31_DAILY','TREND1','DIV']+KINDS,
      'diagnostic_hypotheses':['Concentration correction may override profit gate; separate forced constraints from alpha trades',
      'Compare mean contribution and residual/covariance contribution separately, with identical policy',
      'Remove cross-sectional mean information to test stock-selection signal'],
      'selection':'Diagnostic only: no automatic new model adoption; no seed/window/threshold selection after results',
      'audit_semantics':'Per-day no-projection shadow starts from actual pretrade state; sum is local effects, not a full alternative NAV path',
      'source_hashes':{p.name:sha(p) for p in H.glob('*.py')},'protected_hashes':protected}
    write('preregistration.json',reg)
    write('execution_ledger.json',{'actual':{'fits':0,'accounts':0,'origins':0},'events':[]})
    print('REGISTERED',len(protected),'protected files',flush=True)
def inputs():
    f=npz(H/'features.npz');z=npz(H/'quotes.npz');dates=np.asarray([t[:10] for t in z['times']])
    days=f['days'];ix=[np.flatnonzero(dates==d)[0] for d in days];opens=z['quotes'][ix,:,0]
    actual=np.full_like(opens,np.nan);actual[:-1]=opens[1:]/opens[:-1]-1
    saved=npz(BUNDLE/'labels.npz')['target1']
    assert np.array_equal(np.isfinite(actual),np.isfinite(saved)),'Label validity mismatch'
    assert np.nanmax(np.abs(saved-actual))<1e-12,'Target definition differs'
    return f,z,days,actual
def history_distribution(d,days,actual):
    # t+1 is the information availability day of R1-to-R1 return t.
    inds=np.flatnonzero((days[1:]<d)&np.isfinite(actual[:-1]).all(axis=1))[-63:]
    assert len(inds)==63 and str(days[inds[-1]+1])<d
    hist=actual[inds];mu=hist.mean(axis=0)
    selected=hist[np.floor(np.linspace(0,63,100,endpoint=False)).astype(int)]
    residual=selected-selected.mean(axis=0)
    return mu,residual,str(days[inds[0]]),str(days[inds[-1]+1])
def forecasts():
    if (H/'forecast_done.json').exists():return
    _,_,days,y=inputs();audit=[];variants=[];window=read('evaluation_windows.json')
    for year in [2024,2025]:
        for d in window[f'{year}_annual']:
            mu,res,first,last=history_distribution(d,days,y)
            audit.append({'date':d,'observations':63,'first_return_start':first,'last_return_end':last,'endpoint_before_decision':last<d})
            work=[('HIST',0,mu+res,mu)]
            for seed in SEEDS:
                s=npz(BUNDLE/'forecasts'/f'SHRINK_{seed}_{year}'/(d+'.npz'))['samples'];dm=s.mean(axis=0);dr=s-dm
                work += [('D_MEAN_HIST_RESID',seed,dm+res,dm),('HIST_MEAN_D_RESID',seed,mu+dr,mu),
                  ('D_FLAT_MEAN',seed,np.full(30,dm.mean())+dr,np.full(30,dm.mean()))]
            Budget().use('origins',len(work),'seven seed-specific diagnostic distributions '+d)
            for kind,seed,s,m in work:
                assert s.shape==(100,30) and np.isfinite(s).all() and (s>-1).all(),(kind,d,'invalid support; do not clip')
                assert np.max(np.abs(s.mean(0)-m))<1e-14
                p=H/'forecasts'/f'{kind}_{seed}_{year}'/(d+'.npz');p.parent.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(p,samples=s,mean=m)
                variants.append({'kind':kind,'seed':seed,'date':d,'min_sample':float(s.min()),'max_mean_reconstruction_error':float(np.max(np.abs(s.mean(0)-m)))})
    csv('history_availability.csv',audit);csv('distribution_validity.csv',variants)
    # A future-target mutation must leave every historical input for this origin unchanged.
    checks=[]
    for d in ['2024-01-02','2024-10-01','2025-01-02','2025-10-01']:
        a,b,_,_=history_distribution(d,days,y);mut=y.copy();mut[days>=d]=9.9
        c,e,_,_=history_distribution(d,days,mut)
        assert np.array_equal(a,c) and np.array_equal(b,e)
        checks.append({'date':d,'future_mutation_unchanged':True})
    write('forecast_done.json',{'passed':True,'history_origins':len(audit),'transformed_origins':len(variants),'future_mutation':checks})
    print('FORECAST_TRANSFORMS',len(variants),flush=True)
def load_samples(kind,seed,year):
    folder=(BUNDLE/'forecasts'/f'SHRINK_{seed}_{year}') if kind=='DIV' else H/'forecasts'/f'{kind}_{seed}_{year}'
    return {p.stem:npz(p)['samples'] for p in folder.glob('*.npz')}
def expected_gain(s,w,old):
    g=1+s@w-.001*np.abs(w-old).sum();hold=1+s@old
    return float(np.log(g).mean()-np.log(hold).mean()) if min(g.min(),hold.min())>0 else None
def diagnostic_shadow(cash,q,p,w):
    # Explanatory no-projection shadow can contain a drifted stock above30%.
    # Do not weaken the actual account ledger's production constraints.
    assert np.isfinite(w).all() and w.min()>=0 and w.sum()<=1+1e-8
    before=float(cash+q@p);values=q*p;lo,hi=0.,before
    for _ in range(65):
        mid=(lo+hi)/2
        if mid+.001*np.abs(w*mid-values).sum()>before:hi=mid
        else:lo=mid
    post=(lo+hi)/2;aq=w*post/p;fee=.001*float(np.abs((aq-q)*p).sum())
    ac=float(cash-(aq-q)@p-fee)
    assert abs(ac+aq@p-(before-fee))<1e-7
    return ac,aq,fee
def policy_audit():
    if (H/'policy_audit_done.json').exists():return
    import engine
    f,_,days,_=inputs();dm={str(d):j for j,d in enumerate(days)};result=[]
    for year in [2024,2025]:
      for seed in SEEDS:
        samples=load_samples('DIV',seed,year)
        rows=json.loads((V6/'accounts'/f'DIV_{seed}_{year}_annual'/'rounds.json').read_text())
        groups={}
        for r in rows:groups.setdefault(r['time'][:10],[]).append(r)
        for d,group in groups.items():
            r=group[0];info=r['optimizer'] or {};q=np.asarray(r['shares_before']);pc=f['lastclose'][dm[d]]
            navpc=r['cash_before']+np.dot(q[q!=0],pc[q!=0]);old=q*np.nan_to_num(pc)/navpc
            w=old if r['target_weights'] is None else np.asarray(r['target_weights'])
            projection=bool(info.get('concentration_projection_applied'));risk=info.get('risk_cap')==0
            category='RISK_CASH' if risk else ('CONCENTRATION_CORRECTION' if projection else ('VOLUNTARY_TARGET' if r['target_weights'] is not None else 'HOLD'))
            gain=expected_gain(samples[d],w,old);basegain=info.get('expected_gain_base_true_L1')
            item={'year':year,'seed':seed,'date':d,'category':category,'fee':r['fee'],'gross':r['gross'],
              'final_expected_log_gain':gain,'base_expected_log_gain':basegain,
              'negative_final_gain':gain is not None and gain<-1e-10,'near_zero_final_gain':gain is not None and abs(gain)<=1e-10,
              'base_was_hold':info.get('original_base_was_hold',info.get('base_was_hold',False)),
              'projection_fraction':info.get('uniform_mix_fraction',0.),
              'existing_single_stock_cap_repair':info.get('uniform_mix_for_existing_single_stock_cap',0.)>0,
              'opening_weight_shift_L1':float(np.abs(q*np.nan_to_num(np.asarray(r['prices_used']))/r['pre_nav']-old).sum()),
              'local_projection_extra_fee':0.,'local_projection_pnl_effect':0.,'projection_previous_expected_gain':None}
            if projection:
                rho=info['uniform_mix_fraction'];ex=float(w.sum());assert rho<.999999
                before=(w-rho*np.full(30,ex/30))/(1-rho)
                assert before.min()>-1e-9 and before.sum()<=1+1e-8
                item['projection_previous_expected_gain']=expected_gain(samples[d],before,old)
                # No-projection shadow is explanatory and may violate DIV concentration constraint.
                p=np.asarray(r['prices_raw']);end=np.asarray(group[-1]['endpoint_prices'])
                assert np.isfinite(p).all() and np.isfinite(end).all()
                ac,aq,fee=diagnostic_shadow(r['cash_before'],q,p,np.maximum(before,0))
                item['local_projection_extra_fee']=r['fee']-fee
                item['local_projection_pnl_effect']=group[-1]['end_nav']-(ac+aq@end)
            result.append(item)
    csv('policy_daily_audit.csv',result);df=pd.DataFrame(result)
    cols=['fee','gross','local_projection_extra_fee','local_projection_pnl_effect']
    grouped=df.groupby(['year','seed','category']).agg(days=('date','size'),negative_gain_days=('negative_final_gain','sum'),near_zero_gain_days=('near_zero_final_gain','sum'),**{c:(c,'sum') for c in cols}).reset_index()
    grouped.to_csv(H/'policy_category_totals.csv',index=False)
    # Rounding perturbation around the final utility gate: sensitivity audit only.
    write('policy_audit_done.json',{'passed':True,'days':len(df),'voluntary_negative_gain_days':int(df.query("category=='VOLUNTARY_TARGET'")['negative_final_gain'].sum()),
      'projection_negative_gain_days':int(df.query("category=='CONCENTRATION_CORRECTION'")['negative_final_gain'].sum()),
      'near_zero_resolution':1e-10,'projection_is_a_registered_risk_constraint_not_automatically_a_bug':True,
      'shadow_interpretation':'Sum of one-day local projection effects, not a full alternative trading strategy'})
    print('POLICY_AUDIT',read('policy_audit_done.json'),flush=True)
def trade():
    import engine
    if (H/'trade_done.json').exists():return
    engine.SIGNALS=json.loads((V6/'signals.json').read_text());windows=read('evaluation_windows.json')
    # Exact source copy smoke: recompute one short DIV account per seed.
    for seed in SEEDS:
        tag=f'SMOKE_{seed}_2024_01';folder=H/'accounts'/tag
        if not (folder/'sealed.json').exists():
            engine.account(tag,windows['2024_01'],model='DIV',samples=load_samples('DIV',seed,2024))
        original=json.loads((V6/'accounts'/f'DIV_{seed}_2024_01'/'summary.json').read_text());new=json.loads((folder/'summary.json').read_text())
        assert all(abs(new[k]-original[k])<1e-10 for k in METRICS+['fees','exposure'])
        oldrows=json.loads((V6/'accounts'/f'DIV_{seed}_2024_01'/'rounds.json').read_text());newrows=json.loads((folder/'rounds.json').read_text())
        assert [r['target_weights'] for r in oldrows]==[r['target_weights'] for r in newrows]
    summaries=[]
    for key,days in windows.items():
        year=int(key[:4]);window=key.split('_')[1]
        for kind in KINDS:
            for seed in ([0] if kind=='HIST' else SEEDS):
                tag=f'{kind}_{seed}_{key}';folder=H/'accounts'/tag
                if (folder/'sealed.json').exists():s=json.loads((folder/'summary.json').read_text())
                else:s=engine.account(tag,days,model='DIV',samples=load_samples(kind,seed,year))
                summaries.append(dict(s,candidate=kind,seed=seed,year=year,window=window,source_dir=str(folder)))
        print('TRADING_FINISHED',key,flush=True)
    for key in windows:
        year=int(key[:4]);window=key.split('_')[1]
        for seed in SEEDS:
            folder=V6/'accounts'/f'DIV_{seed}_{key}';s=json.loads((folder/'summary.json').read_text())
            summaries.append(dict(s,candidate='DIV',seed=seed,year=year,window=window,source_dir=str(folder)))
    controls=pd.read_csv(BASE/'comparison.csv',dtype={'window':str})
    controls=controls[controls.candidate.isin(['B0','B1','B2','EW31_DAILY','TREND1'])]
    # Every comparison window must have exactly one of each preserved control.
    assert len(controls)==50 and not controls.duplicated(['candidate','year','window']).any()
    df=pd.concat([pd.DataFrame(summaries),controls],ignore_index=True)
    df.to_csv(H/'comparison.csv',index=False)
    df.query("window=='annual'").groupby(['year','candidate'])[METRICS+['fees','exposure']].mean().reset_index().to_csv(H/'annual_means.csv',index=False)
    rankrows=[]
    for key in windows:
        year=int(key[:4]);window=key.split('_')[1]
        if window=='annual':continue
        for seed in SEEDS:
            sub=df[(df.year==year)&(df.window==window)&((df.seed==seed)|(df.seed==0))].copy()
            assert len(sub)==10 and sub.candidate.nunique()==10
            for m in METRICS:sub[m+'_rank']=sub[m].rank(ascending=m in ['MDD','turnover'],method='average')
            sub['mean_rank']=sub[[m+'_rank' for m in METRICS]].mean(axis=1);sub['comparison_seed']=seed
            rankrows+=sub.to_dict('records')
    rk=pd.DataFrame(rankrows);rk.to_csv(H/'short_ranks_fixed10.csv',index=False)
    rk.groupby(['year','candidate'])[['mean_rank']+METRICS].mean().reset_index().to_csv(H/'short_means.csv',index=False)
    write('trade_done.json',{'passed':True,'new_accounts':len(summaries)-20+2,'reused_DIV_accounts':20,'reused_simple_control_accounts':50,'engine_smoke_identical':True})
def crps(s,y):
    n=len(s);ordered=np.sort(s,axis=0);coef=(2*np.arange(1,n+1)-n-1)[:,None]
    return float(np.mean(np.mean(np.abs(s-y),axis=0)-np.sum(coef*ordered,axis=0)/(n*n)))
def prediction():
    if (H/'prediction_done.json').exists():return
    _,_,days,y=inputs();dm={str(d):i for i,d in enumerate(days)};rows=[]
    for year in [2024,2025]:
      for kind in ['DIV']+KINDS:
        for seed in ([0] if kind=='HIST' else SEEDS):
          for d,s in load_samples(kind,seed,year).items():
            true=y[dm[d]]
            if not np.isfinite(true).all():continue
            mu=s.mean(0)
            if kind=='D_FLAT_MEAN':mu=np.full(30,mu.mean())
            ic=None if np.ptp(mu)<1e-14 else float(spearmanr(mu,true).statistic)
            lo,hi=np.quantile(s,[.05,.95],axis=0)
            rows.append({'year':year,'candidate':kind,'seed':seed,'date':d,'MSE':float(np.mean((mu-true)**2)),
              'bias':float(np.mean(mu-true)),'IC':ic,'CRPS':crps(s,true),'coverage90':float(np.mean((true>=lo)&(true<=hi)))})
    df=pd.DataFrame(rows).sort_values(['year','candidate','seed','date']);df.to_csv(H/'prediction_daily.csv',index=False)
    df.groupby(['year','candidate','seed'])[['MSE','bias','IC','CRPS','coverage90']].mean().reset_index().to_csv(H/'prediction_means.csv',index=False)
    # Paired circular 20-day block bootstrap, exploratory uncertainty, fixed500 resamples.
    rng=np.random.default_rng(20261005);ci=[]
    for year in [2024,2025]:
      hist=df[(df.year==year)&(df.candidate=='HIST')].set_index('date')
      for seed in SEEDS:
        original=df[(df.year==year)&(df.candidate=='DIV')&(df.seed==seed)].set_index('date');pair=original.join(hist,lsuffix='_D',rsuffix='_H',how='inner',validate='one_to_one')
        n=len(pair);ix=(rng.integers(0,n,size=(500,int(np.ceil(n/20)),1))+np.arange(20)).reshape(500,-1)[:,:n]%n
        for m in ['MSE','IC','CRPS']:
            delta=(pair[m+'_D']-pair[m+'_H']).to_numpy();boot=delta[ix].mean(axis=1)
            low,high=np.quantile(boot,[.025,.975]);ci.append({'year':year,'seed':seed,'metric':m,'D_minus_HIST':float(delta.mean()),'CI_low':float(low),'CI_high':float(high),'days':n,'block_days':20,'resamples':500})
    csv('prediction_paired_intervals.csv',ci);write('prediction_done.json',{'passed':True,'scored_origins':len(df),'last_day_without_next_open_target_excluded':True,'flat_mean_IC':'undefined, not spuriously ranked at float precision'})
def verify():
    from verify_direct import check_account
    z=npz(H/'quotes.npz');ix={t:i for i,t in enumerate(z['times'])};folders=sorted((H/'accounts').glob('*/sealed.json'))
    checks=[check_account(p.parent,z['quotes'],ix) for p in folders]
    reg=read('preregistration.json');assert all(sha(p)==v for p,v in reg['protected_hashes'].items()),'Protected file changed'
    assert all(sha(H/p)==v for p,v in reg['source_hashes'].items()),'Source changed'
    availability=pd.read_csv(H/'history_availability.csv');assert availability.endpoint_before_decision.all()
    v=pd.read_csv(H/'distribution_validity.csv');assert v.min_sample.min()>-1
    ledger=read('execution_ledger.json');assert ledger['actual']=={'fits':0,'accounts':72,'origins':3514},ledger['actual']
    write('verification.json',{'passed':True,'accounts':len(checks),'rounds':sum(c['rounds'] for c in checks),
      'max_NAV_error':max(max(c['errors']['pre_nav'],c['errors']['end_nav']) for c in checks),'checks':checks,
      'protected_file_count':len(reg['protected_hashes']),'unchanged_engine_and_policy':True,'actual':ledger['actual'],
      'new_neural_inferences':0,'LLM_calls':0,'real_submissions':0,'worker_calls':0,
      'review_method':'Same author, separate ledger formulas; no independent agent claimed'})
    write('completion.json',{'status':'DIAGNOSTIC_COMPARISON_COMPLETE','new_model_adopted':False,'passed':True,'utc':now().isoformat()})
    print('VERIFIED',len(checks),'accounts',flush=True)
def main():
    if '--resume' not in sys.argv:register()
    else:assert (H/'preregistration.json').exists()
    policy_audit();forecasts();trade();prediction();verify()
if __name__=='__main__':main()
