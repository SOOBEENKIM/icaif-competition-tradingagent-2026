from pathlib import Path
import json,sys
import numpy as np,pandas as pd
from common import H,R,V6,BUNDLE,BASE,read,write,sha,now
AUDIT=R/'experiments/div_component_audit_v1_20261005'
SEEDS=[20261004,20261005];METRICS=['CR','Sharpe','MDD','turnover']
def samples(kind,seed,year):
    folder=BUNDLE/'forecasts'/f'SHRINK_{seed}_{year}' if kind=='D_GATE' else AUDIT/'forecasts'/f'HIST_0_{year}'
    out={}
    for p in folder.glob('*.npz'):
        with np.load(p) as z:out[p.stem]=z['samples']
    return out
def fixture():
    import risk_policy as rp
    original=rp.frozen_target
    s=np.zeros((100,30));old=np.zeros(30);old[:6]=.05;bad=np.zeros(30);bad[6:12]=.05
    rp.frozen_target=lambda *args:(bad.copy(),{'action':'FIXTURE_VOLUNTARY'})
    w,detail=rp.risk_target('DIV',s,old,{'binary_cap':1})
    assert w is None and detail['final_target_rejected']
    old=np.zeros(30);old[:3]=.2;corrected,rho=rp.feasible_hold(old)
    rp.frozen_target=lambda *args:(corrected.copy(),{'action':'FIXTURE_CORRECTION'})
    w,detail=rp.risk_target('DIV',s,old,{'binary_cap':1})
    assert w is not None and np.sort(w)[-3:].sum()<=.5*w.sum()+1e-10
    rp.frozen_target=lambda *args:(np.zeros(30),{'action':'RISK_CASH_TARGET'})
    w,detail=rp.risk_target('DIV',s,old,{'binary_cap':0});assert np.all(w==0)
    old=np.zeros(30);good=np.full(30,.5/30);s[:,:]=.01
    rp.frozen_target=lambda *args:(good.copy(),{'action':'FIXTURE_PROFITABLE'})
    w,detail=rp.risk_target('DIV',s,old,{'binary_cap':1});assert np.array_equal(w,good) and not detail['final_target_rejected']
    rp.frozen_target=original
    return {'passed':True,'cases':['feasible HOLD defeats loss-making voluntary trade','mandatory correction retained','risk_cash unchanged','positive constrained target retained'],'financial_accounts':0}
def register():
    assert not (H/'preregistration.json').exists()
    p={}
    # Original model/source/financial artifacts and empirical forecasts frozen.
    for root in [V6,BUNDLE,BASE,AUDIT/'forecasts']:
      for q in root.rglob('*'):
        if q.is_file() and '__pycache__' not in q.parts:p[str(q)]=sha(q)
    write('preregistration.json',{'started_utc':now().isoformat(),'limits':{'fits':0,'accounts':30,'origins':0,'wall_seconds':3600},
      'hypothesis':'Post-projection utility can be worse than a feasible HOLD. Compare final constrained target to the minimum correction of the existing holding, without relaxing risk/caps.',
      'evidence':'Saved v6 1004 decision-days:164 loss-making projected proposals despite feasible old holding. This justifies pipeline correction, not a guaranteed realized-profit improvement.',
      'intervention':'Only final risk_policy utility comparison. Same model forecasts, fee, shares/mark engine,25%target update,top3/stock caps,risk_cash rule.',
      'variants':['D_GATE seed04','D_GATE seed05','HIST_GATE single fixed history'],
      'evaluation':'Both already-seen years2024/2025; annual and same4 short windows; no new holdout',
      'rank_universe':['B0','B1','B2','EW31_DAILY','TREND1','DIV','HIST','D_GATE','HIST_GATE'],
      'adoption':'Need consistent short4metric mean-rank improvement in BOTH years; report annual tradeoffs and seed effects. No threshold/seed/other model search after result.',
      'source_hashes':{q.name:sha(q) for q in H.glob('*.py')},'protected_hashes':p,'fixture':fixture()})
    write('execution_ledger.json',{'actual':{'fits':0,'accounts':0,'origins':0},'events':[]})
def trade():
    import engine
    engine.SIGNALS=json.loads((V6/'signals.json').read_text());windows=read('evaluation_windows.json');result=[]
    for key,days in windows.items():
      year=int(key[:4]);window=key.split('_')[1]
      for kind in ['D_GATE','HIST_GATE']:
        for seed in (SEEDS if kind=='D_GATE' else [0]):
          tag=f'{kind}_{seed}_{key}';folder=H/'accounts'/tag
          if (folder/'sealed.json').exists():s=json.loads((folder/'summary.json').read_text())
          else:s=engine.account(tag,days,model='DIV',samples=samples(kind,seed,year))
          result.append(dict(s,candidate=kind,seed=seed,year=year,window=window,source_dir=str(folder)))
      print('FIX_TRADING_FINISHED',key,flush=True)
    old=pd.read_csv(AUDIT/'comparison.csv',dtype={'window':str});old=old[old.candidate.isin(['B0','B1','B2','EW31_DAILY','TREND1','DIV','HIST'])]
    df=pd.concat([old,pd.DataFrame(result)],ignore_index=True);df.to_csv(H/'comparison.csv',index=False)
    df.query("window=='annual'").groupby(['year','candidate'])[METRICS+['fees','exposure']].mean().reset_index().to_csv(H/'annual_means.csv',index=False)
    rankrows=[]
    for key in windows:
      year=int(key[:4]);window=key.split('_')[1]
      if window=='annual':continue
      for seed in SEEDS:
        sub=df[(df.year==year)&(df.window==window)&((df.seed==seed)|(df.seed==0))].copy()
        assert len(sub)==9 and sub.candidate.nunique()==9
        for m in METRICS:sub[m+'_rank']=sub[m].rank(ascending=m in ['MDD','turnover'],method='average')
        sub['mean_rank']=sub[[m+'_rank' for m in METRICS]].mean(axis=1);sub['comparison_seed']=seed;rankrows+=sub.to_dict('records')
    rk=pd.DataFrame(rankrows);rk.to_csv(H/'short_ranks_fixed9.csv',index=False)
    rk.groupby(['year','candidate'])[['mean_rank']+METRICS].mean().reset_index().to_csv(H/'short_means.csv',index=False)
def verify():
    from verify_direct import check_account
    with np.load(H/'quotes.npz') as z:q=z['quotes'];ix={t:i for i,t in enumerate(z['times'])}
    checks=[check_account(p.parent,q,ix) for p in sorted((H/'accounts').glob('*/sealed.json'))]
    decisions=[];constraint_errors=[]
    for p in (H/'accounts').glob('*/rounds.json'):
        rows=json.loads(p.read_text());annual=p.parent.name.endswith('_annual')
        for r in rows:
            info=r['optimizer'] or {}
            if info.get('final_feasible_gate_applied'):
                proposed=info['final_proposal_expected_log_gain'];alt=info['feasible_hold_expected_log_gain'];chosen=info['selected_expected_log_gain']
                assert chosen>=max(proposed,alt)-1e-14
                assert info['final_target_rejected']==(proposed<=alt)
                if r['target_weights'] is not None:
                    w=np.asarray(r['target_weights']);ex=w.sum()
                    if ex>1e-10:assert np.sort(w)[-3:].sum()<=.5*ex+1e-9 and w.max()<=.3+1e-10
                if annual:decisions.append(dict(account=p.parent.name,date=r['time'][:10],fee=r['fee'],**info))
    pd.DataFrame(decisions).to_csv(H/'final_gate_decisions.csv',index=False)
    reg=read('preregistration.json');assert all(sha(p)==v for p,v in reg['protected_hashes'].items())
    assert all(sha(H/p)==v for p,v in reg['source_hashes'].items())
    assert read('execution_ledger.json')['actual']=={'fits':0,'accounts':30,'origins':0}
    assert sha(H/'engine.py')==sha(V6/'engine.py'),'Account engine must remain exactly frozen'
    write('verification.json',{'passed':True,'accounts':len(checks),'rounds':sum(c['rounds'] for c in checks),'checks':checks,
      'max_NAV_error':max(max(c['errors']['pre_nav'],c['errors']['end_nav']) for c in checks),
      'protected_files':len(reg['protected_hashes']),'fit':0,'LLM':0,'neural_origins':0,'real_submissions':0,
      'review_method':'Same author uses separate accounting formulas; no independent research worker claimed'})
    rk=pd.read_csv(H/'short_means.csv');original=rk[rk.candidate=='DIV'].set_index('year');fixed=rk[rk.candidate=='D_GATE'].set_index('year')
    passed=bool((fixed.mean_rank<original.mean_rank).all())
    write('completion.json',{'status':'COMPLETED_POLICY_DIAGNOSTIC','short_rank_improvement_both_years':passed,'original_v6_unchanged':True,'automatic_adoption':False,'utc':now().isoformat()})
    print('FIX_VERIFIED',len(checks),'accounts',flush=True)
def main():
    if '--resume' not in sys.argv:register()
    else:assert (H/'preregistration.json').exists()
    trade();verify()
if __name__=='__main__':main()
