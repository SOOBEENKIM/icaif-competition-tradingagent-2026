"""2024 preregistered fee gate vs fixed joint-scenario pooling, then frozen followup."""
import argparse,json
import numpy as np
import pandas as pd
from common import H,OLD,BASELINES,read,write,sha,now
from study import SEEDS,load_rows,add_row,replay,summarize,baselines
from extension import mixed
from engine_exactgain import account as gate_account

def gated(policy,seed,year,win,days,ss):
    tag=f'F1GATE_{policy}_{seed}_{year}_{win}';p=H/'accounts'/tag
    if (p/'sealed.json').exists():
        seal=json.loads((p/'sealed.json').read_text());assert all(sha(p/n)==h for n,h in seal['artifact_hashes'].items());r=json.loads((p/'summary.json').read_text())
    else:
        r=gate_account(tag,days,model='D',samples=ss,policy='daily_partial25_div50_exactgain')
        print('GATE_ACCOUNT',tag,100*r['CR'],r['Sharpe'],100*r['MDD'],flush=True)
    return {'family':'F1GATE','policy':policy,'seed':seed,'year':year,'window':win,'candidate':'F1GATE'+policy,'source':'new_v3',**r}

def rank(rows,year,policy,selected=None):
    cohort=['B0','B1','B2','F1'+policy,'EMP'+policy]+(['F1GATE'+policy,'F1MIX'+policy] if year==2024 else [selected+policy])
    df=pd.DataFrame(rows+baselines(year));out=[];maxstocks={}
    for _,r in df[df.candidate.isin(cohort)&(df.window!='annual')&(df.year==year)].iterrows():
        root=BASELINES if r.source=='preserved_baseline' else H
        q=json.loads((root/'accounts'/r.account/'rounds.json').read_text())
        maxstocks[r.account]=max(float(np.asarray(x['shares'])[np.asarray(x['shares'])!=0]@np.asarray(x['prices_used'],float)[np.asarray(x['shares'])!=0]) for x in q)
    for sensitivity in [False,True]:
        for seed in SEEDS:
            for win in ['01','04','07','10']:
                g=df[(df.year==year)&(df.window==win)&df.seed.isin([0,seed])&df.candidate.isin(cohort)].copy()
                assert set(g.candidate)==set(cohort)
                g['max_stock_notional']=g.account.map(maxstocks)
                g['cashlike_sensitivity']=sensitivity
                if sensitivity:g.loc[g.max_stock_notional<1,['CR','Sharpe','MDD','turnover']]=0.
                for m,asc in [('CR',False),('Sharpe',False),('MDD',True),('turnover',True)]:g[m+'_rank']=g[m].rank(ascending=asc,method='average')
                g['average_rank']=g[[m+'_rank' for m in ['CR','Sharpe','MDD','turnover']]].mean(axis=1);g['rank_seed']=seed;out+=g.to_dict('records')
    pd.DataFrame(out).to_csv(H/f'sequential_extension_ranks_{year}.csv',index=False)
    means={name:pd.DataFrame([r for r in out if r['cashlike_sensitivity']==v]).groupby('candidate').average_rank.mean().to_dict() for name,v in [('raw',False),('cashlike_sensitivity',True)]}
    write(f'sequential_extension_rank_means_{year}.json',means);return means

def run(stage):
    policy=read('freeze.json')['policy'];assert policy=='P1','Gate is specifically post-diversification'
    year=2024 if stage=='development' else 2025
    sources={n:sha(H/n) for n in ['sequential_extensions.py','engine_exactgain.py','extension.py']}
    if stage=='development' and not (H/'sequential_extension_registration.json').exists():
        write('sequential_extension_registration.json',{'utc':now().isoformat(),'before2025':True,'sources':sources,'policy':policy,'development_max_accounts':20,'development_max_derived_origins':120,'final_max_accounts':15,'final_max_derived_origins':500,'hypotheses':{'GATE':'Post-blend proposals checked using true unsmoothed L1 one-period expected log utility; hold if proposal gain<=0, no tuned threshold.','MIX':'Fixed50:50 mixture of100 learned joint scenarios and100 past-R1 joint scenarios; optimizer/policy unchanged.'},'selection':'Only candidate with rank strictly better than F1 and EMP under BOTH raw4metric rank and $1-cashlike sensitivity can advance; among qualifying choose lowest raw mean rank. Cohort fixed7 for2024, fixed6 selected for2025.','cashlike_sensitivity':'All4metrics set0 only in separate sensitivity table when maxstocknotional<$1. Never overwrite actual financial metrics.','no_extra_training':True,'2025_already_seen':True})
    assert read('sequential_extension_registration.json')['sources']==sources
    if stage=='final':
        decision=read('extension_decision.json')
        if not decision['promoted']:
            print('EXTENSION_NO_QUALIFIED_2025_NOT_RUN',flush=True);return
        selected=decision['selected']
    else:selected=None
    windows=read('evaluation_windows.json');names=[k for k in windows if k.startswith(str(year)+'_') and (stage=='final' or not k.endswith('annual'))];days=sorted(set(d for n in names for d in windows[n]));rows=load_rows()
    if stage=='development' or selected=='F1GATE':
        for seed in SEEDS:
            ss={d:np.load(H/'forecasts'/f'{stage}_{seed}_{year}'/(d+'.npz'))['samples'] for d in days}
            for name in names:add_row(rows,gated(policy,seed,year,name.split('_')[1],windows[name],ss))
    if stage=='development' or selected=='F1MIX':
        for seed in SEEDS:
            mix,emp=mixed(stage,seed,days)
            for name in names:
                win=name.split('_')[1];add_row(rows,replay('F1MIX',policy,seed,year,win,windows[name],samples=mix))
                if seed==SEEDS[0]:add_row(rows,replay('EMP',policy,0,year,win,windows[name],samples=emp))
    else:
        z=np.load(H/'features.npz');lookup={str(d):j for j,d in enumerate(z['days'])};emp={d:z['history'][lookup[d]] for d in days};z.close()
        for name in names:add_row(rows,replay('EMP',policy,0,year,name.split('_')[1],windows[name],samples=emp))
    summarize();means=rank(rows,year,policy,selected)
    if stage=='development':
        eligible=[c for c in ['F1GATE','F1MIX'] if all(m[c+policy]<min(m['F1'+policy],m['EMP'+policy]) for m in means.values())]
        selected=min(eligible,key=lambda c:means['raw'][c+policy]) if eligible else None
        write('extension_decision.json',{'promoted':bool(eligible),'selected':selected,'eligible':eligible,'2024_mean_ranks':means,'policy':policy,'2025_used_for_selection':False,'utc':now().isoformat()})
    print('SEQUENTIAL_EXTENSIONS_DONE',year,means,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['development','final']);a=p.parse_args();run(a.stage)
