"""One fixed distribution shrinkage extension; no extra training or tuning."""
import argparse,json
import numpy as np
import pandas as pd
from common import H,Budget,read,write,sha,now
from study import SEEDS,POLICIES,load_rows,add_row,replay,summarize
from diffolio import scores

def rank(rows,year,policy):
    df=pd.DataFrame(rows);out=[]
    cohort=['B0','B1','B2','F1'+policy,'F1MIX'+policy,'EMP'+policy]
    from study import baselines
    df=pd.concat([df,pd.DataFrame(baselines(year))],ignore_index=True)
    for seed in SEEDS:
        for win in ['01','04','07','10']:
            g=df[(df.year==year)&(df.window==win)&df.seed.isin([0,seed])&df.candidate.isin(cohort)].copy()
            assert set(g.candidate)==set(cohort)
            for m,asc in [('CR',False),('Sharpe',False),('MDD',True),('turnover',True)]:
                g[m+'_rank']=g[m].rank(ascending=asc,method='average')
            g['average_rank']=g[[m+'_rank' for m in ['CR','Sharpe','MDD','turnover']]].mean(axis=1)
            g['rank_seed']=seed;out.extend(g.to_dict('records'))
    rd=pd.DataFrame(out);rd.to_csv(H/f'extension_ranks_{year}.csv',index=False)
    means=rd.groupby('candidate').average_rank.mean().to_dict()
    write(f'extension_rank_means_{year}.json',means)
    return means

def mixed(stage,seed,days):
    z=np.load(H/'features.npz');lookup={str(d):j for j,d in enumerate(z['days'])};hist=z['history'];z.close()
    year=2024 if stage=='development' else 2025
    folder=H/'pooled_forecasts'/f'{stage}_{seed}_{year}';folder.mkdir(parents=True,exist_ok=True)
    result={};diagnostics=[]
    labels=np.load(H/'labels.npz')['target1']
    all_days=np.load(H/'features.npz')['days']
    for d in days:
        j=lookup[d];p=folder/(d+'.npz');src=H/'forecasts'/f'{stage}_{seed}_{year}'/(d+'.npz')
        empirical=hist[j][np.linspace(0,119,100).astype(int)].astype(float)
        learned=np.load(src)['samples']
        identity={'learned':sha(src),'empirical':__import__('hashlib').sha256(empirical.tobytes()).hexdigest(),'definition':'100 learned joint scenarios +100 evenly indexed past-R1 joint scenarios'}
        if p.exists():
            assert read(str(p.with_suffix('.json').relative_to(H)))==identity
            s=np.load(p)['samples']
        else:
            Budget().use('origins',identity=f'derived_pool_no_neural_call_{stage}_{seed}_{d}')
            s=np.concatenate([learned,empirical],axis=0)
            assert s.shape==(200,30) and np.isfinite(s).all() and (s>-1).all()
            np.savez_compressed(p,samples=s);write(str(p.with_suffix('.json').relative_to(H)),identity)
        result[d]=s
        if j+1<len(all_days) and str(all_days[j+1]).startswith(str(year)) and np.isfinite(labels[j]).all():
            for name,v in [('F1MIX',s),('EMP',hist[j])]:
                diagnostics.append({'date':d,'year':year,'seed':seed,'predictor':name,**scores(v,labels[j])})
    pd.DataFrame(diagnostics).to_csv(H/f'extension_predictive_{seed}_{year}.csv',index=False)
    return result,{d:hist[lookup[d]] for d in days}

def run(stage):
    policy=read('freeze.json')['policy'];year=2024 if stage=='development' else 2025
    if stage=='final' and not read('extension_decision.json')['promoted']:
        print('EXTENSION_NOT_PROMOTED_NO_2025_TRIAL',flush=True);return
    if stage=='development':
        if not (H/'extension_registration.json').exists():
            diagnostic=pd.read_csv(H/'predictive_comparison.csv')
            d=diagnostic[diagnostic.year==2024].groupby('predictor').ES.mean()
            justified=float(d['F1'])>=float(d['EMP120'])
            write('extension_registration.json',{'utc':now().isoformat(),'trigger_2024_ES':d.to_dict(),'trigger_met':justified,'hypothesis':'Weak conditional sample distribution: fixed50:50 shrinkage toward observed joint past-R1 distribution reduces estimation error. Same optimizer and selected policy; no new fit.','policy':policy,'mix_weight':.5,'development_accounts_max':12,'development_derived_origins_max':120,'final_if_promoted_accounts_max':15,'final_derived_origins_max':500,'promotion':'MIX mean4-metric midrank strictly better than BOTH F1 and EMP over fixed6 cohort, four2024 windows and both seeds. No2025-dependent selection.','source':sha(__file__),'2025_already_seen':True})
            if not justified:
                write('extension_decision.json',{'promoted':False,'reason':'2024 ES trigger not met; no experiment'});return
        if not read('extension_registration.json')['trigger_met']:return
    assert read('extension_registration.json')['source']==sha(__file__)
    windows=read('evaluation_windows.json');names=[k for k in windows if k.startswith(str(year)+'_') and (stage=='final' or not k.endswith('annual'))]
    days=sorted(set(d for n in names for d in windows[n]));rows=load_rows()
    for seed in SEEDS:
        mix,emp=mixed(stage,seed,days)
        for name in names:
            win=name.split('_')[1]
            add_row(rows,replay('F1MIX',policy,seed,year,win,windows[name],samples=mix))
            if seed==SEEDS[0]:add_row(rows,replay('EMP',policy,0,year,win,windows[name],samples=emp))
    summarize();means=rank(rows,year,policy)
    if stage=='development':
        promoted=means['F1MIX'+policy]<min(means['F1'+policy],means['EMP'+policy])
        write('extension_decision.json',{'promoted':bool(promoted),'2024_mean_ranks_fixed6':means,'policy':policy,'2025_used':False,'utc':now().isoformat()})
    print('EXTENSION_DONE',year,means,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['development','final']);a=p.parse_args();run(a.stage)
