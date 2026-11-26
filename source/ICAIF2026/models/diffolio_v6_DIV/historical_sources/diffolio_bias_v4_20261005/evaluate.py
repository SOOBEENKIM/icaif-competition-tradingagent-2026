import argparse,json
import numpy as np,pandas as pd
from common import H,PARENT,ADAPT,read,write,sha
from engine_adaptive import account
from diffolio import scores

def evaluate(year):
    reg=read('correction_registration.json');assert all(sha(H/n)==h for n,h in reg['source_hashes'].items())
    rows=read('financial_rows.json') if (H/'financial_rows.json').exists() else []
    windows=json.loads((PARENT/'evaluation_windows.json').read_text())
    for variant in ['PRIOR','HEAD']:
        for seed in [20261004,20261005]:
            ss={p.stem:np.load(p)['samples'] for p in (H/'forecasts'/f'{variant}_{seed}_{year}').glob('*.npz')}
            assert ss
            for name,days in windows.items():
                if not name.startswith(str(year)+'_'):continue
                win=name.split('_')[1];tag=f'{variant}_{seed}_{year}_{win}';folder=H/'accounts'/tag
                if (folder/'sealed.json').exists():
                    seal=json.loads((folder/'sealed.json').read_text());assert all(sha(folder/n)==h for n,h in seal['artifact_hashes'].items());r=json.loads((folder/'summary.json').read_text())
                else:r=account(tag,days,model='D',samples=ss,policy='daily_partial25_adaptive_div')
                item={'candidate':variant,'year':year,'seed':seed,'window':win,'source_dir':str(folder),**r};rows=[x for x in rows if (x['candidate'],x['year'],x['seed'],x['window'])!=(variant,year,seed,win)];rows.append(item);write('financial_rows.json',rows)
                print('ACCOUNT',variant,seed,year,win,round(r['CR']*100,4),round(r['Sharpe'],4),flush=True)
    # Labels enter scoring only after all predictions and accounts are persisted.
    z=np.load(H/'features_factor_asof.npz');days=z['days'];end=np.concatenate([days[1:],['9999-12-31']]);y=np.load(H/'labels.npz')['target1'];diags=[]
    for seed in [20261004,20261005]:
        for name in ['BASE','PRIOR','HEAD']:
            folder=PARENT/'forecasts'/f'{"development" if year==2024 else "final"}_{seed}_{year}' if name=='BASE' else H/'forecasts'/f'{name}_{seed}_{year}'
            for j,d in enumerate(days):
                if not str(d).startswith(str(year)) or not np.isfinite(y[j]).all() or end[j]>str(year)+'-12-31':continue
                s=np.load(folder/(str(d)+'.npz'))['samples'];ic=float(pd.Series(s.mean(axis=0)).rank().corr(pd.Series(y[j]).rank()))
                diags.append({'seed':seed,'year':year,'date':str(d),'variant':name,'mean_prediction':float(s.mean()),'mean_realized':float(y[j].mean()),'bias':float(s.mean()-y[j].mean()),'rank_IC':ic,**scores(s,y[j])})
    pd.DataFrame(diags).to_csv(H/f'predictive_{year}.csv',index=False)
    previous=pd.read_csv(ADAPT/'comparison_complete.csv',dtype={'window':str});previous=previous[previous.candidate.isin(['B0','B1','B2','ADAPT'])].copy();previous.loc[previous.candidate=='ADAPT','candidate']='BASE'
    pd.concat([pd.DataFrame(rows),previous],ignore_index=True).to_csv(H/'comparison.csv',index=False)
    write(f'evaluation_{year}_done.json',{'year':year,'actual':read('execution_ledger.json')['actual'],'policy':'same daily_partial25_adaptive_div, cost .001; new candidate weights depend exclusively on changed return scenarios','no_policy_threshold_change':True})
    print('EVALUATION_DONE',year,read('execution_ledger.json')['actual'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('year',type=int,choices=[2024,2025]);a=p.parse_args();evaluate(a.year)
