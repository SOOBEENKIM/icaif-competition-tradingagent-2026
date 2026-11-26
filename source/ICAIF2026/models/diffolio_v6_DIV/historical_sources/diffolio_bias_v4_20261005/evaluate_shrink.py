import json,numpy as np,pandas as pd
from common import H,PARENT,ADAPT,read,write,sha
from engine_adaptive import account
from diffolio import scores

def main():
    reg=read('shrink_registration.json');assert all(sha(H/n)==h for n,h in reg['source_hashes'].items())
    windows=json.loads((PARENT/'evaluation_windows.json').read_text());rows=read('financial_rows.json')
    for year in [2024,2025]:
        for seed in [20261004,20261005]:
            ss={p.stem:np.load(p)['samples'] for p in (H/'forecasts'/f'SHRINK_{seed}_{year}').glob('*.npz')}
            for name,days in windows.items():
                if not name.startswith(str(year)+'_'):continue
                win=name.split('_')[1];tag=f'SHRINK_{seed}_{year}_{win}';folder=H/'accounts'/tag
                if (folder/'sealed.json').exists():r=json.loads((folder/'summary.json').read_text())
                else:r=account(tag,days,model='D',samples=ss,policy='daily_partial25_adaptive_div')
                row={'candidate':'SHRINK','year':year,'seed':seed,'window':win,'source_dir':str(folder),**r};rows=[x for x in rows if (x['candidate'],x['year'],x['seed'],x['window'])!=('SHRINK',year,seed,win)];rows.append(row);write('financial_rows.json',rows);print('ACCOUNT','SHRINK',seed,year,win,round(r['CR']*100,4),round(r['Sharpe'],4),flush=True)
        z=np.load(H/'features_factor_asof.npz');days=z['days'];ends=np.concatenate([days[1:],['9999-12-31']]);y=np.load(H/'labels.npz')['target1'];diag=[]
        for seed in [20261004,20261005]:
            for j,d in enumerate(days):
                if not str(d).startswith(str(year)) or not np.isfinite(y[j]).all() or ends[j]>str(year)+'-12-31':continue
                s=np.load(H/'forecasts'/f'SHRINK_{seed}_{year}'/(str(d)+'.npz'))['samples'];ic=float(pd.Series(s.mean(axis=0)).rank().corr(pd.Series(y[j]).rank()));diag.append({'seed':seed,'year':year,'date':str(d),'variant':'SHRINK','mean_prediction':float(s.mean()),'mean_realized':float(y[j].mean()),'bias':float(s.mean()-y[j].mean()),'rank_IC':ic,**scores(s,y[j])})
        pd.DataFrame(diag).to_csv(H/f'predictive_shrink_{year}.csv',index=False)
    prev=pd.read_csv(ADAPT/'comparison_complete.csv',dtype={'window':str});prev=prev[prev.candidate.isin(['B0','B1','B2','ADAPT'])].copy();prev.loc[prev.candidate=='ADAPT','candidate']='BASE';pd.concat([pd.DataFrame(rows),prev],ignore_index=True).to_csv(H/'comparison.csv',index=False);write('shrink_evaluation_done.json',{'passed':True,'actual':read('execution_ledger.json')['actual']});print('SHRINK_EVALUATION_DONE',flush=True)
if __name__=='__main__':main()
