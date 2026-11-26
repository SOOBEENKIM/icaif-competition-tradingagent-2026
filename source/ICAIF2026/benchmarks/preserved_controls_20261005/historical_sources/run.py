import argparse,json,time
import numpy as np
import pandas as pd
import engine
from common import H,R,V4,ADAPT,read,write,sha,Budget
from signals import close_matrix,compute

def sealed(folder):
    s=json.loads((folder/'sealed.json').read_text())
    assert all(sha(folder/k)==v for k,v in s['artifact_hashes'].items()),folder
    return json.loads((folder/'summary.json').read_text())

def samples(seed,year):
    folder=V4/'forecasts'/f'SHRINK_{seed}_{year}'
    return {p.stem:np.load(p)['samples'] for p in folder.glob('*.npz')}

def one(candidate,seed,key,days,ss=None,weights=None):
    tag=f'{candidate}_{seed}_{key}';folder=H/'accounts'/tag
    if (folder/'sealed.json').exists():r=sealed(folder)
    else:r=engine.account(tag,days,weights=weights,model=candidate if candidate in engine.POLICY_MODELS else None,samples=ss)
    row={'candidate':candidate,'year':int(key[:4]),'window':key.split('_')[1],'seed':seed,'source_dir':str(folder),**r}
    existing=read('financial_rows.json') if (H/'financial_rows.json').exists() else []
    existing=[x for x in existing if (x['candidate'],x['seed'],x['year'],x['window'])!=(candidate,seed,row['year'],row['window'])];existing.append(row);write('financial_rows.json',existing)
    print('ACCOUNT',candidate,seed,key,'CR',round(r['CR']*100,3),'SH',round(r['Sharpe'],3),'MDD',round(r['MDD']*100,3),flush=True)
    return folder

def trend_weights(days):
    on=False;w={}
    for d in days:
        sig=engine.SIGNALS[d];new=sig['last_daily_return']>0
        if new!=on:w[d]=np.full(30,1/30) if new else np.zeros(30)
        else:w[d]=None
        on=new
    return w

def matched_weights(source):
    f=np.load(H/'features.npz');pc=f['lastclose'];daymap={str(d):i for i,d in enumerate(f['days'])};w={}
    for row in json.loads((source/'rounds.json').read_text()):
        if not row['round_id'].endswith('-r1'):continue
        d=row['time'][:10]
        if row['target_weights'] is not None:ex=float(sum(row['target_weights']))
        else:
            q=np.array(row['shares_before']);values=q*pc[daymap[d]];ex=float(values.sum()/(values.sum()+row['cash_before']))
        w[d]=np.full(30,ex/30)
    return w

def reuse():
    previous=pd.read_csv(ADAPT/'comparison_complete.csv',dtype={'window':str})
    previous=previous[previous.candidate.isin(['B0','B1','B2','ADAPT'])].copy();previous.loc[previous.candidate=='ADAPT','candidate']='BASE'
    current=pd.read_csv(V4/'comparison.csv',dtype={'window':str});current=current[current.candidate=='SHRINK'].copy();current['candidate']='CURRENT'
    combined=pd.concat([previous,current],ignore_index=True)
    for p in combined.source_dir.unique():sealed(__import__('pathlib').Path(p))
    return combined

def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['smoke','2024','2025']);a=parser.parse_args()
    reg=read('preregistration.json');assert all(sha(H/k)==v for k,v in reg['source_hashes'].items()),'Code changed after registration'
    z=np.load(H/'quotes.npz');days,closes=close_matrix(z['times'],z['quotes']);engine.SIGNALS=compute(days,closes)
    write('signals.json',engine.SIGNALS)
    if a.stage=='smoke':
        checks=[]
        for seed in reg['seeds']:
            ds=read('evaluation_windows.json')['2024_01'];folder=H/'accounts'/f'SMOKE_{seed}'
            if (folder/'sealed.json').exists():r=sealed(folder)
            else:r=engine.account(folder.name,ds,model='D',samples=samples(seed,2024),policy='daily_partial25_adaptive_div')
            old=sealed(V4/'accounts'/f'SHRINK_{seed}_2024_01')
            errs={k:abs(r[k]-old[k]) for k in ['CR','Sharpe','MDD','turnover','fees']};assert max(errs.values())<1e-9,errs
            checks.append({'seed':seed,'errors':errs})
        write('smoke.json',{'passed':True,'accounts':2,'checks':checks});print('SMOKE_PASSED',flush=True);return
    assert read('smoke.json')['passed']
    year=int(a.stage);windows={k:v for k,v in read('evaluation_windows.json').items() if k.startswith(a.stage)}
    ssmap={seed:samples(seed,year) for seed in reg['seeds']}
    for key,ds in windows.items():
        assert all(engine.SIGNALS[d]['valid'] for d in ds)
        one('EW31_HOLD',0,key,ds,weights={d:(np.full(30,1/31) if i==0 else None) for i,d in enumerate(ds)})
        one('EW31_DAILY',0,key,ds,weights={d:np.full(30,1/31) for d in ds})
        one('TREND1',0,key,ds,weights=trend_weights(ds))
        for seed in reg['seeds']:
            ss=ssmap[seed]
            for candidate in ['STOCK_ONLY','BINARY','SCALED']:one(candidate,seed,key,ds,ss=ss)
            folder=H/'accounts'/f'SCALED_{seed}_{key}'
            one('MATCHED',seed,key,ds,weights=matched_weights(folder))
    base=reuse();out=pd.concat([base,pd.DataFrame(read('financial_rows.json'))],ignore_index=True);out.to_csv(H/'comparison.csv',index=False)
    write(f'{year}_done.json',{'passed':True,'settings_unchanged':True,'actual':read('execution_ledger.json')['actual']})
    print('YEAR_DONE',year,read('execution_ledger.json')['actual'],flush=True)
if __name__=='__main__':main()
