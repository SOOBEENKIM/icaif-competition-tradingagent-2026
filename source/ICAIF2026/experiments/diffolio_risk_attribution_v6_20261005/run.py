import argparse,json
from pathlib import Path
import numpy as np,pandas as pd
import engine
from common import H,V4,V5,read,write,sha
from signals import compute,close_matrix

def sealed(folder):
    s=json.loads((folder/'sealed.json').read_text());assert all(sha(folder/k)==v for k,v in s['artifact_hashes'].items())
    return json.loads((folder/'summary.json').read_text())

def samples(seed,year):return {p.stem:np.load(p)['samples'] for p in (V4/'forecasts'/f'SHRINK_{seed}_{year}').glob('*.npz')}

def matched(source):
    f=np.load(H/'features.npz');mp={str(d):i for i,d in enumerate(f['days'])};w={}
    for row in json.loads((source/'rounds.json').read_text()):
        if not row['round_id'].endswith('-r1'):continue
        d=row['time'][:10]
        if row['target_weights'] is not None:ex=float(sum(row['target_weights']))
        else:
            q=np.array(row['shares_before']);values=q*f['lastclose'][mp[d]];ex=float(values.sum()/(values.sum()+row['cash_before']))
        w[d]=np.full(30,ex/30)
    return w

def one(candidate,seed,key,days,weights=None,ss=None,fee=.001):
    tag=f'{candidate}_{seed}_{key}';folder=H/'accounts'/tag
    if (folder/'sealed.json').exists():r=sealed(folder)
    else:r=engine.account(tag,days,weights=weights,model='DIV' if candidate=='DIV' else None,samples=ss,fee=fee)
    row={'candidate':candidate,'seed':seed,'year':int(key[:4]),'window':key.split('_')[1],'source_dir':str(folder),**r}
    rows=read('financial_rows.json') if (H/'financial_rows.json').exists() else []
    rows=[x for x in rows if (x['candidate'],x['seed'],x['year'],x['window'])!=(candidate,seed,row['year'],row['window'])];rows.append(row);write('financial_rows.json',rows)
    print('ACCOUNT',candidate,seed,key,round(r['CR']*100,3),round(r['Sharpe'],3),round(r['MDD']*100,3),flush=True);return folder

def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['smoke','2024','2025']);a=parser.parse_args()
    reg=read('preregistration.json');assert all(sha(H/k)==v for k,v in reg['source_hashes'].items())
    z=np.load(H/'quotes.npz');days,c=close_matrix(z['times'],z['quotes']);engine.SIGNALS=compute(days,c);write('signals.json',engine.SIGNALS)
    if a.stage=='smoke':
        checks=[]
        for seed in reg['seeds']:
            ds=read('evaluation_windows.json')['2024_01'];folder=H/'accounts'/f'SMOKE_{seed}'
            if (folder/'sealed.json').exists():r=sealed(folder)
            else:r=engine.account(folder.name,ds,model='BINARY',samples=samples(seed,2024))
            old=sealed(V5/'accounts'/f'BINARY_{seed}_2024_01');e={k:abs(r[k]-old[k]) for k in ['CR','Sharpe','MDD','turnover','fees']};assert max(e.values())<1e-9;e['seed']=seed;checks.append(e)
        write('smoke.json',{'passed':True,'accounts':2,'errors':checks});print('SMOKE_PASSED',flush=True);return
    assert read('smoke.json')['passed'];year=int(a.stage);windows={k:v for k,v in read('evaluation_windows.json').items() if k.startswith(a.stage)}
    ss={seed:samples(seed,year) for seed in reg['seeds']}
    for key,ds in windows.items():
        for seed in reg['seeds']:
            source=V5/'accounts'/f'BINARY_{seed}_{key}';sealed(source)
            path=json.loads((source/'target_path.json').read_text())
            one('BINARY_FEE0',seed,key,ds,weights=path,fee=0.)
            one('BINARY_MATCHED',seed,key,ds,weights=matched(source))
            div=one('DIV',seed,key,ds,ss=ss[seed]);dp=json.loads((div/'target_path.json').read_text())
            one('DIV_FEE0',seed,key,ds,weights=dp,fee=0.)
            one('DIV_MATCHED',seed,key,ds,weights=matched(div))
    base=pd.read_csv(V5/'comparison.csv',dtype={'window':str});base=base[base.candidate.isin(['B0','B1','STOCK_ONLY','EW31_DAILY','TREND1','CURRENT','SCALED','BINARY'])]
    pd.concat([base,pd.DataFrame(read('financial_rows.json'))],ignore_index=True).to_csv(H/'comparison.csv',index=False)
    write(f'{year}_done.json',{'passed':True,'configuration_changed_after_2024':False,'actual':read('execution_ledger.json')['actual']});print('YEAR_DONE',year,read('execution_ledger.json')['actual'],flush=True)
if __name__=='__main__':main()
