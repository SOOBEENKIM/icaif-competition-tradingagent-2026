import argparse,json,subprocess,sys,hashlib
import numpy as np
import pandas as pd
import torch
from common import H,OLD,BASELINES,Budget,read,write,sha
from diffolio import Diffolio,transform_features,draw,scores
from engine_gradient import account

SEEDS=[20261004,20261005]
POLICIES={'P0':'daily_partial25','P1':'daily_partial25_div50'}
def run_fit(stage,seed):
    if (H/'fits'/f'{stage}_{seed}'/'completed.json').exists():return
    write('status.json',{'phase':'FIT','stage':stage,'seed':seed})
    subprocess.run([sys.executable,str(H/'train_direct.py'),stage,str(seed)],cwd=H,check=True)

def forecasts(family,stage,seed,year):
    if family=='F0':return {p.stem:np.load(p)['samples'] for p in (OLD/'forecasts'/f'{stage}_{seed}_{year}').glob('*.npz')}
    checkpoint=H/'fits'/f'{stage}_{seed}'/'checkpoint.pt';ck=torch.load(checkpoint,map_location='cpu',weights_only=False)
    if not torch.backends.mps.is_available():raise RuntimeError('Matched MPS backend required')
    device=torch.device('mps')
    if device.type=='mps':torch.mps.set_per_process_memory_fraction(.45)
    model=Diffolio().to(device);model.load_state_dict(ck['model']);model.eval()
    z=np.load(H/'features_factor_asof.npz');A,M,_=transform_features(z,scaler=ck['scale']);days=z['days'];valid=z['valid'];z.close()
    ids=np.flatnonzero(np.char.startswith(days,str(year)));ss={};folder=H/'forecasts'/f'{stage}_{seed}_{year}';folder.mkdir(parents=True,exist_ok=True)
    for count,j in enumerate(ids):
        assert valid[j],('Invalid input date',days[j])
        p=folder/(str(days[j])+'.npz');identity={'input':hashlib.sha256(A[j].tobytes()+M[j].tobytes()).hexdigest(),'checkpoint':sha(checkpoint),'source':sha(H/'diffolio.py')}
        if p.exists():
            assert json.loads(p.with_suffix('.json').read_text())==identity;values=np.load(p)['samples']
        else:
            Budget().use('origins',identity=f'{stage}_{seed}_{days[j]}')
            values=draw(model,torch.from_numpy(A[j:j+1]).to(device),torch.from_numpy(M[j:j+1]).to(device),np.array(ck['scale']['target_mean']),np.array(ck['scale']['target_std']),seed+777)
            np.savez_compressed(p,samples=values);write(str(p.with_suffix('.json').relative_to(H)),identity)
        ss[str(days[j])]=values
        if count%25==0:print('FORECAST',stage,seed,year,count+1,len(ids),flush=True)
    del model
    if device.type=='mps':torch.mps.empty_cache()
    # Labels loaded after generation; they cannot affect forecasts.
    y=np.load(H/'labels.npz')['target1'];ends=np.concatenate([days[1:],['9999-12-31']]);diags=[]
    hist=np.load(H/'features.npz')['history']
    for j in ids:
        if not np.isfinite(y[j]).all() or ends[j]>f'{year}-12-31':continue
        for predictor,s in [('F1',ss[str(days[j])]),('EMP120',hist[j])]:
            s0=s.mean(axis=0);true=y[j];ic=float(pd.Series(s0).rank().corr(pd.Series(true).rank()))
            diags.append({'date':str(days[j]),'seed':seed,'year':year,'predictor':predictor,'rank_IC':ic,'mean_prediction':float(s0.mean()),'mean_realized':float(true.mean()),**scores(s,true)})
    pd.DataFrame(diags).to_csv(H/f'predictive_{seed}_{year}.csv',index=False)
    return ss

def replay(family,policy,seed,year,window,days,samples=None,weights=None,control=None):
    tag=f'{family}_{policy}_{seed}_{year}_{window}'
    p=H/'accounts'/tag
    if family=='F0' and policy=='P0' and (window=='annual' or year==2025):
        op=OLD/'accounts'/f'GRAD_{seed}_{year}_{window}';r=json.loads((op/'summary.json').read_text());source='preserved_v2'
    elif (p/'sealed.json').exists():
        seal=json.loads((p/'sealed.json').read_text());assert all(sha(p/n)==v for n,v in seal['artifact_hashes'].items());r=json.loads((p/'summary.json').read_text());source='v3_cached'
    else:
        r=account(tag,days,model='D',samples=samples,weights=weights,control=control,policy=POLICIES[policy]);source='new_v3'
        print('ACCOUNT',tag,round(r['CR']*100,4),round(r['Sharpe'],4),round(r['MDD']*100,4),flush=True)
    return {'family':family,'policy':policy,'seed':seed,'year':year,'window':window,'candidate':family+policy,'source':source,**r}

def load_rows():return read('financial_rows.json') if (H/'financial_rows.json').exists() else []
def add_row(rows,row):
    key=(row['family'],row['policy'],row['seed'],row['year'],row['window'])
    rows[:]=[r for r in rows if (r['family'],r['policy'],r['seed'],r['year'],r['window'])!=key];rows.append(row);write('financial_rows.json',rows)

def baselines(year):
    return [{'family':b,'policy':'BASE','seed':0,'year':year,'window':win,'candidate':b,'source':'preserved_baseline',**json.loads((BASELINES/'accounts'/f'{b}_{year}_{win}'/'summary.json').read_text())} for b in ['B0','B1','B2'] for win in ['annual','01','04','07','10']]

def summarize():
    rows=load_rows()+baselines(2024)+baselines(2025);df=pd.DataFrame(rows);df.to_csv(H/'comparison.csv',index=False);ranks=[]
    fixed=['B0','B1','B2','F0P0','F0P1','F1P0','F1P1']
    for seed in SEEDS:
        for year in [2024,2025]:
            for win in ['01','04','07','10']:
                sub=df[(df.year==year)&(df.window==win)&(df.seed.isin([0,seed]))&df.candidate.isin(fixed)].copy()
                # Never compare a rank from an incomplete or changing cohort.
                if set(sub.candidate)!=set(fixed):continue
                for m,asc in [('CR',False),('Sharpe',False),('MDD',True),('turnover',True)]:sub[m+'_rank']=sub[m].rank(method='average',ascending=asc)
                sub['average_rank']=sub[[m+'_rank' for m in ['CR','Sharpe','MDD','turnover']]].mean(axis=1);sub['rank_seed']=seed;ranks+=sub.to_dict('records')
    pd.DataFrame(ranks).to_csv(H/'ranks_fixed7.csv',index=False)
    if ranks:pd.DataFrame(ranks).groupby(['year','candidate']).average_rank.mean().reset_index().to_csv(H/'rank_means_fixed7.csv',index=False)
    pred=[]
    for p in H.glob('predictive_*.csv'):pred.append(pd.read_csv(p))
    if pred:pd.concat(pred).groupby(['year','seed','predictor']).mean(numeric_only=True).reset_index().to_csv(H/'predictive_comparison.csv',index=False)

def development():
    for seed in SEEDS:run_fit('development',seed)
    windows=read('evaluation_windows.json');rows=load_rows()
    for family in ['F0','F1']:
        for seed in SEEDS:
            ss=forecasts(family,'development',seed,2024)
            for policy in ['P0','P1']:
                for name,days in windows.items():
                    if name.startswith('2024_'):add_row(rows,replay(family,policy,seed,2024,name.split('_')[1],days,samples=ss))
            # Exposure-matched diagnostic: exact saved P0 target stock exposure,
            # spread uniformly. This is distinct from deployable feedback P1.
            src=OLD/'accounts'/f'GRAD_{seed}_2024_annual' if family=='F0' else H/'accounts'/f'F1_P0_{seed}_2024_annual'
            path=json.loads((src/'target_path.json').read_text())
            add_row(rows,replay(family+'EQ','P0',seed,2024,'annual',windows['2024_annual'],weights=path,control='matched'))
    summarize()
    rd=pd.read_csv(H/'ranks_fixed7.csv');means=rd[rd.year==2024].groupby('candidate').average_rank.mean()
    chosen=min(['P0','P1'],key=lambda p:means['F1'+p])
    steps={str(s):read(f'fits/development_{s}/completed.json')['selected_step'] for s in SEEDS}
    write('freeze.json',{'policy':chosen,'steps':steps,'2024_ranks':means.to_dict(),'reason':'Lowest mean rank F1 policy over fixed7 cohort, four2024 windows and both fixed seeds','2025_already_seen':True,'source_hashes':{n:sha(H/n) for n in ['paper_core.py','diffolio.py','train_direct.py','engine_gradient.py','allocators_gradient.py','agent.py']}})
    write('status.json',{'phase':'DEVELOPMENT_DONE_REQUIRES_REVIEW','actual':read('execution_ledger.json')['actual'],'policy':chosen})
    print('DEVELOPMENT_DONE',chosen,means.to_dict(),flush=True)

def final():
    frozen=read('freeze.json');chosen=frozen['policy'];windows=read('evaluation_windows.json');rows=load_rows()
    for seed in SEEDS:run_fit('final',seed)
    for family in ['F0','F1']:
        for seed in SEEDS:
            ss=forecasts(family,'final',seed,2025)
            evaluated='P0' if family=='F0' else chosen
            for name,days in windows.items():
                if name.startswith('2025_'):add_row(rows,replay(family,evaluated,seed,2025,name.split('_')[1],days,samples=ss))
            # Complete four-cell annual comparison without testing unselected
            # short-window configurations against already-seen2025 outcomes.
            other='P1' if evaluated=='P0' else 'P0'
            add_row(rows,replay(family,other,seed,2025,'annual',windows['2025_annual'],samples=ss))
    summarize();write('status.json',{'phase':'FROZEN_2025_DONE_REQUIRES_VERIFICATION','actual':read('execution_ledger.json')['actual']})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['development','final']);a=p.parse_args()
    development() if a.stage=='development' else final()
