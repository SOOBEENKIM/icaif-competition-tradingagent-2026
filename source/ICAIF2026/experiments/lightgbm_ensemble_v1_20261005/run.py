import argparse, json, time, sys, os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from common import H,R,V6,BUNDLE,BASE,Budget,read,write,sha,now
from features import build
from predictor import lgb,joint_samples,mixture,IndependentLightGBM

PARAMS={'objective':'regression','metric':'l2','learning_rate':.03,'num_leaves':7,'max_depth':3,
        'min_data_in_leaf':200,'lambda_l2':10.,'feature_fraction':1.,'bagging_fraction':1.,
        'num_threads':4,'deterministic':True,'force_col_wise':True,'seed':20261005,'verbosity':-1}
FOLDS=[('2022-01-01','2022-07-01'),('2022-07-01','2023-01-01'),('2023-01-01','2023-07-01'),
       ('2023-07-01','2024-01-01'),('2024-01-01','2024-07-01'),('2024-07-01','2025-01-01')]

def load():
    z=np.load(H/'gbm_features.npz');d={k:z[k] for k in z.files};z.close()
    yy=np.load(BUNDLE/'labels.npz')['target1'];d['target']=np.log1p(yy)
    d['label_end']=np.r_[d['days'][1:],['9999-12-31']]
    d['eligible']=d['valid']&np.isfinite(d['target']).all(axis=1)
    return d

def prepare():
    if (H/'preregistration.json').exists():
        Budget().check_time();print('REGISTERED_ALREADY',flush=True);return
    z=np.load(H/'quotes.npz');data=build(z['times'],z['quotes']);q=z['quotes'];times=z['times']
    y=np.load(BUNDLE/'labels.npz')['target1'];computed=data['daily_open'][1:]/data['daily_open'][:-1]-1
    err=np.nanmax(np.abs(computed-y[:-1]));assert err<1e-14
    pivot='2024-01-02';altered=q.copy();altered[np.array([str(t)[:10]>=pivot for t in times]),:,:4]*=1.231
    alt=build(times,altered);past=data['days']<=pivot
    assert np.array_equal(data['features'][past],alt['features'][past],equal_nan=True)
    assert all(data['feature_end'][i]<data['days'][i] for i in np.flatnonzero(data['valid']))
    names=data.pop('feature_names');np.savez_compressed(H/'gbm_features.npz',**data)
    write('input_audit.json',{'passed':True,'features_shape':list(data['features'].shape),'feature_names':names,'feature_count':len(names),'symbols':z['symbols'].tolist(),'target':'log(next R1 open / current R1 open)','label_reconstruction_max_error':float(err),'completed_day_lag':1,'future_price_perturbation_invariant':True,'input_price_only':True,'no_news_macro_or_diffolio_hidden_features':True,'lookback_trading_days':63,'calendar_context':'Longest feature uses 60 price changes, hence 61 previous completed trading days; independent from Diffolio representation.'})
    deps=json.loads((H/'deps/dependency_installation.json').read_text())
    reg={'started_utc':now().isoformat(),'limits':{'fits':8,'accounts':32,'origins':2600,'wall_seconds':5400},'seeds':[20261004,20261005],
         'params':PARAMS,'boost_rounds':200,'hyperparameter_grid':False,'folds':FOLDS,'feature_names':names,'lightgbm_version':lgb.__version__,
         'ensemble_weight':.5,'weights_selected_on_2024_2025':False,'policy':'Frozen v6 DIV risk and allocator; R1 only; 25% update; conditional top-three concentration <=50%; transaction fee0.1%',
         'reuse':'Original v6 accounts and SHRINK forecasts and preserved simple strategy accounts reused; Diffolio fits0',
         'evaluation':{'years':[2024,2025],'annual':True,'short':'same Jan/Apr/Jul/Oct first15 trading days','2025_is_already_seen':True},
         'acceptance':'At fixed settings, ensemble must improve short-window four-metric mean rank and average net CR against frozen DIV in BOTH years, without worsening two-seed annual mean Sharpe or MDD. Isolated seed gain is insufficient. No retuning after results.',
         'risks':['hourly execution prices and bar availability are research proxies','static training OOF residual distribution may miss volatility regimes','v6 concentration/risk projection can override profit-only holds; unchanged across candidates','v6 macro vintage is not certified; independent LightGBM uses only provided OHLCV'],
         'protected_files':{str(V6/'quotes.npz'):sha(V6/'quotes.npz'),str(V6/'features.npz'):sha(V6/'features.npz'),str(R/'data/raw/hourly_market_data_2021_2026.parquet'):sha(R/'data/raw/hourly_market_data_2021_2026.parquet')},
         'source_hashes':{p.name:sha(p) for p in H.glob('*.py')},'dependencies':deps,'dependency_synthetic_fit_smoke':1}
    write('preregistration.json',reg);write('execution_ledger.json',{'actual':{'fits':0,'accounts':0,'origins':0},'events':[]})
    print('PREPARED',list(data['features'].shape),len(names),flush=True)

def fit_one(name,data,mask):
    folder=H/'fits'/name
    if (folder/'completed.json').exists():
        info=json.loads((folder/'completed.json').read_text());assert sha(folder/'booster.txt')==info['booster_sha256']
        return lgb.Booster(model_file=str(folder/'booster.txt'))
    assert not folder.exists(),'Inspect partial fit: '+name
    Budget().use('fits',identity=name);folder.mkdir(parents=True);start=time.monotonic()
    xx=data['features'][mask].reshape(-1,data['features'].shape[-1]);yy=data['target'][mask].reshape(-1)
    names=read('preregistration.json')['feature_names'];train=lgb.Dataset(xx,label=yy,feature_name=names,categorical_feature=['asset_id'],free_raw_data=True)
    losses=[];model=lgb.train(PARAMS,train,num_boost_round=200,valid_sets=[train],valid_names=['train'],callbacks=[lgb.record_evaluation({'train':{}})] )
    model.save_model(str(folder/'booster.txt'))
    gains=dict(zip(names,model.feature_importance(importance_type='gain').tolist()))
    info={'fit':name,'params':PARAMS,'rounds':model.current_iteration(),'train_days':int(mask.sum()),'stock_rows':len(yy),'min_day':str(data['days'][mask][0]),'max_feature_end':str(data['feature_end'][mask][-1]),'max_label_end':str(data['label_end'][mask][-1]),'feature_names':names,'booster_sha256':sha(folder/'booster.txt'),'feature_gain':gains,'seconds':time.monotonic()-start,'label_mask_digest':__import__('hashlib').sha256(np.ascontiguousarray(yy).tobytes()).hexdigest()}
    write(f'fits/{name}/completed.json',info);print('FIT_COMPLETE',name,int(mask.sum()),flush=True);return model

def train():
    if (H/'train_done.json').exists():return
    d=load();pred=np.full_like(d['target'],np.nan);fold_rows=[]
    for idx,(begin,end) in enumerate(FOLDS):
        mask=d['eligible']&(d['label_end']<begin);vv=d['eligible']&(d['days']>=begin)&(d['label_end']<end)
        model=fit_one(f'oof_{idx}',d,mask)
        assert max(d['label_end'][mask].tolist())<min(d['days'][vv].tolist())
        pred[vv]=model.predict(d['features'][vv].reshape(-1,d['features'].shape[-1]),num_threads=4).reshape(-1,30)
        fold_rows.append({'fold':idx,'train_label_end':max(d['label_end'][mask].tolist()),'validation_first_decision':min(d['days'][vv].tolist()),'validation_label_end':max(d['label_end'][vv].tolist()),'validation_days':int(vv.sum())})
    np.savez_compressed(H/'oof_predictions.npz',log_mean=pred,days=d['days'],label_end=d['label_end'])
    write('oof_causality.json',{'passed':True,'folds':fold_rows,'no_random_cross_validation':True,'same_date_all30_in_same_fold':True})
    for year in [2024,2025]:
        boundary=f'{year}-01-01';mask=d['eligible']&(d['label_end']<boundary)
        model=fit_one(f'eval_{year}',d,mask)
        valid=d['eligible']&(d['label_end']<boundary)&np.isfinite(pred).all(axis=1)
        residual=d['target'][valid]-pred[valid]
        assert residual.shape[0]>=200
        # Joint WHOLE-DAY vectors preserve cross-stock dependence. Equal-spaced
        # historical rows, fixed before forecast outcomes, avoid stochastic daily churn.
        selected=np.unique(np.linspace(0,len(residual)-1,100).astype(int));assert len(selected)==100
        selected_rows=residual[selected];selected_rows-=selected_rows.mean(axis=0)
        folder=H/'calibration';folder.mkdir(exist_ok=True);p=folder/f'{year}.npz'
        np.savez_compressed(p,residuals=selected_rows,source_days=d['days'][valid][selected])
        write(f'calibration/{year}.json',{'sha256':sha(p),'OOF_days':int(valid.sum()),'max_label_end':max(d['label_end'][valid].tolist()),'evaluation_boundary':boundary,'samples':100,'centered_only_no_mean_bias_added':True,'whole_day_vector_sampling':True,'residual_empirical_bias_per_asset':residual.mean(axis=0).tolist()})
    write('train_done.json',{'passed':True,'actual':read('execution_ledger.json')['actual']})

def forecast():
    if (H/'forecast_done.json').exists():return
    d=load();rows=[];wins=read('evaluation_windows.json')
    for year in [2024,2025]:
        model=IndependentLightGBM(year);folder=H/'forecasts'/f'G_{year}';folder.mkdir(parents=True,exist_ok=True)
        for day in wins[f'{year}_annual']:
            j=int(np.flatnonzero(d['days']==day)[0]);p=folder/f'{day}.npz'
            if p.exists():continue
            Budget().use('origins',identity='LightGBM_'+day)
            ss,mu=model.predict(d['features'][j]);np.savez_compressed(p,samples=ss,log_mean=mu)
    write('forecast_done.json',{'passed':True,'actual':read('execution_ledger.json')['actual']})

def sealed(folder):
    s=json.loads((folder/'sealed.json').read_text());assert all(sha(folder/k)==v for k,v in s['artifact_hashes'].items())
    return json.loads((folder/'summary.json').read_text())

def sample_map(folder):
    return {p.stem:np.load(p)['samples'] for p in sorted(folder.glob('*.npz'))}

def trade():
    import engine
    from signals import close_matrix,compute
    z=np.load(H/'quotes.npz');days,closes=close_matrix(z['times'],z['quotes']);engine.SIGNALS=compute(days,closes)
    if not (H/'smoke_done.json').exists():
        checks=[]
        ds=read('evaluation_windows.json')['2024_01']
        for seed in [20261004,20261005]:
            folder=H/'accounts'/f'SMOKE_DIV_{seed}';ss=sample_map(BUNDLE/'forecasts'/f'SHRINK_{seed}_2024')
            if (folder/'sealed.json').exists():r=sealed(folder)
            else:r=engine.account(folder.name,ds,model='DIV',samples=ss)
            old=sealed(V6/'accounts'/f'DIV_{seed}_2024_01');errors={k:abs(r[k]-old[k]) for k in ['CR','Sharpe','MDD','turnover','fees']}
            assert max(errors.values())<1e-9,errors;checks.append({'seed':seed,'errors':errors})
        write('smoke_done.json',{'passed':True,'checks':checks})
    rows=[]
    for year in [2024,2025]:
        gb=sample_map(H/'forecasts'/f'G_{year}');win={k:v for k,v in read('evaluation_windows.json').items() if k.startswith(str(year))}
        dif={seed:sample_map(BUNDLE/'forecasts'/f'SHRINK_{seed}_{year}') for seed in [20261004,20261005]}
        for seed in [20261004,20261005]:
            for key,ds in win.items():
                folder=V6/'accounts'/f'DIV_{seed}_{key}';r=sealed(folder)
                rows.append({'candidate':'DIV','seed':seed,'year':year,'window':key.split('_')[1],'source_dir':str(folder),**r})
        for key,ds in win.items():
            folder=H/'accounts'/f'G_0_{key}'
            if (folder/'sealed.json').exists():r=sealed(folder)
            else:r=engine.account(folder.name,ds,model='DIV',samples=gb)
            rows.append({'candidate':'G','seed':0,'year':year,'window':key.split('_')[1],'source_dir':str(folder),**r})
            print('ACCOUNT G',key,{k:round(r[k],6) for k in ['CR','Sharpe','MDD','turnover']},flush=True)
        for seed in [20261004,20261005]:
            # Same 100 samples from each distribution: uniform 200-row mixture.
            mix={day:mixture(dif[seed][day],gb[day]) for day in gb}
            for key,ds in win.items():
                folder=H/'accounts'/f'E50_{seed}_{key}'
                if (folder/'sealed.json').exists():r=sealed(folder)
                else:r=engine.account(folder.name,ds,model='DIV',samples=mix)
                rows.append({'candidate':'E50','seed':seed,'year':year,'window':key.split('_')[1],'source_dir':str(folder),**r})
                print('ACCOUNT E50',seed,key,{k:round(r[k],6) for k in ['CR','Sharpe','MDD','turnover']},flush=True)
    base=pd.read_csv(BASE/'comparison.csv',dtype={'window':str})
    # Fixed simple controls; stock-only remains preserved but not duplicated into
    # primary cohort because it is a separate Diffolio allocation constraint.
    base=base[base.candidate.isin(['B0','B1','B2','EW31_DAILY','TREND1'])]
    pd.concat([base,pd.DataFrame(rows)],ignore_index=True).to_csv(H/'comparison.csv',index=False)
    write('trade_done.json',{'passed':True,'actual':read('execution_ledger.json')['actual']})

def metrics(samples,y):
    mean=samples.mean(axis=0);lo,hi=np.quantile(samples,[.05,.95],axis=0)
    crps=(np.abs(samples-y).mean(axis=0)-.5*np.abs(samples[:,None,:]-samples[None,:,:]).mean(axis=(0,1))).mean()
    ic=float(spearmanr(mean,y).statistic)
    return {'MSE':float(np.mean((mean-y)**2)),'MAE':float(np.mean(np.abs(mean-y))),'bias':float(np.mean(mean-y)),'IC':ic if np.isfinite(ic) else 0.,'CRPS':float(crps),'coverage90':float(np.mean((y>=lo)&(y<=hi))),'width90':float(np.mean(hi-lo))}

def analyze():
    d=load();prediction=[];complement=[]
    for year in [2024,2025]:
        gb=sample_map(H/'forecasts'/f'G_{year}')
        dif={seed:sample_map(BUNDLE/'forecasts'/f'SHRINK_{seed}_{year}') for seed in [20261004,20261005]}
        for day,g in gb.items():
            j=int(np.flatnonzero(d['days']==day)[0]);yy=np.expm1(d['target'][j])
            if not np.isfinite(yy).all():continue
            prediction.append({'candidate':'G','seed':0,'year':year,'day':day,**metrics(g,yy)})
            for seed in dif:
                s=dif[seed][day]
                for name,ss in [('DIV',s),('E50',mixture(s,g))]:prediction.append({'candidate':name,'seed':seed,'year':year,'day':day,**metrics(ss,yy)})
                complement.append({'year':year,'day':day,'seed':seed,'error_correlation':float(np.corrcoef(s.mean(axis=0)-yy,g.mean(axis=0)-yy)[0,1]),'signal_correlation':float(np.corrcoef(s.mean(axis=0),g.mean(axis=0))[0,1]),'G_wins_MSE':bool(np.mean((g.mean(axis=0)-yy)**2)<np.mean((s.mean(axis=0)-yy)**2))})
    pf=pd.DataFrame(prediction);pf.to_csv(H/'prediction_metrics.csv',index=False);pf.groupby(['year','candidate','seed']).mean(numeric_only=True).to_csv(H/'prediction_means.csv')
    pd.DataFrame(complement).to_csv(H/'complementarity.csv',index=False)
    table=pd.read_csv(H/'comparison.csv',dtype={'window':str});annual=table[table.window=='annual']
    annual.to_csv(H/'annual_each.csv',index=False);annual.groupby(['year','candidate'])[['CR','Sharpe','MDD','turnover','fees','exposure']].mean().to_csv(H/'annual_means.csv')
    ranks=[]
    # Official PER-METRIC ties use the average of occupied ranks. Competition
    # positions (1,1,3) apply only after a complete four-metric/score tie.
    # Best-occupied-rank is retained solely as a labeled sensitivity result.
    for year in [2024,2025]:
        for seed in [20261004,20261005]:
            for window in ['01','04','07','10']:
                block=table[(table.year==year)&(table.window==window)&((table.seed==seed)|(table.seed==0))].copy()
                assert set(block.candidate)=={'B0','B1','B2','EW31_DAILY','TREND1','DIV','G','E50'} and len(block)==8
                for metric,ascending in [('CR',False),('Sharpe',False),('MDD',True),('turnover',True)]:
                    block['rank_'+metric]=block[metric].rank(method='average',ascending=ascending)
                    block['best_occupied_rank_'+metric]=block[metric].rank(method='min',ascending=ascending)
                block['mean_rank']=block[['rank_'+k for k in ['CR','Sharpe','MDD','turnover']]].mean(axis=1)
                block['mean_best_occupied_rank_sensitivity']=block[['best_occupied_rank_'+k for k in ['CR','Sharpe','MDD','turnover']]].mean(axis=1)
                block['paired_seed']=seed;ranks.append(block)
    ranks=pd.concat(ranks);ranks.to_csv(H/'short_ranks_fixed8.csv',index=False)
    rm=ranks.groupby(['year','candidate'])[['mean_rank','mean_best_occupied_rank_sensitivity','CR','Sharpe','MDD','turnover']].mean()
    rm.to_csv(H/'short_rank_means.csv')
    accepted=True;criteria=[]
    am=annual.groupby(['year','candidate'])[['CR','Sharpe','MDD']].mean()
    for year in [2024,2025]:
        a,b=am.loc[(year,'E50')],am.loc[(year,'DIV')]
        check={'year':year,'short_rank_improves':bool(rm.loc[(year,'E50'),'mean_rank']<rm.loc[(year,'DIV'),'mean_rank']),'short_net_CR_improves':bool(rm.loc[(year,'E50'),'CR']>rm.loc[(year,'DIV'),'CR']),'annual_Sharpe_not_worse':bool(a.Sharpe>=b.Sharpe),'annual_MDD_not_worse':bool(a.MDD<=b.MDD)}
        accepted &= all(v for k,v in check.items() if k!='year');criteria.append(check)
    write('conclusion.json',{'accepted':bool(accepted),'criteria':criteria,'no_retuning':True,'ranking_cohort':8,'ranking_is_not_official_live_competition':True})
    os.environ['MPLCONFIGDIR']=str(H/'.mpl_cache');import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    for year in [2024,2025]:
        fig,ax=plt.subplots(figsize=(11,5))
        for candidate,seed in [('B1',0),('DIV',20261004),('DIV',20261005),('G',0),('E50',20261004),('E50',20261005)]:
            row=annual[(annual.year==year)&(annual.candidate==candidate)&(annual.seed==seed)].iloc[0]
            marks=json.loads((Path(row.source_dir)/'marks.json').read_text());pts={x['time']:x['nav'] for x in marks};ts=sorted(pts)
            ax.plot(pd.to_datetime(ts),[pts[t] for t in ts],label=f'{candidate} {str(seed)[-2:] if seed else ""}',linewidth=1.)
        ax.set(title=f'{year} | hourly execution proxy, fees included',ylabel='NAV (USD)');ax.legend(ncol=3);ax.grid(alpha=.2);fig.tight_layout();fig.savefig(H/f'nav_{year}.png',dpi=150);plt.close(fig)
    print('ANALYSIS_COMPLETE',read('conclusion.json'),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','train','forecast','trade','analyze','all']);a=p.parse_args()
    for name,fn in [('prepare',prepare),('train',train),('forecast',forecast),('trade',trade),('analyze',analyze)]:
        if a.stage in ['all',name]:fn()
if __name__=='__main__':main()
