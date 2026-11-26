"""Bounded, chronological AttentionLSTM transfer experiment. No remote submissions."""
from pathlib import Path
import argparse, copy, datetime, json, time, warnings
import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset, DataLoader
from common import H, R, read, write, sha, Budget
from fgdpo_core import AttentionLSTM
from fgdpo_loss import custom_loss_11

CFG = read('config.json')

def capped_weights(w):
    """Proportional redistribution on the long-only simplex, same in fit/evaluation."""
    # Already-feasible softmax stays unchanged. Fix capped coordinates and
    # redistribute residual mass over free coordinates; no finance threshold.
    original = w
    fixed = torch.zeros_like(w, dtype=torch.bool)
    for _ in range(w.shape[-1]):
        newly_fixed = (~fixed) & (w > .3)
        if not bool(newly_fixed.any()):
            break
        fixed = fixed | newly_fixed
        free_base = torch.where(fixed, torch.zeros_like(w), original)
        remaining = 1 - .3 * fixed.sum(dim=-1, keepdim=True)
        w = torch.where(fixed, torch.full_like(w, .3),
                        free_base * remaining / free_base.sum(dim=-1, keepdim=True))
    assert torch.isfinite(w).all() and bool((w >= 0).all())
    assert bool((w <= .300001).all())
    return w

def daily_arrays(quotes, times):
    labels = np.array([x[:10] for x in times])
    days = np.unique(labels)
    result = np.full((len(days), 30, 5), np.nan)
    complete = np.zeros((len(days), 30), bool)
    for j, d in enumerate(days):
        q = quotes[labels == d]
        ok = np.isfinite(q).all(axis=(0, 2)) & (q[:, :, :4] > 0).all(axis=(0, 2)) & (q[:, :, 4] >= 0).all(axis=0)
        complete[j] = ok
        result[j, ok, 0] = q[0, ok, 0]
        result[j, ok, 1] = q[:, ok, 1].max(axis=0)
        result[j, ok, 2] = q[:, ok, 2].min(axis=0)
        result[j, ok, 3] = q[-1, ok, 3]
        result[j, ok, 4] = q[:, ok, 4].sum(axis=0)
    return days, result, complete

def features(daily, complete):
    """Every row uses only that completed session and earlier sessions."""
    o, high, low, close, volume = (daily[:, :, i] for i in range(5))
    prev_c = np.vstack([np.full((1, 30), np.nan), close[:-1]])
    prev_v = np.vstack([np.full((1, 30), np.nan), volume[:-1]])
    with np.errstate(divide='ignore', invalid='ignore'):
        ret = close / prev_c - 1
        vchange = np.log1p(volume) - np.log1p(prev_v)
        range_proxy = (high - low) / close
        trailing_v = pd.DataFrame(volume).rolling(20, min_periods=5).median().to_numpy()
        volume_proxy = volume / trailing_v - 1
        illiquidity = np.abs(ret) / (close * volume) * 1e8
    per_stock = np.stack([ret, vchange, range_proxy, volume_proxy, illiquidity], axis=-1)
    per_stock[~np.isfinite(per_stock)] = np.nan
    # Availability itself is observed when the session ends. No future fills.
    availability = np.isfinite(per_stock).all(axis=-1).astype(float)
    market_proxy = pd.DataFrame(ret).mean(axis=1).to_numpy()[:, None]
    x = np.concatenate([per_stock.reshape(len(daily), -1), market_proxy, availability], axis=1)
    x[~np.isfinite(x)] = np.nan
    return x

def prepare():
    if (H/'data.npz').exists():
        return
    z = np.load(H/'quotes.npz')
    days, daily, complete = daily_arrays(z['quotes'], z['times'])
    x = features(daily, complete)
    opens = daily[:, :, 0]
    with np.errstate(divide='ignore', invalid='ignore'):
        returns = opens[1:] / opens[:-1] - 1
    valid_y = np.isfinite(returns).all(axis=1) & (returns > -1).all(axis=1)
    all_origins = np.array([i for i in range(CFG['lookback'], len(days)-CFG['horizon'])
                            if valid_y[i:i+CFG['horizon']].all()])
    train = all_origins[days[all_origins+CFG['horizon']] < CFG['train_label_end_before']]
    val = all_origins[(days[all_origins] >= CFG['validation_origin_start']) &
                      (days[all_origins+CFG['horizon']] <= CFG['validation_label_end_max'])]
    assert len(train) >= 100 and len(val) >= 30
    assert days[train.max()+CFG['horizon']] < days[val.min()]
    # Scaler rows are the union of TRAIN input windows only, not future labels.
    scaler_rows = np.unique(np.concatenate([np.arange(i-CFG['lookback'], i) for i in train]))
    raw = x[scaler_rows]
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        median = np.nanmedian(raw, axis=0)
        q25, q75 = np.nanpercentile(raw, [25,75], axis=0)
    scale = np.where(q75-q25 > 1e-12, q75-q25, 1.)
    scaled = (np.where(np.isfinite(x), x, median) - median) / scale
    assert np.isfinite(scaled).all()
    np.savez_compressed(H/'data.npz', days=days, daily=daily, complete=complete,
                        raw_features=x, scaled_features=scaled.astype(np.float32),
                        returns=returns.astype(np.float32), train=train, val=val,
                        median=median, scale=scale, scaler_rows=scaler_rows,
                        symbols=z['symbols'])
    write('data_audit.json', {
        'input_shape':[180,181], 'output_shape':[30], 'train_examples':len(train),
        'val_examples':len(val), 'train_origin_min':str(days[train.min()]),
        'train_origin_max':str(days[train.max()]),
        'train_label_end_max':str(days[train.max()+CFG['horizon']]),
        'validation_origin_min':str(days[val.min()]), 'validation_origin_max':str(days[val.max()]),
        'validation_label_end_max':str(days[val.max()+CFG['horizon']]),
        'scaler_last_date':str(days[scaler_rows.max()]),
        'labels':'60 future R1-open-to-next-R1-open simple returns; training/validation ONLY',
        'input':'180 completed daily sessions, strictly earlier than each origin',
        'features_per_stock':['close_to_close_return','log_volume_change','intraday_range_proxy_not_bid_ask',
                              'volume_relative_to_trailing20median_not_shares_turnover','Amihud_illiquidity_proxy'],
        'additional_features':['equal_weight_market_return_proxy','30 missing-observation indicators'],
        'missing_policy':'Keep calendar rows; median imputation from training input rows only + flags. Exclude invalid future targets.',
        'complete_day_missing_stock_observations':int((~complete).sum()),
        'external_data_used':False, 'quote_hash':sha(H/'quotes.npz'),
    })
    print('DATA', read('data_audit.json'), flush=True)

def tensors(z, ids):
    x = np.stack([z['scaled_features'][i-CFG['lookback']:i] for i in ids])
    y = np.stack([z['returns'][i:i+CFG['horizon']] for i in ids])
    return torch.from_numpy(x), torch.from_numpy(y)

def objective(model, x, y):
    w = capped_weights(model(x))
    portfolio = (y * w[:,None,:]).sum(-1)
    return custom_loss_11(w, y, portfolio, **CFG['loss'])

def train(seed):
    folder = H/'fits'/str(seed)
    if (folder/'completed.json').exists():
        assert sha(folder/'checkpoint.pt') == json.loads((folder/'completed.json').read_text())['checkpoint_hash']
        return
    assert not folder.exists(), 'Partial fit: use explicit recovery, never duplicate silently'
    Budget().use('fits', 1, str(seed)); folder.mkdir(parents=True)
    start = time.monotonic(); torch.manual_seed(seed); np.random.seed(seed)
    z = np.load(H/'data.npz')
    tx, ty = tensors(z,z['train']); vx,vy = tensors(z,z['val'])
    dl = DataLoader(TensorDataset(tx,ty),batch_size=CFG['batch_size'],shuffle=True,
                    generator=torch.Generator().manual_seed(seed),num_workers=0)
    model = AttentionLSTM(input_size=181,num_stocks=30,**CFG['model'])
    opt = torch.optim.AdamW(model.parameters(), **CFG['optimizer'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt,factor=.5,patience=10,min_lr=1e-6)
    initial = copy.deepcopy(model.state_dict())
    model.eval()
    with torch.no_grad(): initial_val=float(objective(model,vx,vy))
    best=float('inf'); best_epoch=0; stale=0; logs=[]; before=np.concatenate([p.detach().numpy().ravel() for p in model.parameters()])
    for epoch in range(1,CFG['epochs']+1):
        Budget().check_time(); model.train(); losses=[]; maxgrad=0.
        for x,y in dl:
            opt.zero_grad(set_to_none=True);loss=objective(model,x,y)
            assert torch.isfinite(loss), 'Non-finite loss'
            loss.backward()
            assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
            g=torch.nn.utils.clip_grad_norm_(model.parameters(),CFG['clip_grad_norm']); maxgrad=max(maxgrad,float(g))
            opt.step();losses.append(float(loss.detach()))
        model.eval()
        with torch.no_grad():vl=float(objective(model,vx,vy))
        assert np.isfinite(vl)
        scheduler.step(vl)
        if vl < best-1e-6:
            best=vl; best_epoch=epoch; stale=0
            tmp=folder/'checkpoint.tmp';torch.save(model.state_dict(),tmp);tmp.replace(folder/'checkpoint.pt')
        else:stale+=1
        row={'epoch':epoch,'train_loss':float(np.mean(losses)),'val_loss':vl,'best_epoch':best_epoch,
             'lr':opt.param_groups[0]['lr'],'max_preclip_gradient_norm':maxgrad,'elapsed_seconds':time.monotonic()-start}
        logs.append(row);pd.DataFrame(logs).to_csv(folder/'training_log.csv',index=False)
        if epoch==1 or epoch%10==0:print('FIT',seed,row,flush=True)
        if epoch>=CFG['min_epochs'] and stale>=CFG['patience']:break
    trained=torch.load(folder/'checkpoint.pt',map_location='cpu',weights_only=True)
    model.load_state_dict(trained);model.eval()
    after=np.concatenate([p.detach().numpy().ravel() for p in model.parameters()])
    assert np.max(np.abs(before-after))>1e-6, 'No parameter updates'
    with torch.no_grad():
        ew=torch.full((len(vy),30),1/30)
        ewloss=float(custom_loss_11(ew,vy,(vy*ew[:,None,:]).sum(-1),**CFG['loss']))
        w=capped_weights(model(vx));raw_w=model(vx)
    write('fits/'+str(seed)+'/completed.json',{
        'seed':seed,'epochs_completed':epoch,'best_epoch':best_epoch,'initial_val_loss':initial_val,
        'best_val_loss':best,'uniform_val_loss':ewloss,'parameter_count':sum(p.numel() for p in model.parameters()),
        'max_parameter_change':float(np.max(np.abs(before-after))),
        'val_weight_min':float(w.min()),'val_weight_max':float(w.max()),
        'val_mean_L1_to_uniform':float((w-ew).abs().sum(-1).mean()),
        'val_mean_L1_between_consecutive_inputs':float((w[1:]-w[:-1]).abs().sum(-1).mean()),
        'validation_cap_applied_count':int((raw_w.max(-1).values>.3).sum()),
        'checkpoint_hash':sha(folder/'checkpoint.pt'),'wall_seconds':time.monotonic()-start,
        'selected_by':'Purged pre-2024 validation loss only; no 2024/2025 selection',
        'data_audit':read('data_audit.json'), 'config_hash':sha(H/'config.json')})
    print('FIT_DONE',seed,read('fits/'+str(seed)+'/completed.json'),flush=True)

def predict(seed):
    folder=H/'forecasts'/str(seed)
    if (folder/'sealed.json').exists():
        assert sha(folder/'weights.npz')==json.loads((folder/'sealed.json').read_text())['weights_hash'];return
    assert not folder.exists(), 'Partial forecast requires explicit recovery'
    folder.mkdir(parents=True)
    z=np.load(H/'data.npz');days=z['days'];ids=np.flatnonzero((days>='2024-01-01')&(days<='2025-12-31'))
    Budget().use('inference_origins',len(ids),str(seed))
    model=AttentionLSTM(input_size=181,num_stocks=30,**CFG['model'])
    model.load_state_dict(torch.load(H/'fits'/str(seed)/'checkpoint.pt',weights_only=True,map_location='cpu'));model.eval()
    out=[];raw=[]
    with torch.no_grad():
        for start in range(0,len(ids),32):
            x=torch.from_numpy(np.stack([z['scaled_features'][i-180:i] for i in ids[start:start+32]]))
            rw=model(x);out.append(capped_weights(rw).numpy().astype(float));raw.append(rw.numpy().astype(float))
    w=np.concatenate(out);rw=np.concatenate(raw)
    assert np.isfinite(w).all() and w.min()>=0 and w.max()<=.300001
    assert np.max(np.abs(w.sum(-1)-1))<2e-6
    # Float32 sum error is normalized before schema decimal serialization.
    # Reapply a precise cap in float64 with the same proportional rule.
    for k in range(len(w)):
        orig=w[k]/w[k].sum();fixed=np.zeros(30,bool);a=orig.copy()
        for _ in range(30):
            new=(~fixed)&(a>.3)
            if not new.any():break
            fixed |= new;base=np.where(fixed,0.,orig)
            a=np.where(fixed,.3,base*(1-.3*fixed.sum())/base.sum())
        w[k]=a
    np.savez_compressed(folder/'weights.npz',days=days[ids],weights=w,raw_softmax=rw)
    frame=pd.DataFrame(w,columns=z['symbols']);frame.insert(0,'date',days[ids]);frame['cash']=1-w.sum(-1);frame.to_csv(folder/'all_weights.csv',index=False)
    # Deliberately alter all origin-day and later OHLCV: past features unchanged.
    with np.load(H/'quotes.npz') as qz:
        q=qz['quotes'].copy();times=qz['times'];origin=str(days[ids[0]])
        q[np.array([t[:10] >= origin for t in times])] *= 7
        md,ma,mc=daily_arrays(q,times);mf=features(ma,mc);i=ids[0]
        assert np.array_equal(mf[i-180:i],z['raw_features'][i-180:i],equal_nan=True)
        scaled=(np.where(np.isfinite(mf[i-180:i]),mf[i-180:i],z['median'])-z['median'])/z['scale']
        with torch.no_grad():
            a=capped_weights(model(torch.tensor(scaled[None],dtype=torch.float32)))
            b=capped_weights(model(torch.tensor(z['scaled_features'][i-180:i][None])))
        assert torch.equal(a,b), 'Future mutation affected inference'
    seal={'seed':seed,'origins':len(ids),'weights_hash':sha(folder/'weights.npz'),
          'checkpoint_hash':sha(H/'fits'/str(seed)/'checkpoint.pt'),
          'future_mutation_test_passed':True,'cap_applied_origins':int((rw.max(-1)>.3).sum()),
          'input_endpoint_rule':'Last input session strictly before decision day',
          'target_horizon':60,'model_not_refit_or_tuned_using_2024_or_2025':True}
    write('forecasts/'+str(seed)+'/sealed.json',seal);print('FORECAST',seal,flush=True)

def one(candidate,seed,key,ds,weights=None,model=None):
    import engine
    tag=f'{candidate}_{seed}_{key}';folder=H/'accounts'/tag
    if (folder/'sealed.json').exists():
        seal=json.loads((folder/'sealed.json').read_text());assert all(sha(folder/n)==v for n,v in seal['artifact_hashes'].items())
        result=json.loads((folder/'summary.json').read_text())
    else:result=engine.account(tag,ds,weights=weights,model=model)
    result.update(candidate=candidate,seed=seed,year=int(key[:4]),window=key.split('_')[1],source_dir=str(folder),reused=False)
    print('ACCOUNT',candidate,seed,key,round(result['CR']*100,3),round(result['Sharpe'],3),round(result['turnover']*100,3),flush=True)
    return result

def evaluate():
    windows=json.loads((R/'experiments/diffolio_risk_attribution_v6_20261005/evaluation_windows.json').read_text())
    rows=[]
    # Static controls and DIV were already simulated and sealed: reuse directly.
    b=pd.read_csv(R/'benchmarks/preserved_controls_20261005/comparison.csv')
    d=pd.read_csv(R/'experiments/diffolio_risk_attribution_v6_20261005/comparison.csv')
    for frame,names in [(b,['B0','B1','B2']),(d,['DIV'])]:
        for _,r in frame[frame.candidate.isin(names)].iterrows():
            folder=Path(r.source_dir);seal=json.loads((folder/'sealed.json').read_text())
            assert all(sha(folder/n)==s for n,s in seal['artifact_hashes'].items())
            rr=r.to_dict();rr['reused']=True;rows.append(rr)
    for key,ds in windows.items():
        quarter=lambda day: (day[:4],(int(day[5:7])-1)//3)
        rebalance=[i==0 or quarter(ds[i])!=quarter(ds[i-1]) for i in range(len(ds))]
        ew={day:np.full(30,1/30) if rebalance[i] else None for i,day in enumerate(ds)}
        rows.append(one('EW_QUARTERLY',0,key,ds,weights=ew))
        for seed in CFG['seeds']:
            z=np.load(H/'forecasts'/str(seed)/'weights.npz');pred=dict(zip(z['days'],z['weights']))
            for policy in CFG['policies']:
                weights={day:pred[day] if policy=='DAILY' or rebalance[i] else None for i,day in enumerate(ds)}
                rows.append(one('ALSTM_'+policy,seed,key,ds,weights=weights))
    frame=pd.DataFrame(rows);frame.to_csv(H/'comparison.csv',index=False)
    return frame

def report(frame):
    annual=frame[frame.window=='annual'].groupby(['candidate','year'])[['CR','Sharpe','MDD','turnover','fees','exposure']].mean().reset_index()
    annual.to_csv(H/'annual_aggregate.csv',index=False)
    rankrows=[]
    for (year,window),part in frame[frame.window!='annual'].groupby(['year','window']):
        for seed in CFG['seeds']:
            p=part[(part.candidate.isin(['B0','B1','B2','EW_QUARTERLY']))|(part.seed==seed)].copy()
            assert len(p)==7 and p.candidate.nunique()==7,(year,window,seed,p.candidate.tolist())
            for col,asc in [('CR',False),('Sharpe',False),('MDD',True),('turnover',True)]:
                p[col+'_rank']=p[col].rank(method='average',ascending=asc)
            p['mean_rank']=p[[c+'_rank' for c in ['CR','Sharpe','MDD','turnover']]].mean(axis=1)
            p['comparison_seed']=seed;rankrows.append(p)
    ranks=pd.concat(rankrows,ignore_index=True);ranks.to_csv(H/'short_window_ranks.csv',index=False)
    ranks.groupby(['candidate','year']).mean_rank.mean().reset_index().to_csv(H/'short_rank_aggregate.csv',index=False)
    # Sensitivity: fee-free SAME realized target path, only annual model accounts.
    fee0=[]
    for row in frame[(frame.window=='annual') & frame.candidate.str.startswith('ALSTM_')].itertuples():
        folder=Path(row.source_dir);ds=windows_for(row.year)
        path=json.loads((folder/'target_path.json').read_text())
        import engine
        tag=f'{row.candidate}_FEE0_{row.seed}_{row.year}_annual';af=H/'accounts'/tag
        if (af/'sealed.json').exists():s=json.loads((af/'summary.json').read_text())
        else:s=engine.account(tag,ds,weights={d:np.asarray(path[d]) if path[d] is not None else None for d in ds},fee=0.)
        s.update(candidate=row.candidate,seed=row.seed,year=row.year);fee0.append(s)
    pd.DataFrame(fee0).to_csv(H/'fee0_diagnostic.csv',index=False)
    # Does adapting to each quarter add value over the FIRST known allocation?
    static=[]
    for row in frame[(frame.window=='annual') & (frame.candidate=='ALSTM_QUARTERLY')].itertuples():
        ds=windows_for(row.year)
        path=json.loads((Path(row.source_dir)/'target_path.json').read_text())
        initial=np.array(path[ds[0]])
        quarter=lambda d: (d[:4],(int(d[5:7])-1)//3)
        weights={d:initial if i==0 or quarter(d)!=quarter(ds[i-1]) else None for i,d in enumerate(ds)}
        sr=one('ALSTM_STATIC_QUARTERLY',row.seed,str(row.year)+'_annual',ds,weights=weights)
        static.append(sr)
    pd.DataFrame(static).to_csv(H/'static_weight_diagnostic.csv',index=False)
    print('ANNUAL\n'+annual.to_string(index=False),flush=True)

def windows_for(year):
    return json.loads((R/'experiments/diffolio_risk_attribution_v6_20261005/evaluation_windows.json').read_text())[str(year)+'_annual']

def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','train','predict','evaluate','all']);args=parser.parse_args()
    torch.set_num_threads(CFG['torch_threads']);torch.set_num_interop_threads(1)
    reg=read('preregistration.json');assert reg['source_hashes'] and all(sha(H/n)==v for n,v in reg['source_hashes'].items())
    if args.stage in ['prepare','all']:prepare()
    if args.stage in ['train','all']:
        for seed in CFG['seeds']:train(seed)
    if args.stage in ['predict','all']:
        for seed in CFG['seeds']:predict(seed)
    if args.stage in ['evaluate','all']:report(evaluate())

if __name__=='__main__':main()
