"""Build frozen-model inputs from separate 2026 public snapshots.

All inputs stop strictly before the decision session. Historical macro vintages
are NOT certified: the inherited monthend+45 assumption is explicitly recorded.
"""
import datetime as dt
import argparse
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import zipfile
import numpy as np
import pandas as pd

ROOT=Path('/Users/soobeenkim/Documents/Codex/2026-10-08/https-app-notion-com-p-2026/work/twelve_mock')
P=Path('/Users/soobeenkim/Projects/ICAIF2026')
H=ROOT/'work/icaif2026_latest_comparison_20261007'
RAW=ROOT/'work/icaif2026_validation_raw_20261007_replay'
PUBLIC=Path('/Users/soobeenkim/Documents/Codex/2026-10-02/codex-thread-01a0f7fc-406d-7d13-9040/work/icaif2026_public_factors_20261007')

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
def dump(name,value):
    p=H/name;p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')

def main():
    global H,RAW
    parser=argparse.ArgumentParser();parser.add_argument('--daily-only',action='store_true')
    parser.add_argument('--asof-day',default='2026-10-06');parser.add_argument('--decision-day',default='2026-10-07')
    parser.add_argument('--run-id',default='20261007_replay');parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--latest-only',action='store_true');args=parser.parse_args()
    cutoff=pd.Timestamp(args.asof_day);futureday=pd.Timestamp(args.decision_day)
    assert futureday>cutoff
    RAW=Path('/Users/soobeenkim/Documents/Codex/2026-10-08/https-app-notion-com-p-2026/work/twelve_mock/icaif2026_validation_raw_twelve')
    if args.output_dir is not None:
        H=args.output_dir.resolve();assert H.is_relative_to(ROOT)
    if args.latest_only:assert args.daily_only and args.output_dir is not None,'Latest-only preparation requires a separate output directory'
    H.mkdir(parents=True,exist_ok=True)
    if args.daily_only and (H/'prepared_neural.json').exists():
        a=json.loads((H/'prepared_neural.json').read_text());assert sha(H/'neural_inputs.npz')==a['input_sha256']
        print('Existing neural input preparation retained');return
    if (H/'prepared.json').exists():
        a=json.loads((H/'prepared.json').read_text());assert sha(H/'inputs.npz')==a['input_sha256']
        print('Existing preparation retained');return
    symbols=json.loads((P/'vendor/starter-kit/schedule.json').read_text())['symbols']
    frames=[];hours=[];snapshots={};quote_exceptions=[]
    for s in symbols:
        a=RAW/(s+'_1day_eligible.csv');b=RAW/(s+'_1h_eligible.csv')
        raw_hour=RAW/(s+'_1h.json')
        assert a.exists() and (args.daily_only or b.exists() or raw_hour.exists()),('Pending data',s)
        frames.append(pd.read_csv(a,parse_dates=['datetime']).set_index('datetime'))
        if not args.daily_only:
            if b.exists():
                hours.append(pd.read_csv(b,parse_dates=['datetime']).set_index('datetime'))
                snapshots[str(b)]=sha(b)
            else:
                # A known raw UNH bar has close 0.005 USD above high. Keep the
                # source unchanged. Its high/low/close are not used at this
                # intermediate hour: replay uses only its valid opening price.
                # This narrowly scoped exception is NOT an OHLC quality pass.
                envelope=json.loads(raw_hour.read_text());payload=envelope['response'];meta=payload['meta']
                assert s=='UNH' and payload['status']=='ok'
                assert meta['symbol']==s and meta['currency']=='USD' and meta['exchange_timezone']=='America/New_York'
                f=pd.DataFrame(payload['values']);f['datetime']=pd.to_datetime(f['datetime']);f=f.set_index('datetime')
                assert f.index.is_unique and f.index.is_monotonic_increasing
                f=f[['open','high','low','close','volume']].astype(float)
                assert np.isfinite(f.to_numpy()).all() and (f.iloc[:,:4]>0).all().all() and (f.volume>=0).all()
                tolerance=f.iloc[:,:4].max(axis=1)*1e-8
                bad=(f.low>f[['open','close']].min(axis=1)+tolerance)|(f.high+tolerance<f[['open','close']].max(axis=1))|(f.low>f.high)
                assert f.index[bad].tolist()==[pd.Timestamp('2026-07-01 11:30:00')]
                r=f.loc['2026-07-01 11:30:00'];assert 0<float(r['close']-r['high'])<.01
                assert r['low']<=r['open']<=r['high']
                hours.append(f);snapshots[str(raw_hour)]=sha(raw_hour)
                quote_exceptions.append({'symbol':s,'time':'2026-07-01 11:30:00','close_minus_high_usd':float(r['close']-r['high']),
                                         'treatment':'Unmodified opening price used; inconsistent high/close never used by this hourly replay',
                                         'strict_ohlc_validation_passed':False})
        snapshots[str(a)]=sha(a)
    index=frames[0].index
    times=hours[0].index if hours else pd.DatetimeIndex([])
    for f in frames[1:]:index=index.intersection(f.index)
    for f in hours[1:]:times=times.intersection(f.index)
    index=index.sort_values();times=times.sort_values()
    assert index[-1]==cutoff,('Unexpected last completed session',str(index[-1]),str(cutoff))
    assert len(index)>=1100,'Full-year inputs need additional historic warmup'
    cols=['open','high','low','close','volume']
    daily=np.stack([f.reindex(index)[cols].to_numpy() for f in frames],axis=1)
    quote=np.stack([f.reindex(times)[cols].to_numpy() for f in hours],axis=1) if hours else np.empty((0,30,5))
    assert np.isfinite(daily).all() and np.isfinite(quote).all()
    close=pd.DataFrame(daily[:,:,3],index=index,columns=symbols)
    opening=pd.DataFrame(daily[:,:,0],index=index,columns=symbols)
    # Latest input for the not-yet-traded Oct7 R1 is prepared separately; it has
    # no realized performance until the market actually trades.
    evaldays=index[(index>='2026-01-01') & (index<=cutoff)]
    origins=pd.DatetimeIndex([futureday]) if args.latest_only else evaldays.append(pd.DatetimeIndex([futureday]))
    assert len(evaldays)>=180
    feature_module=load_module('frozen_attention_feature_functions',P/'experiments/attention_lstm_learning_v4_20261006/causal_features.py')
    raw_features=feature_module.features(daily,np.ones((len(index),30),bool))
    with np.load(P/'experiments/attention_lstm_learning_v4_20261006/data.npz') as z:
        median,scale=z['median'].copy(),z['scale'].copy()
    scaled=(np.where(np.isfinite(raw_features),raw_features,median)-median)/scale
    attention=[]
    positions=[]
    for d in origins:
        t=len(index) if d==futureday else index.get_loc(d)
        positions.append(t);attention.append(scaled[t-180:t].astype(np.float32))
    attention=np.stack(attention)
    assert attention.shape==(len(origins),180,181) and np.isfinite(attention).all()
    price_features=np.empty((len(index),30,7))
    ret=close.pct_change(fill_method=None)
    for a,k in enumerate([21,126,252,756]):price_features[:,:,a]=(close/close.shift(k)-1).to_numpy()
    price_features[:,:,4]=price_features[:,:,1]-pd.DataFrame(price_features[:,:,1],index=index).shift(126).to_numpy()
    price_features[:,:,5]=ret.rolling(21,min_periods=21).std().to_numpy()
    price_features[:,:,6]=ret.rolling(21,min_periods=21).max().to_numpy()
    with zipfile.ZipFile(PUBLIC/'ff3_daily.zip') as archive:
        text=archive.read(archive.namelist()[0]).decode()
    lines=[line for line in text.splitlines() if line.split(',')[0].strip().isdigit() and len(line.split(',')[0].strip())==8]
    ff=pd.read_csv(io.StringIO('\n'.join(lines)),header=None,names=['date','Mkt','SMB','HML','RF'])
    ff.index=pd.to_datetime(ff.pop('date').astype(str),format='%Y%m%d');ff/=100
    factor_last=ff.index.max();ff=ff.reindex(index)
    excess=ret.sub(ff.RF,axis=0)
    factor_features=np.full((len(index),30,3),np.nan)
    for t in range(252,len(index)):
        f=ff[['Mkt','SMB','HML']].iloc[t-251:t+1].to_numpy()
        y=excess.iloc[t-251:t+1].to_numpy()
        if not np.isfinite(f).all() or not np.isfinite(y).all():continue
        A=np.column_stack([np.ones(252),f])
        b=np.linalg.lstsq(A,y,rcond=None)[0]
        b1=np.linalg.lstsq(A[:,:2],y,rcond=None)[0][1]
        factor_features[t,:,0]=b1;factor_features[t,:,1]=b1**2
        factor_features[t,:,2]=(y-A@b).std(axis=0,ddof=1)
    availability=(index+pd.offsets.MonthEnd(0)+pd.Timedelta(days=45)).to_numpy(dtype='datetime64[ns]')
    # Only vectors with a known source row and the inherited delay are eligible.
    validfactor=np.isfinite(factor_features).all(axis=(1,2))
    factor_idx=np.flatnonzero(validfactor)
    assert len(factor_idx)>0
    factor_available=availability[factor_idx]
    # A publisher's monthly workbook is the existing model's macro dependency.
    # It currently ends in 2025; no fabricated 2026 macro rows are inserted.
    sys.path.insert(0,str(P/'experiments/research_diffolio_stable_v1_20261005/deps'))
    g=pd.read_excel(PUBLIC/'goyal.xlsx',sheet_name='Monthly')
    g=g[g.yyyymm>=201601].copy();g['d/p']=np.log(g.D12/g.Index);g['e/p']=np.log(g.E12/g.Index)
    g['tms']=g.lty-g.tbl;g['dfy']=g.BAA-g.AAA
    g['available_at']=pd.to_datetime(g.yyyymm.astype(str),format='%Y%m')+pd.offsets.MonthEnd(0)+pd.Timedelta(days=45)
    names=['tbl','d/p','e/p','b/m','tms','dfy','ntis','svar']
    macro=pd.merge_asof(pd.DataFrame({'date':index}),g[['available_at','yyyymm']+names].sort_values('available_at'),
                        left_on='date',right_on='available_at',direction='backward')
    m=macro[names].to_numpy(float);r1=opening.pct_change(fill_method=None).to_numpy()
    assets=[];markets=[];causal_records=[]
    for d,t in zip(origins,positions):
        ctx=np.arange(t-63,t)
        select=np.searchsorted(factor_available,index[ctx].to_numpy(dtype='datetime64[ns]'),side='right')-1
        assert (select>=0).all()
        selected=factor_idx[select]
        assert (index[selected]<index[ctx]).all() and (availability[selected]<=index[ctx].to_numpy()).all()
        a=np.concatenate([r1[ctx,:,None],price_features[ctx],factor_features[selected]],axis=-1)
        assert a.shape==(63,30,11) and np.isfinite(a).all() and np.isfinite(m[ctx]).all()
        assets.append(a.astype(np.float32));markets.append(m[ctx].astype(np.float32))
        causal_records.append({'decision_day':str(d.date()),'last_price_input':str(index[t-1].date()),
                               'last_factor_economic_date':str(index[selected[-1]].date()),
                               'factor_assumed_available_at':str(pd.Timestamp(availability[selected[-1]]).date()),
                               'last_macro_economic_month':int(macro.yyyymm.iloc[t-1]),
                               'macro_assumed_available_at':str(macro.available_at.iloc[t-1].date())})
    signals_module=load_module('frozen_risk_signal_functions',P/'experiments/attention_lstm_learning_v4_20261006/signals.py')
    sigdays=index.append(pd.DatetimeIndex([futureday])).strftime('%Y-%m-%d').to_numpy(dtype=str)
    signal_closes=np.concatenate([close.to_numpy(),np.full((1,30),np.nan)])
    allsignals=signals_module.compute(sigdays,signal_closes)
    signals={str(d.date()):allsignals[str(d.date())] for d in origins}
    assert all(v['valid'] for v in signals.values())
    prior_closes=np.stack([close.iloc[t-1].to_numpy() for t in positions])
    neural={'origins':origins.strftime('%Y-%m-%d').to_numpy(dtype=str),'symbols':np.asarray(symbols),
            'attention':attention,'asset':np.stack(assets),'market':np.stack(markets),'lastclose':prior_closes}
    if not (H/'neural_inputs.npz').exists():np.savez_compressed(H/'neural_inputs.npz',**neural)
    else:
        with np.load(H/'neural_inputs.npz') as previous:
            assert all(np.array_equal(previous[k],v) for k,v in neural.items()),'Prepared input changed'
    windows={'2026_ytd':evaldays.strftime('%Y-%m-%d').tolist(),'recent60':evaldays[-60:].strftime('%Y-%m-%d').tolist()}
    last60=evaldays[-60:]
    for i in range(4):windows[f'recent15_{i+1}']=last60[i*15:(i+1)*15].strftime('%Y-%m-%d').tolist()
    dump('windows.json',windows);dump('signals.json',signals);dump('causality.json',causal_records)
    dump('prepared_neural.json',{'input_sha256':sha(H/'neural_inputs.npz'),'eval_sessions':len(evaldays),
                                 'origins':len(origins),'snapshot_hashes':snapshots,'neural_input_shapes':
                                 {'attention':list(attention.shape),'asset':list(neural['asset'].shape),'market':list(neural['market'].shape)},
                                 'source_historical_vintages_certified':False,'macro_last_month':int(g.yyyymm.max()),
                                 'asof_day':args.asof_day,'decision_day':args.decision_day,'latest_only':args.latest_only})
    if args.daily_only:
        print('NEURAL_INPUTS_READY',len(origins),flush=True);return
    # Audit supplied hourly open/close proxy versus the vendor's daily series.
    alignment=[];keep=[]
    for d in evaldays:
        ids=np.flatnonzero(times.normalize()==d)
        labels=[times[i].strftime('%H:%M') for i in ids]
        assert labels in [['09:30','10:30','11:30','12:30','13:30','14:30','15:30'],
                          ['09:30','10:30','11:30','12:30']],('Missing intraday clock',str(d),labels)
        t=index.get_loc(d)
        open_error=np.abs(quote[ids[0],:,0]/daily[t,:,0]-1)
        close_error=np.abs(quote[ids[-1],:,3]/daily[t,:,3]-1)
        alignment.append({'date':str(d.date()),'max_open_difference_pct':float(open_error.max()*100),
                          'max_close_difference_pct':float(close_error.max()*100)})
        # A large unit discrepancy could be a corporate action. Do not repair
        # it using future close prices or pretend it is a profitable forecast.
        assert max(open_error.max(),close_error.max())<.02,('Price units need review',str(d))
        keep.extend(ids.tolist())
    selectedtimes=times[keep]
    quote=quote[keep]
    np.savez_compressed(H/'inputs.npz',**neural,times=selectedtimes.astype(str).to_numpy(dtype=str),quotes=quote)
    dump('windows.json',windows);dump('signals.json',signals);dump('causality.json',causal_records);dump('hourly_daily_alignment.json',alignment)
    dump('quote_source_exceptions.json',quote_exceptions)
    dump('prepared.json',{'status':'RESEARCH_INPUTS_PREPARED','input_sha256':sha(H/'inputs.npz'),
                           'snapshot_hashes':snapshots,'eval_start':str(evaldays[0].date()),'eval_end':str(evaldays[-1].date()),
                           'eval_sessions':len(evaldays),'future_origin':str(futureday.date()),
                           'hourly_proxy_rounds':len(selectedtimes),'factor_source_last_economic_date':str(factor_last.date()),
                           'quote_source_exceptions':quote_exceptions,
                           'macro_source_last_month':int(g.yyyymm.max()),'macro_2026_rows_available':bool((g.yyyymm>=202601).any()),
                           'historical_macro_vintages_certified':False,'source_release_assumption':'monthend+45days, retained unchanged',
                           'data_only_decisions_use_strictly_prior_price_rows':True,
                           'daily_and_hourly_adjustment_caveat':'Daily splits adjustment versus unadjusted hourly; unit mismatch is checked, not silently fixed',
                           'macro_caveat':'Annual academic workbook is not a current 2026 macro feed; last observed values are carried forward, with unknown historical publication vintages',
                           'new_fits':0,'new_accounts':0})
    print(json.dumps(json.loads((H/'prepared.json').read_text())|{'snapshot_hashes':'recorded'},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
