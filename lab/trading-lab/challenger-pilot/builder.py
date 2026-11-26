"""Build source-preserving official-archive-only daily proxy features.

No credentials, downloads, source writes, future feature bars, learned scaler,
or interpolated execution prices. Run with the project's existing Python.
"""
from pathlib import Path
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
import hashlib, json, subprocess, sys
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
RAW=Path('/Users/soobeenkim/Projects/ICAIF2026/data/raw/hourly_market_data_2021_2026.parquet')
EXPECTED_RAW_SHA256='d2d60204836769b7d9472965dbcbde5c5d068ddd4a52b2f3111fded8e17b6f2a'
SYMBOLS='AAPL MSFT NVDA INTC CRM JPM BAC GS V PYPL LLY JNJ UNH PFE TMO AMZN TSLA WMT NKE KO CAT GE BA XOM CVX GOOGL META DIS T NEE'.split()
FEATURES=['close_return_1','close_return_5','close_return_20','logreturn_volatility_5','logreturn_volatility_20','previous_session_range','logvolume_zscore_20','previous_session_open_to_last_close','previous_session_overnight_gap','distance_mean_close_5','distance_mean_close_20','market_close_return_1','market_logreturn_volatility_20','sector_close_return_1','sector_close_return_5','relative_market_return_1','relative_market_return_5','relative_sector_return_1']

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def utc(day,clock):
    return datetime.fromisoformat(day+'T'+clock).replace(tzinfo=ZoneInfo('America/New_York')).astimezone(timezone.utc).isoformat()

def main():
    before=digest(RAW);assert before==EXPECTED_RAW_SHA256,'Official raw hash differs from audited manifest';r=pd.read_parquet(RAW)
    assert not r.duplicated(['ticker','timestamp_et']).any()
    assert sorted(r.ticker.unique())==sorted(SYMBOLS)
    r=r.sort_values(['trading_date','timestamp_et','ticker'])
    assert r.timestamp_et.dt.tz is None
    days=pd.DatetimeIndex(sorted(r.trading_date.unique()));daystrings=days.strftime('%Y-%m-%d').to_numpy(dtype=str)
    grouped=r.groupby(['trading_date','ticker']).agg(open=('open','first'),high=('high','max'),low=('low','min'),close=('close','last'),volume=('volume','sum'))
    daily={k:grouped[k].unstack('ticker').reindex(index=days,columns=SYMBOLS).to_numpy(float) for k in ['open','high','low','close','volume']}
    opens=r[r.timestamp_et.dt.strftime('%H:%M')=='09:30'].pivot(index='trading_date',columns='ticker',values='open').reindex(index=days,columns=SYMBOLS).to_numpy(float)
    lasttime=r.groupby('trading_date').timestamp_et.max().reindex(days).dt.strftime('%H:%M:%S').to_numpy(dtype=str)
    asset_sectors=r[['ticker','sector_group']].drop_duplicates().set_index('ticker').loc[SYMBOLS,'sector_group'].tolist()
    assert len(asset_sectors)==30
    unique_sectors=sorted(set(asset_sectors));codes=np.array([unique_sectors.index(s) for s in asset_sectors],dtype=np.int64)
    X=[];targets=[];indices=[];feature_ends=[]
    skipped=[]
    for i in range(21,len(days)-1):
        history=slice(i-21,i)
        if any(not np.isfinite(daily[k][history]).all() for k in daily):
            skipped.append({'date':daystrings[i],'reason':'incomplete_prior_21_native_sessions'});continue
        if (daily['close'][history]<=0).any() or (daily['open'][history]<=0).any() or (daily['volume'][history]<0).any():
            skipped.append({'date':daystrings[i],'reason':'invalid_prior_price_or_volume'});continue
        if not np.isfinite(opens[i:i+2]).all() or (opens[i:i+2]<=0).any():
            skipped.append({'date':daystrings[i],'reason':'missing_current_or_next_exact_native_0930_quote'});continue
        c=daily['close'];ret1=c[i-1]/c[i-2]-1;ret5=c[i-1]/c[i-6]-1;ret20=c[i-1]/c[i-21]-1
        lr=np.diff(np.log(c[history]),axis=0);vol5=lr[-5:].std(axis=0,ddof=1);vol20=lr.std(axis=0,ddof=1)
        ranges=(daily['high'][i-1]-daily['low'][i-1])/daily['open'][i-1]
        lv=np.log1p(daily['volume'][i-20:i]);vz=(lv[-1]-lv.mean(axis=0))/np.maximum(lv.std(axis=0,ddof=1),1e-8)
        body=c[i-1]/daily['open'][i-1]-1;gap=daily['open'][i-1]/c[i-2]-1
        ma5=c[i-1]/c[i-5:i].mean(axis=0)-1;ma20=c[i-1]/c[i-20:i].mean(axis=0)-1
        mr1=np.full(30,ret1.mean());mr5=np.full(30,ret5.mean());mv20=np.full(30,lr.mean(axis=1).std(ddof=1))
        sr1=np.array([ret1[codes==k].mean() for k in codes]);sr5=np.array([ret5[codes==k].mean() for k in codes])
        features=np.stack([ret1,ret5,ret20,vol5,vol20,ranges,vz,body,gap,ma5,ma20,mr1,mv20,sr1,sr5,ret1-mr1,ret5-mr5,ret1-sr1],axis=1)
        assert features.shape==(30,18) and np.isfinite(features).all()
        X.append(features);targets.append(opens[i+1]/opens[i]-1);indices.append(i);feature_ends.append(daystrings[i-1])
    idx=np.array(indices,dtype=np.int64);dates=daystrings[idx];ends=daystrings[idx+1]
    train=(dates<'2024-01-01')&(ends<'2024-01-01')
    valid=(dates>='2024-01-01')&(dates<'2025-01-01')&(ends<'2025-01-01')
    test=(dates>='2025-01-01')&(ends<'2026-01-01')
    decision=np.array([utc(d,'09:10:00') for d in dates]);execution=np.array([utc(d,'09:30:00') for d in dates]);target_end=np.array([utc(d,'09:30:00') for d in ends])
    close_time=np.array([utc(d,t) for d,t in zip(daystrings,lasttime)])
    source_end=close_time[idx-1]
    assert all(datetime.fromisoformat(a)<datetime.fromisoformat(b) for a,b in zip(source_end,decision))
    sequence_start=np.r_[True,idx[1:]!=idx[:-1]+1]
    np.savez_compressed(OUT/'data.npz',X=np.array(X,dtype=np.float32),returns=np.array(targets,dtype=np.float64),decision_time=decision,execution_time=execution,target_end=target_end,source_end=source_end,dates=dates,target_dates=ends,feature_last_session=np.array(feature_ends),tradable=np.ones((len(idx),30),bool),train=train,valid=valid,test=test,current_open=opens[idx],next_open=opens[idx+1],current_open_prices=opens[idx],next_open_prices=opens[idx+1],calendar_index=idx,sequence_start=sequence_start,calendar_dates=daystrings,calendar_open=opens,calendar_last_close=daily['close'],calendar_last_close_time=close_time,symbols=np.array(SYMBOLS),sector_codes=codes,feature_names=np.array(FEATURES))
    assert before==digest(RAW)
    for mask,cutoff in [(train,'2024-01-01'),(valid,'2025-01-01'),(test,'2026-01-01')]:assert (ends[mask]<cutoff).all()
    assert all(a<b for a,b in zip(feature_ends,dates))
    contract={'status':'BUILT_RAW_OFFICIAL_ARCHIVE_ONLY','created_at':datetime.now(timezone.utc).isoformat(),'source':str(RAW),'raw_sha256':before,'source_preserved':True,'source_url':'https://hackathon2.deepintomlf.ai/datasets/1833/','source_metadata_license':'MIT','source_metadata_version':1.0,'source_publication':'2026-09-24T04:11:44.901670Z','source_evidence':str(OUT.parent/'data-public-source-evidence.json'),'classification':'Chronological historical OOS diagnostic; 2025 already examined; not new unseen test or official competition replay','arrays':{'X':[len(idx),30,18],'returns':[len(idx),30],'tradable':[len(idx),30]},'feature_names':FEATURES,'splits':{name:{'samples':int(mask.sum()),'first_origin':min(dates[mask]),'last_origin':max(dates[mask]),'last_target':max(ends[mask])} for name,mask in [('train',train),('valid',valid),('test',test)]},'native_sessions':len(days),'native_missing_execution_quote_days':daystrings[~np.isfinite(opens).all(axis=1)].tolist(),'skipped_origins':skipped,'split_boundary_purged_origins':dates[~(train|valid|test)].tolist(),'time_contract':{'decision':'09:10 America/New_York assumed; features only prior native-session bars','execution':'Current native-session exact timestamp_et09:30 open; next-open target uses next ORIGINAL native session, never next retained sample','target':'next_native_0930_open/current_native_0930_open-1','target_end':'next native session09:30; strict endpoint split mask','bar_label_semantics':'Unknown start/end convention and naive timezone; native calendar ET conversion is an explicit diagnostic assumption','last_close_marks':'Last observed native hourly bar close with its raw label timestamp; not certified official daily/auction close'},'missing_contract':{'fit_origins':'Drop all assets jointly if prior21native-session inputs/current or next0930 quote incomplete; no price forward fill','label_population':'Known-label completeness filter is retrospective; not live knowledge.2024/2025 have no missing0930quotes.','calendar_replay':'Native missing-currentquote globally cancels orders; no replacement execution price. Missing NAV mark uses last observed valuation with explicit stale flag only; disconnected retained origins retain holdings and calendar HOLDs.'},'transforms':'Builder performs no fitted scaler/winsor/calibration; runner must fit only train features. Rolling20sessionvolume and cross-asset/sector means use only prior history.','replay_contract':{'module':'common_daily_replay.py','api':'replay(weights[T,30], data_dict_or_npz, mask[T], cost=.001) -> dict metrics/ledger/trace/periods/valuation_points','initial_nav':1000000,'stock_cap':.3,'long_only':True,'cash':'1 - sum(stock_weights)','fee':'cost times buys+sales, post-fee NAV solved; objective surrogate differs from exact validation accounting','sharpe':'daily sqrt252 with sample standard deviation, not official sqrt1764','gaps':'Hold through native calendar; evaluate exact available marks; annotate stale valuations.','no_direct_comparison':'Do not compare dailyproxy scores directly with current selected6.020% seven-round result.'},'limits':['Source archive metadata does not prove2021–25point-in-time publication/revision versions','Corporate action/raw versus adjusted conventions unresolved; close==adjclose does not certify basis','Daily close proxy/bar labels differ from actual organizer minute-open/auction feed','Retrospective incomplete-label population and already examined2025limit claims'],'command':f"{sys.executable} '{Path(__file__).resolve()}'",'builder_sha256':digest(Path(__file__)),'dataset_sha256':digest(OUT/'data.npz')}
    (OUT/'contract.json').write_text(json.dumps(contract,ensure_ascii=False,indent=2)+'\n')
    manifest=dict(contract,official_raw_only=True,raw_path=str(RAW),expected_raw_sha256=EXPECTED_RAW_SHA256,source_end_definition='Prior native session last observed raw close label converted to UTC under explicit naive-ET assumption; not certified bar completion/publication available_at',common_replay_sha256=digest(OUT/'common_daily_replay.py'))
    (OUT/'data-manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    subprocess.run([sys.executable,str(OUT.parent/'record_event.py')],input=json.dumps({'from':'validation_reviewer','type':'dataset_built','text':'공식 MIT raw archive만으로 prior-session18피처·nextnativeopen target·stricttarget-end split을 구축했습니다. 외부cache/price보간/같은날features는 없습니다.2025는chronological diagnostic이며공식7round와직접비교하지않습니다.','artifact':str(OUT/'contract.json'),'samples':len(idx)},ensure_ascii=False),text=True,check=True)
    print(json.dumps({'samples':len(idx),'splits':contract['splits'],'native_missing_execution_quote_days':contract['native_missing_execution_quote_days'],'sha256':contract['dataset_sha256'],'artifact':str(OUT/'contract.json')},ensure_ascii=False))

if __name__=='__main__':main()
