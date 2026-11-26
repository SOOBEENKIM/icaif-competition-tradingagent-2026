"""Fresh price-only channels; historical factor/macro channels remain unchanged."""
import json,time
import numpy as np
import pandas as pd
from common import H,R,OLD,BASELINES,write,sha

def price_features(close):
    ret=close.pct_change(fill_method=None)
    out=np.full((len(close),30,7),np.nan)
    for a,k in enumerate([21,126,252,756]): out[:,:,a]=(close/close.shift(k)-1).to_numpy()
    out[:,:,4]=out[:,:,1]-pd.DataFrame(out[:,:,1],index=close.index).shift(126).to_numpy()
    out[:,:,5]=ret.rolling(21,min_periods=21).std().to_numpy()
    out[:,:,6]=ret.rolling(21,min_periods=21).max().to_numpy()
    return out

def main():
    if (H/'input_audit.json').exists():
        a=json.loads((H/'input_audit.json').read_text());assert sha(H/'features_factor_asof.npz')==a['output_sha256'];return
    start=time.monotonic(); z=np.load(OLD/'features_factor_asof.npz'); payload={k:z[k].copy() for k in z.files};z.close()
    q=np.load(OLD/'quotes.npz');allowed=pd.DatetimeIndex(q['times']);q.close()
    raw=pd.read_parquet(R/'data/raw/hourly_market_data_2021_2026.parquet')
    raw=raw.sort_values('timestamp_et');reg=raw[raw.timestamp_et.isin(allowed)]
    days=pd.DatetimeIndex(payload['days']);symbols=payload['symbols'].tolist()
    closing=reg.groupby(['trading_date','ticker']).tail(1).pivot(index='trading_date',columns='ticker',values='close').reindex(index=days,columns=symbols)
    prior={}
    for s in symbols:
        x=json.loads((BASELINES/'history'/f'{s}.json').read_text())['chart']['result'][0]
        ix=pd.to_datetime(x['timestamp'],unit='s',utc=True).tz_convert('America/New_York').normalize().tz_localize(None)
        prior[s]=pd.Series(x['indicators']['quote'][0]['close'],index=ix,dtype=float)
    prior=pd.DataFrame(prior)
    anchors=json.loads((BASELINES/'data_contract.json').read_text())['history_unit_anchors']
    for s,value in anchors.items():prior[s]*=value
    close=pd.concat([prior,closing]);close=close[~close.index.duplicated(keep='last')].sort_index().ffill(limit=1)
    feature=price_features(close)
    for j,d in enumerate(days):
        t=close.index.get_loc(d);ix=np.arange(t-63,t)
        assert close.index[ix[-1]]<d
        payload['asset'][j,:,:,1:8]=feature[ix].astype(np.float32)
    orig=np.load(OLD/'features_factor_asof.npz')
    preserved={k:bool(np.array_equal(payload[k],orig[k],equal_nan=payload[k].dtype.kind in 'fc')) for k in payload if k not in ['asset','valid']}
    assert all(preserved.values())
    assert np.array_equal(payload['asset'][...,0],orig['asset'][...,0],equal_nan=True)
    assert np.array_equal(payload['asset'][...,8:],orig['asset'][...,8:],equal_nan=True)
    payload['valid']=orig['valid']&np.isfinite(payload['asset']).all(axis=(1,2,3))
    # Perturb future prices and independently recompute rolling indicators.
    modified=close.copy();modified.loc[modified.index>='2024-01-01']*=1.123
    alt=price_features(modified);past=close.index<'2024-01-01'
    assert np.array_equal(feature[past],alt[past],equal_nan=True)
    np.savez_compressed(H/'features_factor_asof.npz',**payload)
    first=int(np.flatnonzero(payload['days']=='2025-01-02')[0]);t=close.index.get_loc(pd.Timestamp('2025-01-02'))
    recent_change=np.abs(payload['asset'][...,1:8]-orig['asset'][...,1:8]);orig.close()
    write('input_audit.json',{'passed':True,'output_sha256':sha(H/'features_factor_asof.npz'),'source_raw_sha256':sha(R/'data/raw/hourly_market_data_2021_2026.parquet'),'past_perturbation_invariance':True,'factor_channels_unchanged':True,'macro_and_other_arrays_unchanged':preserved,'first2025_context':[str(close.index[t-63].date()),str(close.index[t-1].date())],'first2025_AAPL_channels':payload['asset'][first,-1,0].astype(float).tolist(),'median_abs_price_feature_change':float(np.nanmedian(recent_change)),'valid_by_year':{str(y):int(payload['valid'][np.char.startswith(payload['days'],str(y))].sum()) for y in range(2021,2026)},'definition_change':'Seven total-price-return characteristics replace RF-excess characteristics AND their blanket45-day/monthend delay; effect is the input-block correction, not latency alone. Factor3 and macro8 unchanged.','time_policy':'Only historical closes strictly before decision day. Hourly bar completion and prices remain research assumptions.','PIT_caveat':'Remaining factor/macro series are revised cached sources, not vintage-certified','new_downloads':0,'seconds':time.monotonic()-start})
    print('INPUT_AUDIT_PASS',flush=True)
if __name__=='__main__':main()
