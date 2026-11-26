"""Independent price/volume features: only completed days BEFORE decision day."""
import numpy as np
import pandas as pd

def build(times, quotes):
    dates=np.asarray([str(t)[:10] for t in times]);days=np.unique(dates)
    blocks=[quotes[dates==d] for d in days]
    op=np.array([b[0,:,0] for b in blocks])
    hi=np.array([np.nanmax(b[:,:,1],axis=0) for b in blocks])
    lo=np.array([np.nanmin(b[:,:,2],axis=0) for b in blocks])
    close=np.array([b[-1,:,3] for b in blocks])
    volume=np.array([np.nansum(b[:,:,4],axis=0) for b in blocks])
    index=pd.Index(days);c=pd.DataFrame(close,index=index).ffill(limit=1)
    o=pd.DataFrame(op,index=index);h=pd.DataFrame(hi,index=index);l=pd.DataFrame(lo,index=index);v=pd.DataFrame(volume,index=index)
    ret=np.log(c/c.shift(1));rng=(h-l)/c
    series={}
    series['log_return_1']=ret
    for k in [5,10,20,60]:series[f'momentum_{k}']=np.log(c/c.shift(k))
    for k in [5,20,60]:series[f'volatility_{k}']=ret.rolling(k,min_periods=k).std(ddof=1)
    series['intraday_log_return']=np.log(c/o)
    series['overnight_log_return']=np.log(o/c.shift(1))
    series['range_last']=rng
    for k in [5,20]:series[f'range_mean_{k}']=rng.rolling(k,min_periods=k).mean()
    series['log_volume']=np.log1p(v)
    for k in [5,20,60]:series[f'volume_ratio_{k}']=v/v.rolling(k,min_periods=k).mean().replace(0,np.nan)-1
    for k in [20,60]:
        top=c.rolling(k,min_periods=k).max();bottom=c.rolling(k,min_periods=k).min()
        series[f'drawdown_{k}']=c/top-1
        series[f'range_position_{k}']=(c-bottom)/(top-bottom).replace(0,np.nan)
    series['return_skew_20']=ret.rolling(20,min_periods=20).skew()
    market=ret.mean(axis=1,skipna=False)
    broadcast=lambda x:pd.DataFrame(np.repeat(x.to_numpy()[:,None],30,axis=1),index=index)
    series['market_return_1']=broadcast(market)
    series['market_momentum_20']=broadcast(market.rolling(20,min_periods=20).sum())
    series['market_volatility_20']=broadcast(market.rolling(20,min_periods=20).std(ddof=1))
    series['cross_sectional_dispersion']=broadcast(ret.std(axis=1,ddof=1))
    series['relative_momentum_20']=series['momentum_20'].sub(series['momentum_20'].mean(axis=1),axis=0)
    names=list(series)+['asset_id']
    # The ONLY availability shift: all completed-day values shift by one day.
    x=np.stack([s.shift(1).replace([np.inf,-np.inf],np.nan).to_numpy() for s in series.values()],axis=-1)
    x=np.concatenate([x,np.broadcast_to(np.arange(30)[None,:,None],(len(days),30,1))],axis=2).astype(np.float32)
    valid=np.arange(len(days))>=61
    valid &= np.isfinite(c.shift(1).to_numpy()).all(axis=1)
    ends=np.r_[np.array(['NONE']),days[:-1]]
    return {'days':days,'features':x,'feature_names':names,'valid':valid,'feature_end':ends,'daily_close':close,'daily_open':op}
