from pathlib import Path
import json,numpy as np,pandas as pd
from base_optimizer import SYMBOLS

def build_feature_bars(o,bars,previous_close,previous_volume):
    """Only exact, complete30-minute source windows; never fill missing minutes."""
    deadline=pd.Timestamp(o['decision_cutoff_utc_exclusive']);execution=deadline+pd.Timedelta(minutes=20 if o['round_number']==1 else 5);anchor=execution-pd.Timedelta(minutes=30);asof=pd.Timestamp(o['as_of']);ex=np.zeros((31,6),np.float32);sources=[]
    for i,s in enumerate(SYMBOLS):
        values=bars.get(s,[])
        if not values:return dict(aligned_status='fallback',aligned_reason='missing_raw_source')
        f=pd.DataFrame(values);f['t']=pd.to_datetime(f.bar_start_utc,utc=True);f=f[(f.t+pd.Timedelta(minutes=1)<=anchor)&(f.t+pd.Timedelta(minutes=1)<=asof)].sort_values('t')
        if f.empty:return dict(aligned_status='fallback',aligned_reason='no_bar_before_anchor')
        # Select the most recent scheduled half-hour, never a shifted substitute.
        end=anchor.floor('30min')
        if o['round_number']==1:
            lastday=f.t.iloc[-1].tz_convert('America/New_York').strftime('%Y-%m-%d');end=pd.Timestamp(lastday+' 16:00',tz='America/New_York').tz_convert('UTC')
            expected_previous=o.get('aligned_expected_previous_session',o.get('daily_last_session'))
            if expected_previous and lastday!=expected_previous:return dict(aligned_status='fallback',aligned_reason='stale_previous_session')
        start=end-pd.Timedelta(minutes=30);g=f[(f.t>=start)&(f.t<end)]
        expected=pd.date_range(start,periods=30,freq='min')
        if len(g)!=30 or g.t.duplicated().any() or not np.array_equal(g.t.to_numpy(),expected.to_numpy()):return dict(aligned_status='fallback',aligned_reason='incomplete_exact_source_window')
        if end>=deadline or end>asof:return dict(aligned_status='fallback',aligned_reason='future_source_window')
        values=g[['open','high','low','close','volume']].to_numpy(float)
        if not np.isfinite(values).all() or (values[:,:4]<=0).any() or (values[:,4]<0).any() or (values[:,2]>np.minimum(values[:,0],values[:,3])).any() or (values[:,1]<np.maximum(values[:,0],values[:,3])).any():return dict(aligned_status='fallback',aligned_reason='invalid_source_ohlcv')
        op=float(g.open.iloc[0]);hi=float(g.high.max());lo=float(g.low.min());cl=float(g.close.iloc[-1]);vol=float(g.volume.sum())
        ex[i,:4]=[np.clip(cl/previous_close[i]-1,-.5,.5),np.clip(cl/op-1,-.5,.5),np.clip((hi-lo)/op,0,.5),np.clip(np.log1p(vol)/20,0,2)]
        ex[i,4]=np.clip((deadline-end).total_seconds()/3600/16,0,1);sources.append(end.isoformat())
    ex[30,4]=ex[0,4];ex[:,5]=(o['round_number']-1)/6
    if not np.isfinite(ex).all():return dict(aligned_status='fallback',aligned_reason='invalid_values')
    return dict(aligned_status='ok',aligned_intraday=ex.tolist(),aligned_source_ends_utc=sources,aligned_anchor_contract='execution_minus30minutes',aligned_volume_contract='log1p(complete30min raw share volume)/20',aligned_future_prices_used=False)

def from_runtime_sources(o,source_folder,context_folder):
    folder=Path(source_folder);bars={}
    for symbol in SYMBOLS:
        p=folder/(o["round_id"]+"_"+symbol+".json")
        if not p.exists():return dict(aligned_status="fallback",aligned_reason="missing_raw_source")
        d=json.loads(p.read_text())
        if d.get("symbol")!=symbol:return dict(aligned_status="fallback",aligned_reason="source_symbol_mismatch")
        received=pd.Timestamp(d["received_at_utc"])
        if received>pd.Timestamp(o["as_of"]) or received>=pd.Timestamp(o["decision_cutoff_utc_exclusive"]):return dict(aligned_status="fallback",aligned_reason="late_source_receipt")
        bars[symbol]=d.get("bars",[])
    df=pd.read_csv(Path(context_folder)/"daily_history.csv");past=df[df.session_date<o["session_date"]];last=past[past.session_date==o["daily_last_session"]].set_index("symbol").reindex(SYMBOLS)
    if len(last)!=30 or not np.isfinite(last.close.to_numpy()).all():raise ValueError("Incomplete prior close for aligned feature")
    return build_feature_bars(o,bars,last.close.to_numpy(),np.zeros(30))
