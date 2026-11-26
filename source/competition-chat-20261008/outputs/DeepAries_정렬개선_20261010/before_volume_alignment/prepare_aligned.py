"""Build causal forecasts on observed :30 opens with prior completed candles."""
from pathlib import Path
import json,hashlib
import numpy as np,pandas as pd
import exchange_calendars as xc
ROOT=Path(__file__).resolve().parent;WS=ROOT.parents[1];SYMBOLS='AAPL MSFT NVDA INTC CRM JPM BAC GS V PYPL LLY JNJ UNH PFE TMO AMZN TSLA WMT NKE KO CAT GE BA XOM CVX GOOGL META DIS T NEE'.split()

def main():
    raw=ROOT/'private/aligned_history';paths=[raw/f'{s}_{year}.json' for year in range(2021,2026) for s in SYMBOLS]
    if not all(p.exists() for p in paths):raise ValueError('Full raw coverage not yet collected')
    historic=np.load(WS/'work/deeparies_joint_v2/data.npz');days=historic['days'].tolist();daymap={d:i for i,d in enumerate(days)};first=np.searchsorted(historic['day_index'],np.arange(len(days)));refopen=historic['opening'][first];frames=[]
    for p in paths:
        d=json.loads(p.read_text());s=d['meta']['symbol'];f=pd.DataFrame(d['values']);f['symbol']=s;f['time']=pd.to_datetime(f['datetime']).dt.tz_localize('America/New_York');f['day']=f.time.dt.strftime('%Y-%m-%d')
        for k in ['open','high','low','close','volume']:f[k]=f[k].astype(float)
        good=np.isfinite(f[['open','high','low','close','volume']]).all(axis=1)&(f[['open','high','low','close']]>0).all(axis=1)&(f.volume>=0)&(f.low<=f[['open','close']].min(axis=1))&(f.high>=f[['open','close']].max(axis=1))
        f=f[good]
        frames.append(f[['symbol','time','day','open','high','low','close','volume']])
    frame=pd.concat(frames,ignore_index=True).sort_values(['time','symbol']);cal=xc.get_calendar('XNYS',start='2021-01-01',end='2026-01-01');opens={v:cal.session_open(v) for v in days};closes={v:cal.session_close(v) for v in days};frame=frame[(frame.time>=frame.day.map(opens))&(frame.time+pd.Timedelta(minutes=30)<=frame.day.map(closes))];grid=pd.DatetimeIndex(sorted(frame.time.unique()));ends=grid+pd.Timedelta(minutes=30);rawpanels={k:frame.pivot(index='time',columns='symbol',values=k).reindex(index=grid,columns=SYMBOLS).to_numpy() for k in ['open','high','low','close','volume']}
    di=np.array([daymap.get(v.strftime('%Y-%m-%d'),-1) for v in grid]);valid=di>=0
    factor=np.full((len(days),30),np.nan)
    for i,t in enumerate(grid):
        if t.hour==9 and t.minute==30 and di[i]>=0:factor[di[i]]=refopen[di[i]]/rawpanels['open'][i]
    panels={k:rawpanels[k]*factor[np.maximum(di,0)] if k!='volume' else rawpanels[k] for k in rawpanels}
    # Scale conversion uses same-day opening only after it has been observed.
    # At R1 all feature-source bars belong to previous completed sessions.
    origins=np.flatnonzero(valid & (grid.minute==30)&(grid.hour>=9)&(grid.hour<=15)&(di>=147))
    origin_times=grid[origins];cutoff=origin_times-pd.to_timedelta(np.where(origin_times.hour==9,20,5),unit='m');anchors=origin_times-pd.Timedelta(minutes=30);known=np.searchsorted(ends.asi8,anchors.asi8,side='right')-1
    ex=np.zeros((len(origins),31,6),np.float32);quality=np.zeros((len(origins),30),bool)
    previous=historic['close'][di[origins]-1];previous_volume=np.zeros_like(previous)
    # The original daily volume is encoded in X, so use observed previous
    # session total raw volume for a directly reproducible volume ratio.
    totals=frame.groupby(['day','symbol']).volume.sum().unstack('symbol').reindex(index=days,columns=SYMBOLS).to_numpy(copy=True)
    counts=frame.groupby(['day','symbol']).size().unstack('symbol').reindex(index=days,columns=SYMBOLS).to_numpy();expected=np.array([(closes[v]-opens[v]).total_seconds()/1800 for v in days]);totals[counts!=expected[:,None]]=np.nan
    previous_volume=totals[di[origins]-1]
    for j,k in enumerate(known):
        if k<0:continue
        op,hi,lo,cl,vol=[panels[v][k] for v in ['open','high','low','close','volume']]
        good=np.isfinite(np.stack([op,hi,lo,cl,vol,previous[j],previous_volume[j]])).all(0)&(op>0)&(previous[j]>0)&(previous_volume[j]>0)
        if origin_times[j].hour>9 and ends[k]!=anchors[j]:good[:]=False
        if origin_times[j].hour==9 and ends[k]!=closes[days[di[origins[j]]-1]]:good[:]=False
        quality[j]=good
        ex[j,:30,0]=np.clip(cl/previous[j]-1,-.5,.5)
        ex[j,:30,1]=np.clip(cl/op-1,-.5,.5);ex[j,:30,2]=np.clip((hi-lo)/op,0,.5)
        ex[j,:30,3]=np.clip((np.log1p(vol)-np.log1p(previous_volume[j]/13))/5,-2,2)
        ex[j,:,4]=np.clip((cutoff[j]-ends[k]).total_seconds()/3600/16,0,1);ex[j,:,5]=(origin_times[j].hour-9)/6
        if origin_times[j].hour==9 and ends[k].strftime('%Y-%m-%d')>=origin_times[j].strftime('%Y-%m-%d'):raise ValueError('First round sees same-day source')
        if not ends[k]<=anchors[j] or not ends[k]<cutoff[j]:raise ValueError('Future feature bar')
    execution=panels['open'][origins];exec_valid=np.isfinite(execution).all(axis=1)&np.isfinite(ex).all((1,2))&quality.all(axis=1)
    output=ROOT/'aligned_data.npz';np.savez_compressed(output,ex=ex,meta=historic['meta'][di[origins]],X=historic['X'][di[origins]],times=origin_times.strftime('%Y-%m-%d %H:%M').to_numpy(dtype=str),source_ends=ends[np.maximum(known,0)].strftime('%Y-%m-%d %H:%M').to_numpy(dtype=str),days=np.array([t.strftime('%Y-%m-%d') for t in origin_times]),execution=execution,valid=exec_valid)
    report=dict(observed_execution_grid='09:30 through15:30 New York hourly',raw_interval='30min',source_adjust_requested='none',exact_organizer_feed_verified=False,source_minute_equality_checked='AAPL2024-10-01 only',daily_scale_normalization='Provided historical daily opening / observed same-day09:30 source opening; source-bar factors only use openings already observed before feature cutoff; targets may use future opening factors',same_day_close_used_in_features=False,prior_completed_daily_inputs=True,feature_anchor='Latest completed30-minute bar ending no later than execution minus30minutes',volume_reference='Prior completed source session volume /13, explicit constant reference even half-days',events=len(origins),valid_origins=int(exec_valid.sum()),invalid_origins=int((~exec_valid).sum()),training_execution_returns_adjusted_to_provided_daily_basis=True,normalization_is_not_raw_execution_backtest=True,raw_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},dataset_sha256=hashlib.sha256(output.read_bytes()).hexdigest())
    (ROOT/'aligned_data_contract.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='raw_sha256'}),flush=True)

if __name__=='__main__':main()
