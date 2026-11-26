from pathlib import Path
import json,numpy as np,pandas as pd,exchange_calendars as xc
R=Path.cwd();H=R/'work/deeparies_joint_v2';S='AAPL MSFT NVDA INTC CRM JPM BAC GS V PYPL LLY JNJ UNH PFE TMO AMZN TSLA WMT NKE KO CAT GE BA XOM CVX GOOGL META DIS T NEE'.split()
p=Path('/Users/soobeenkim/Projects/ICAIF2026/data/raw/hourly_market_data_2021_2026.parquet');raw=pd.read_parquet(p).sort_values(['timestamp_et','ticker']);raw['timestamp_et']=pd.to_datetime(raw.timestamp_et);raw['trading_date']=pd.to_datetime(raw.trading_date)
cal=xc.get_calendar('XNYS',start='2021-01-01',end='2025-12-31');cl={d.strftime('%Y-%m-%d'):r.close.tz_convert('America/New_York').tz_localize(None) for d,r in cal.schedule.iterrows()};op={d.strftime('%Y-%m-%d'):r.open.tz_convert('America/New_York').tz_localize(None) for d,r in cal.schedule.iterrows()}
d=raw.timestamp_et.dt.strftime('%Y-%m-%d');raw=raw[(raw.timestamp_et>=d.map(op))&(raw.timestamp_et<d.map(cl))]
g=raw.groupby(['trading_date','ticker']).agg(open=('open','first'),high=('high','max'),low=('low','min'),close=('close','last'),volume=('volume','sum'));days=pd.DatetimeIndex(sorted(raw.trading_date.unique()));P={k:g[k].unstack('ticker').reindex(index=days,columns=S).ffill(limit=1).to_numpy(float) for k in ['open','high','low','close','volume']}
assert all(np.isfinite(v).all() for v in P.values());C=P['close'];prev=np.vstack([C[0],C[:-1]])
F=[np.clip(P[k]/prev-1,-.5,.5) for k in ['open','high','low','close']];lv=pd.DataFrame(np.log1p(P['volume']));F+=[np.clip((lv-lv.rolling(20,min_periods=1).mean()).to_numpy()/5,-2,2),np.zeros_like(C)];F=np.stack(F,axis=-1).astype('float32')
X=np.zeros((len(days),31,20,6),np.float32);metadata=np.zeros((len(days),30,10),np.float32);lr=np.diff(np.log(C),axis=0,prepend=np.log(C[:1]));Y=np.full((len(days),30,3),np.nan,np.float32)
for t in range(20,len(days)):
 X[t,:30]=F[t-20:t].transpose(1,0,2);X[t,30,:,-1]=1
 for k,h in enumerate([5,20,60,126]):
  mo=np.log(C[t-1]/C[max(0,t-1-h)]);metadata[t,:,k]=np.clip(mo,-1,1);metadata[t,:,k+4]=np.clip(mo-mo.mean(),-1,1)
 metadata[t,:,8]=lr[max(0,t-20):t].std(0)*np.sqrt(20);metadata[t,:,9]=C[t-1]/C[max(0,t-60):t].max(0)-1
 for k,h in enumerate([1,5,20]):
  if t+h<len(days):Y[t,:,k]=np.log(P['open'][t+h]/P['open'][t])/np.sqrt(h)
# Full refit uses only historical2021-2025 endpoints, never2026 price labels.
train=np.flatnonzero((np.arange(len(days))>=126)&np.isfinite(Y).all((1,2)));pre=train[days[train+20]<'2024-01-01'];sel=train[(days[train]>='2024-01-01')&(days[train+20]<'2025-01-01')]
grid=pd.DatetimeIndex(sorted(raw.timestamp_et.unique()));cols={k:raw.pivot(index='timestamp_et',columns='ticker',values=k).reindex(index=grid,columns=S).to_numpy(float) for k in ['open','high','low','close','volume']};valid=np.isfinite(cols['open']).all(1);opening=pd.DataFrame(cols['open']).ffill().to_numpy();close=pd.DataFrame(cols['close']).ffill().to_numpy();assert np.isfinite(opening).all() and np.isfinite(close).all()
idx=np.array([days.get_loc(pd.Timestamp(t.date())) for t in grid]);cutoffs=grid-pd.Timedelta(minutes=5);ends=grid+pd.to_timedelta(np.where((grid.hour==9)&(grid.minute==30),30,60),unit='m');last=np.searchsorted(ends.asi8,cutoffs.asi8)-1;last=np.maximum(last,0);known=close[last]
intraday=np.zeros((len(grid),31,6),np.float32)
oldopen=pd.DataFrame(cols['open']).ffill().to_numpy()[last];oldhi=pd.DataFrame(cols['high']).ffill().to_numpy()[last];oldlo=pd.DataFrame(cols['low']).ffill().to_numpy()[last]
lvgrid=pd.DataFrame(np.log1p(cols['volume']));vz=((lvgrid-lvgrid.rolling(20,min_periods=1).mean())/5).ffill().to_numpy()[last]
intraday[:,:30,0]=np.clip(known/C[np.maximum(idx-1,0)]-1,-.5,.5);intraday[:,:30,1]=np.clip(known/oldopen-1,-.5,.5);intraday[:,:30,2]=np.clip((oldhi-oldlo)/oldopen,0,.5);intraday[:,:30,3]=np.clip(vz,-2,2)
intraday[:,:,4]=np.clip((cutoffs.asi8-ends.asi8[last])/1e9/3600/16,0,1)[:,None]
intraday[:,:,5]=pd.Series(idx).groupby(idx).cumcount().to_numpy()[:,None]/6
assert np.isfinite(intraday).all()
events=np.flatnonzero(np.isin(idx,train));events=events[events+140<len(grid)];daystrings=days.strftime('%Y-%m-%d').to_numpy(dtype=str)
np.savez_compressed(H/'data.npz',X=X,meta=metadata,Y=Y,days=daystrings,close=C,train=train,pre=pre,select=sel,times=grid.astype(str).to_numpy(dtype=str),day_index=idx,opening=opening,known=known,valid=valid,events=events,intraday=intraday)
manifest=dict(input_data=str(p),training_range='2021-2025',development_architecture_selection='2024 known validation',final_refit_labels_end_before_2026=True,original_paper_url='https://arxiv.org/pdf/2510.14985',feature_cutoff='daily inputs finish prior session; hourly completed-bar surrogate used only for policy training',training_execution='Original observed hourly open grid, not competition minute-open; incomplete rows keep previous observed mark for training accounting and cannot trade',evaluation='Separate actual TwelveData minute opens only',available_at_certified=False,labels_never_agent_inputs=True,origins=len(train),train_events=len(events))
(H/'data_contract.json').write_text(json.dumps(manifest,indent=2)+'\n');print('TRAINING_INPUTS_READY',len(train),len(events),flush=True)
