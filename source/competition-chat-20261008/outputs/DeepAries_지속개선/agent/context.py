from pathlib import Path
import json,numpy as np,pandas as pd,exchange_calendars as xc
from base_optimizer import SYMBOLS
ROOT=Path(__file__).resolve().parent

def enrich(obs,context_dir):
 folder=Path(context_dir);daily=pd.read_csv(folder/'daily_history.csv',dtype={'session_date':str});assert not daily.duplicated(['symbol','session_date']).any();day=obs['session_date'];daily=daily[daily.session_date<day]
 dates=sorted(daily.session_date.unique());cal=xc.get_calendar('XNYS',start=day[:4]+'-01-01',end=str(int(day[:4])+1)+'-12-31');session=cal.date_to_session(day,direction='none');required_prior=cal.previous_session(session).strftime('%Y-%m-%d')
 if not dates or dates[-1]!=required_prior:raise ValueError('Daily context must end at the immediately preceding market session; refresh required')
 P={k:daily.pivot(index='session_date',columns='symbol',values=k).reindex(index=dates,columns=SYMBOLS).to_numpy(float) for k in ['open','high','low','close','volume']}
 if len(dates)<147 or not all(np.isfinite(v).all() for v in P.values()):raise ValueError('Insufficient or incomplete prior daily context')
 C=P['close'];prev=np.vstack([C[:1],C[:-1]]);F=[np.clip(P[k]/prev-1,-.5,.5) for k in ['open','high','low','close']];lv=pd.DataFrame(np.log1p(P['volume']));F+=[np.clip((lv-lv.rolling(20,min_periods=1).mean()).to_numpy()/5,-2,2),np.zeros_like(C)];F=np.stack(F,-1).astype('float32');x=np.zeros((31,20,6),np.float32);x[:30]=F[-20:].transpose(1,0,2);x[30,:,-1]=1
 m=np.zeros((30,10),np.float32)
 for k,h in enumerate((5,20,60,126)):
  mo=np.log(C[-1]/C[-1-h]);m[:,k]=np.clip(mo,-1,1);m[:,k+4]=np.clip(mo-mo.mean(),-1,1)
 m[:,8]=np.diff(np.log(C),axis=0)[-20:].std(0)*np.sqrt(20);m[:,9]=C[-1]/C[-60:].max(0)-1
 hourly=pd.read_csv(folder/'hourly_history.csv');hourly['end']=pd.to_datetime(hourly.bar_end_utc,utc=True);cutoff=pd.Timestamp(obs['decision_cutoff_utc_exclusive']);hourly=hourly[hourly.end<cutoff];ex=np.zeros((31,6),np.float32)
 for i,s in enumerate(SYMBOLS):
  g=hourly[hourly.symbol==s].sort_values('end')
  if g.empty:raise ValueError('No complete past hourly input')
  b=g.iloc[-1];lv=np.log1p(g.volume);z=np.clip((lv-lv.rolling(20,min_periods=1).mean())/5,-2,2).iloc[-1];ex[i,:4]=[np.clip(b.close/C[-1,i]-1,-.5,.5),np.clip(b.close/b.open-1,-.5,.5),np.clip((b.high-b.low)/b.open,0,.5),z];ex[i,4]=np.clip((cutoff-b.end).total_seconds()/3600/16,0,1)
 ex[30,4]=ex[0,4];ex[:,5]=(obs['round_number']-1)/6
 return dict(obs,deep_X=x.tolist(),joint_metadata=m.tolist(),hourly_intraday=ex.tolist(),daily_last_session=dates[-1])

def update_hourly(folder,parsed):
 folder=Path(folder);rows=[]
 for s,bars in parsed.items():
  f=pd.DataFrame(bars)
  if f.empty:continue
  f['start']=pd.to_datetime(f.bar_start_utc,utc=True).dt.tz_convert('America/New_York');f['session']=f.start.dt.strftime('%Y-%m-%d');f['bucket']=((f.start.dt.hour*60+f.start.dt.minute-570)//60)
  for (day,k),g in f.groupby(['session','bucket']):
   g=g.sort_values('start');required=30 if k==6 else 60
   if len(g)!=required or g.start.duplicated().any():continue
   expected=pd.date_range(pd.Timestamp(day+' 09:30',tz='America/New_York')+pd.Timedelta(hours=int(k)),periods=required,freq='min')
   if not np.array_equal(g.start.to_numpy(),expected.to_numpy()):continue
   rows.append(dict(symbol=s,bar_end_utc=(g.start.iloc[-1]+pd.Timedelta(minutes=1)).tz_convert('UTC').isoformat(),open=g.open.iloc[0],high=g.high.max(),low=g.low.min(),close=g.close.iloc[-1],volume=g.volume.sum()))
 old=pd.read_csv(folder/'hourly_history.csv');allrows=pd.concat([old,pd.DataFrame(rows)]).drop_duplicates(['symbol','bar_end_utc'],keep='last').sort_values(['symbol','bar_end_utc']);allrows.to_csv(folder/'hourly_history.csv',index=False)
