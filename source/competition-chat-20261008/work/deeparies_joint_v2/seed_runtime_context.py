from pathlib import Path
import json,sys,pandas as pd,numpy as np
H=Path(__file__).resolve().parent;R=H.parents[1];sys.path.insert(0,str(R/'outputs/ICAIF2026_모의대회/agent'));from policy import SYMBOLS
from replay import BULK
out=H/'submission_prototype/context';out.mkdir(exist_ok=True);parts=[]
for s in SYMBOLS:
 f=pd.read_csv(R/f'work/twelve_mock/icaif2026_validation_raw_twelve/{s}_1day_eligible.csv');f=f.rename(columns={'datetime':'session_date'});f=f[(f.session_date>='2026-01-01')&(f.session_date<='2026-10-07')];f['symbol']=s;parts.append(f)
pd.concat(parts).sort_values(['session_date','symbol']).to_csv(out/'daily_history.csv',index=False)
M=pd.read_json(BULK/'inputstore/minute_ohlcv.jsonl',lines=True);M['start']=pd.to_datetime(M.bar_start_utc,utc=True).dt.tz_convert('America/New_York');M['session']=M.start.dt.strftime('%Y-%m-%d');M['bucket']=((M.start.dt.hour*60+M.start.dt.minute-570)//60)
rows=[]
for (s,day,k),g in M.groupby(['symbol','session','bucket']):
 g=g.sort_values('start');required=30 if k==6 else 60;expected=pd.date_range(pd.Timestamp(day+' 09:30',tz='America/New_York')+pd.Timedelta(hours=int(k)),periods=required,freq='min')
 if len(g)!=required or not np.array_equal(g.start.to_numpy(),expected.to_numpy()):continue
 rows.append(dict(symbol=s,bar_end_utc=(g.start.iloc[-1]+pd.Timedelta(minutes=1)).tz_convert('UTC').isoformat(),open=g.open.iloc[0],high=g.high.max(),low=g.low.min(),close=g.close.iloc[-1],volume=g.volume.sum()))
pd.DataFrame(rows).sort_values(['symbol','bar_end_utc']).to_csv(out/'hourly_history.csv',index=False)
(out/'context_manifest.json').write_text(json.dumps(dict(minute_source=str(BULK),daily_cache_source='Original eligible daily history before2026June23; TwelveData daily thereafter',latest_daily='2026-10-07',received_in_bulk_after_history=True,historical_available_at_verified=False,live_requires_refresh_before_new_session=True,official_feed_verified=False),indent=2)+'\n')
print('CONTEXT_READY',len(rows))
