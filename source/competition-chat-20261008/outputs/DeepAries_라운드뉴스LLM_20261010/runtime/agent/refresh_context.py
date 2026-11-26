"""Manual hidden-key daily-context refresh, 30 read-only source requests."""
from pathlib import Path
import argparse,getpass,time,datetime,json
import numpy as np,pandas as pd,httpx
from base_optimizer import SYMBOLS
p=argparse.ArgumentParser();p.add_argument('--context-dir',type=Path,required=True);p.add_argument('--before-session',required=True);p.add_argument('--remaining-credits',type=int,required=True);args=p.parse_args()
if args.remaining_credits<30:raise SystemExit('30 credits required')
key=getpass.getpass('Twelve Data API key (hidden): ')
if input('30 daily requests. Type SEND to start: ')!='SEND':raise SystemExit('No requests sent')
records=[];receipts=[]
try:
 with httpx.Client(timeout=25,follow_redirects=False) as http:
  for i,s in enumerate(SYMBOLS):
   if i:time.sleep(8.5)
   try:r=http.get('https://api.twelvedata.com/time_series',params=dict(symbol=s,interval='1day',outputsize=200,timezone='America/New_York',adjust='none',prepost='false'),headers={'Authorization':'apikey '+key});d=r.json()
   except Exception:raise SystemExit('Source request failed; context unchanged') from None
   received=datetime.datetime.now(datetime.timezone.utc).isoformat()
   if r.status_code!=200 or d.get('status')!='ok' or d.get('meta',{}).get('symbol')!=s or d['meta'].get('exchange_timezone')!='America/New_York' or d['meta'].get('currency')!='USD':raise SystemExit('Source response invalid; context unchanged')
   seen=set()
   for b in d.get('values',[]):
    day=b['datetime'][:10]
    if day in seen:raise SystemExit('Duplicate daily date; context unchanged')
    seen.add(day);nums=np.array([float(b[k]) for k in ['open','high','low','close','volume']]);o,h,l,c,v=nums
    if not np.isfinite(nums).all() or min(o,h,l,c)<=0 or v<0 or l>min(o,c) or h<max(o,c):raise SystemExit('Invalid OHLCV; context unchanged')
    if day<args.before_session:records.append(dict(symbol=s,session_date=day,**dict(zip(['open','high','low','close','volume'],nums.tolist()))))
   receipts.append(dict(symbol=s,received_at_utc=received))
 args.context_dir.mkdir(parents=True,exist_ok=True);path=args.context_dir/'daily_history.csv';old=pd.read_csv(path) if path.exists() else pd.DataFrame();merged=pd.concat([old,pd.DataFrame(records)]).drop_duplicates(['symbol','session_date'],keep='last').sort_values(['session_date','symbol']);merged.to_csv(path.with_suffix('.csv.pending'),index=False);path.with_suffix('.csv.pending').replace(path)
 (args.context_dir/'daily_receipts.json').write_text(json.dumps(dict(requests=30,before_session=args.before_session,receipts=receipts),indent=2)+'\n');print('Daily context refreshed, requests=30. No uploads.')
finally:key=''
