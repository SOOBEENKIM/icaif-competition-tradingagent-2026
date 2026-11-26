"""Read-only, resumable2021-2025 half-hour history, at most150 requests."""
from pathlib import Path
import json,datetime as dt,time,hashlib
import httpx,numpy as np
ROOT=Path(__file__).resolve().parent;PRIVATE=ROOT/'private';RAW=PRIVATE/'aligned_history';RAW.mkdir(parents=True,exist_ok=True);PRIVATE.chmod(0o700);RAW.chmod(0o700)
SYMBOLS='AAPL MSFT NVDA INTC CRM JPM BAC GS V PYPL LLY JNJ UNH PFE TMO AMZN TSLA WMT NKE KO CAT GE BA XOM CVX GOOGL META DIS T NEE'.split()
config=json.loads((ROOT.parent/'DeepAries_본대회준비_20261010/private/runtime_secrets.json').read_text());key=config['TWELVEDATA_API_KEY']
ledger_path=PRIVATE/'aligned_request_ledger.json';ledger=json.loads(ledger_path.read_text()) if ledger_path.exists() else {'attempted':0,'receipts':[]};rows=[];last=0.
def save():
    pending=ledger_path.with_suffix('.pending');pending.write_text(json.dumps(ledger,indent=2)+'\n');pending.chmod(0o600);pending.replace(ledger_path)
def validate(data,s,year):
    meta=data.get('meta',{});values=data.get('values',[])
    if meta.get('symbol')!=s or meta.get('exchange_timezone')!='America/New_York' or meta.get('interval')!='30min' or meta.get('currency')!='USD':raise ValueError('Source metadata mismatch')
    if not values or len(values)>=5000:raise ValueError('No data or truncated data')
    dates=[v['datetime'] for v in values]
    if len(set(dates))!=len(dates) or not all(v.startswith(str(year)) for v in dates):raise ValueError('Wrong range or duplicate rows')
    invalid=[]
    for v in values:
        a=np.array([float(v[k]) for k in ('open','high','low','close','volume')]);op,hi,lo,cl,vol=a
        if not (np.isfinite(a).all() and min(op,hi,lo,cl)>0 and vol>=0 and lo<=min(op,cl) and hi>=max(op,cl)):invalid.append(v['datetime'])
    return dict(symbol=s,year=year,rows=len(values),first=min(dates),last=max(dates),invalid_ohlcv_dates=invalid,invalid_rows_quarantined=len(invalid))

try:
    with httpx.Client(timeout=25,follow_redirects=False) as http:
        for year in range(2021,2026):
            for s in SYMBOLS:
                path=RAW/f'{s}_{year}.json'
                if path.exists():
                    rows.append(validate(json.loads(path.read_text()),s,year));continue
                if ledger['attempted']>=151:raise RuntimeError('Local151-request limit exhausted; inspect before resuming')
                time.sleep(max(0.,9-(time.monotonic()-last)));last=time.monotonic();ledger['attempted']+=1;ledger['receipts'].append(dict(symbol=s,year=year,started_at_utc=dt.datetime.now(dt.timezone.utc).isoformat()));save()
                try:
                    response=http.get('https://api.twelvedata.com/time_series',params=dict(symbol=s,interval='30min',start_date=f'{year}-01-01',end_date=f'{year+1}-01-01',outputsize=5000,timezone='America/New_York',prepost='false',adjust='none'),headers={'Authorization':'apikey '+key});data=response.json()
                except Exception:raise RuntimeError('Source transport failure; checkpoint retained') from None
                if response.status_code!=200 or data.get('status')!='ok':raise RuntimeError('Source refused request; stop without retries or logging error payload')
                info=validate(data,s,year);safe={k:data[k] for k in ('meta','values','status') if k in data};safe['retrieved_at_utc']=dt.datetime.now(dt.timezone.utc).isoformat();path.write_text(json.dumps(safe,separators=(',',':'))+'\n');path.chmod(0o600);rows.append(info);ledger['receipts'][-1].update(info,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),completed=True);save()
                if len(rows)%5==0:print(json.dumps(dict(status='HISTORICAL_HALF_HOUR_COLLECTION',completed=len(rows),total=150,read_only=True,uploads=0)),flush=True)
    report=dict(status='COLLECTION_COMPLETE',files=len(rows),requests_attempted=ledger['attempted'],rows=sum(v['rows'] for v in rows),invalid_rows_quarantined=sum(v['invalid_rows_quarantined'] for v in rows),coverage=rows,source_interval='30min',source_adjust='none',historical_publication_time_verified=False,organizer_feed_verified=False,only_AAPL_2024_10_01_minute_open_match_verified=True,uploads=0)
except Exception as e:
    report=dict(status='STOPPED_WITH_CHECKPOINT',files=len(rows),requests_attempted=ledger['attempted'],reason=str(e),uploads=0)
(ROOT/'aligned_history_collection_report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='coverage'}),flush=True)
