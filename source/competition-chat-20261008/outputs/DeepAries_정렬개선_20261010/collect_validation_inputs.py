"""Reconstruct historical, completed input windows, never outcome-price fills."""
from pathlib import Path
import json,time,datetime as dt
import httpx,numpy as np
ROOT=Path(__file__).resolve().parent;PRIVATE=ROOT/'private/validation_input_minutes';PRIVATE.mkdir(parents=True,exist_ok=True);PRIVATE.chmod(0o700)
S='AAPL MSFT NVDA INTC CRM JPM BAC GS V PYPL LLY JNJ UNH PFE TMO AMZN TSLA WMT NKE KO CAT GE BA XOM CVX GOOGL META DIS T NEE'.split()
cfg=json.loads((ROOT.parent/'DeepAries_본대회준비_20261010/private/runtime_secrets.json').read_text());key=cfg['TWELVEDATA_API_KEY'];last=0.;attempts=0;records=[]
with httpx.Client(timeout=25,follow_redirects=False) as client:
    for s in S:
        path=PRIVATE/f'{s}.json'
        if path.exists():continue
        time.sleep(max(0.,9-(time.monotonic()-last)));last=time.monotonic();attempts+=1
        try:r=client.get('https://api.twelvedata.com/time_series',params=dict(symbol=s,interval='1min',start_date='2026-10-07',end_date='2026-10-10',outputsize=5000,timezone='America/New_York',prepost='false',adjust='none'),headers={'Authorization':'apikey '+key});d=r.json()
        except Exception:raise SystemExit('Source transport failure; no upload and no hidden retry') from None
        m=d.get('meta',{});values=d.get('values',[])
        if r.status_code!=200 or m.get('symbol')!=s or m.get('interval')!='1min' or m.get('exchange_timezone')!='America/New_York' or not values or len(values)>=5000:raise SystemExit('Source refused or invalid metadata; no upload')
        times=[v['datetime'] for v in values]
        if len(times)!=len(set(times)) or not all('2026-10-07'<=v[:10]<='2026-10-09' for v in times):raise SystemExit('Wrong source range or duplicate minutes')
        invalid=[]
        for v in values:
            a=np.array([float(v[k]) for k in ['open','high','low','close','volume']]);op,hi,lo,cl,vol=a
            if not (np.isfinite(a).all() and min(op,hi,lo,cl)>0 and vol>=0 and lo<=min(op,cl) and hi>=max(op,cl)):invalid.append(v['datetime'])
        safe={k:d[k] for k in ['meta','values','status'] if k in d};safe['retrieved_at_utc']=dt.datetime.now(dt.timezone.utc).isoformat();safe['actual_available_at_original_decision_verified']=False;safe['invalid_ohlcv_dates']=invalid;path.write_text(json.dumps(safe,separators=(',',':'))+'\n');path.chmod(0o600);records.append(dict(symbol=s,rows=len(values),invalid_rows_quarantined=len(invalid)))
        if len(records)%5==0:print(json.dumps(dict(status='RECONSTRUCTING_PAST_INPUT_ONLY',completed=len(records),total=30,uploads=0)),flush=True)
report=dict(status='COLLECTION_COMPLETE',read_only_requests=attempts,files=len(list(PRIVATE.glob('*.json'))),origin='later downloaded historical1min OHLCV; original receipt payload not retained',actual_available_at_original_decision_verified=False,as_of_filter_required=True,prices_never_used_to_replace_official_execution_prices=True,uploads=0)
(ROOT/'validation_input_reconstruction_report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
