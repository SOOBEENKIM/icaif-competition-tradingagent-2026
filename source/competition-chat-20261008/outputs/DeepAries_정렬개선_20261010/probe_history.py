"""Three read-only public price probes, no uploads and no key logging."""
from pathlib import Path
import json,datetime as dt,time
import httpx,numpy as np
ROOT=Path(__file__).resolve().parent
PRIVATE=ROOT/'private';PRIVATE.mkdir(exist_ok=True);PRIVATE.chmod(0o700)
config=json.loads((ROOT.parent/'DeepAries_본대회준비_20261010/private/runtime_secrets.json').read_text());key=config['TWELVEDATA_API_KEY']
requests=[('2024_minute','1min','2024-10-01'),('2024_halfhour','30min','2024-10-01'),('2021_halfhour','30min','2021-10-01')]
rows=[]
with httpx.Client(timeout=25,follow_redirects=False) as http:
    for i,(name,interval,day) in enumerate(requests):
        if i:time.sleep(9)
        params=dict(symbol='AAPL',interval=interval,start_date=day+' 09:30:00',end_date=day+' 16:00:00',outputsize=5000,timezone='America/New_York',prepost='false',adjust='none')
        try:
            r=http.get('https://api.twelvedata.com/time_series',params=params,headers={'Authorization':'apikey '+key});data=r.json()
        except Exception:
            rows.append(dict(probe=name,status='transport_failure'));continue
        safe={k:data[k] for k in ('meta','values','status','code') if k in data};(PRIVATE/(name+'.json')).write_text(json.dumps(safe)+'\n');(PRIVATE/(name+'.json')).chmod(0o600)
        values=data.get('values',[]);meta=data.get('meta',{});dates=[v.get('datetime','') for v in values]
        valid=r.status_code==200 and meta.get('symbol')=='AAPL' and meta.get('exchange_timezone')=='America/New_York' and all(v.startswith(day) for v in dates) and bool(values) and len(set(dates))==len(dates)
        if valid:
            for v in values:
                a=np.array([float(v[k]) for k in ('open','high','low','close','volume')]);op,hi,lo,cl,vol=a
                valid=bool(valid and np.isfinite(a).all() and min(op,hi,lo,cl)>0 and vol>=0 and lo<=min(op,cl) and hi>=max(op,cl))
        rows.append(dict(probe=name,interval=interval,day=day,http_status=r.status_code,valid=valid,rows=len(values),first=min(dates) if dates else None,last=max(dates) if dates else None))
minute=json.loads((PRIVATE/'2024_minute.json').read_text()).get('values',[]) if (PRIVATE/'2024_minute.json').exists() else []
half=json.loads((PRIVATE/'2024_halfhour.json').read_text()).get('values',[]) if (PRIVATE/'2024_halfhour.json').exists() else []
mp={v['datetime']:float(v['open']) for v in minute};comparison=[dict(datetime=v['datetime'],has_minute=v['datetime'] in mp,open_matches=abs(float(v['open'])-mp[v['datetime']])<1e-8 if v['datetime'] in mp else None) for v in half if v['datetime'][-5:-3]=='30']
report=dict(read_only_requests=3,uploads=0,probes=rows,halfhour_open_minute_open_comparison=comparison,organizer_feed_verified=False,historical_publication_time_verified=False)
(ROOT/'historical_probe_report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
