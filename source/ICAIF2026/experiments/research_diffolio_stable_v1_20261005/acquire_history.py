"""Bounded unauthenticated public historical sources; never requests live data."""
from pathlib import Path
import urllib.request,json,hashlib,time,datetime,sys
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent;OUT=HERE/'history';OUT.mkdir(exist_ok=True)
manifest=[]
def fetch(name,url):
 p=OUT/name;start=time.monotonic()
 if p.exists():b=p.read_bytes();status='EXACT_EXISTING_FILE'
 else:
  try:
   with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0'}),timeout=35) as f:b=f.read()
   p.write_bytes(b);status='DOWNLOADED'
  except Exception as e:
   manifest.append({'name':name,'url':url,'status':'FAILED','error':str(e),'seconds':time.monotonic()-start});return None
 manifest.append({'name':name,'url':url,'status':status,'bytes':len(b),'sha256':hashlib.sha256(b).hexdigest(),'downloaded_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'seconds':time.monotonic()-start,'terms':'Public unauthenticated historical research access; provider copyright retained; no redistribution permission inferred','point_in_time_vintage':False});return b
symbols=[s for group in json.loads((ROOT/'vendor/starter-kit/universe.json').read_text())['sectors'].values() for s in group]
for ticker in symbols:
 fetch(ticker+'.json','https://query1.finance.yahoo.com/v8/finance/chart/'+ticker+'?period1=1483228800&period2=1609459200&interval=1d&events=div%2Csplits')
for ticker in ['SPY','UUP','GLD','%5EVIX']:
 fetch(ticker.replace('%5E','')+'.json','https://query1.finance.yahoo.com/v8/finance/chart/'+ticker+'?period1=1483228800&period2=1767225600&interval=1d&events=div%2Csplits')
fetch('ff3_daily.zip','https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_daily_CSV.zip')
fetch('goyal.xlsx','https://docs.google.com/spreadsheets/d/1qwpl2R_DNujpU5YUkk8lacP1tTeMb9iJ/export?format=xlsx')
fetch('term_spread.csv','https://fred.stlouisfed.org/graph/graph.csv?id=T10Y3M&cosd=2017-01-01&coed=2025-12-31')
(HERE/'history_provenance.json').write_text(json.dumps(manifest,indent=2));print(json.dumps({'files':len(manifest),'failed':[x for x in manifest if x['status']=='FAILED'],'seconds':sum(x['seconds'] for x in manifest)},indent=2))
