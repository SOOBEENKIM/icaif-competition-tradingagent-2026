import json, pathlib, urllib.request, urllib.error, datetime, time
from zoneinfo import ZoneInfo
ROOT=pathlib.Path(__file__).resolve().parent
ET=ZoneInfo('America/New_York')
def stamp(day): return int(datetime.datetime.fromisoformat(day).replace(tzinfo=ET).timestamp())
def get(label,url):
    if '/finance/chart/' in url:
        raise RuntimeError('Yahoo market collection disabled: supplier prior automated-access permission not obtained')
    d=ROOT/'rawresponses'; d.mkdir(exist_ok=True)
    meta={'label':label,'url':url,'requested_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'access_method':'Python urllib public HTTPS GET; no account/key/cookie/login','request_headers':{'User-Agent':'ICAIF-data-preparation/1.0 personal-research'}}
    try:
        req=urllib.request.Request(url,headers=meta['request_headers'])
        with urllib.request.urlopen(req,timeout=25) as r:
            body=r.read(); meta.update(status=r.status,headers=dict(r.headers),final_url=r.url)
    except urllib.error.HTTPError as e:
        body=e.read(); meta.update(status=e.code,headers=dict(e.headers),error=str(e))
    except Exception as e:
        body=b''; meta.update(status=None,error=repr(e))
    meta['received_at_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
    (d/(label+'.body')).write_bytes(body)
    (d/(label+'.metadata.json')).write_text(json.dumps(meta,indent=2))
    with (ROOT/'collection_log.jsonl').open('a') as f:f.write(json.dumps(meta)+'\n')
    print(label,meta['status'],len(body),meta.get('error',''),flush=True)
    if 'chart' in label:
        try:
            j=json.loads(body); r=(j.get('chart',{}).get('result') or [None])[0]
            if r: print(json.dumps({'meta':r['meta'],'first':(r.get('timestamp') or [])[:3],'last':(r.get('timestamp') or [])[-3:],'count':len(r.get('timestamp') or [])}))
            else: print(j)
        except Exception: pass
    return meta
if __name__=='__main__':
    raise SystemExit('Original probe captured; Yahoo market requests now disabled by supplier policy. See source_metadata/policy_review.json.')
