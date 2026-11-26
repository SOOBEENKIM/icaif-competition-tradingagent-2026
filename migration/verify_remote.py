"""전송 manifest의 모든 regular file을 원격에서 독립 SHA256 검산한다."""
from pathlib import Path
import concurrent.futures,datetime,hashlib,json,os,time
ROOT=Path('/home/ssd-990/soobeenkim/icaif_competition_tradingagent_2026')
a=json.loads((ROOT/'migration/transfer-manifest.json').read_text());mapping={x['root']:x['destination_relative'] for x in a['root_groups']}
records=[x for x in a['file_inventory'] if x['transfer']]
start=time.monotonic()
def check(x):
    rel=mapping[x['root']]+'/'+x['relative_path'];p=ROOT/rel
    try:
        if p.is_symlink() or not p.is_file():return {'path':rel,'error':'missing_or_not_regular'}
        h=hashlib.sha256()
        with p.open('rb') as f:
            for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
        if h.hexdigest()!=x['sha256']:return {'path':rel,'error':'sha256_mismatch'}
    except OSError as e:return {'path':rel,'error':type(e).__name__}
    return None
errors=[];done=0
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
    for result in pool.map(check,records):
        done+=1
        if result:errors.append(result)
        if done%2000==0:(ROOT/'migration/verification-progress.json').write_text(json.dumps({'done':done,'total':len(records),'errors':len(errors),'elapsed_seconds':time.monotonic()-start}))
links=[]
for x in a.get('relocated_symlinks',[]):
    p=ROOT/x['destination'];target=ROOT/x['target_destination']
    p.parent.mkdir(parents=True,exist_ok=True)
    relative=os.path.relpath(target,p.parent)
    if p.is_symlink():
        if os.readlink(p)!=relative:links.append({**x,'status':'existing_link_differs'});continue
    elif p.exists():links.append({**x,'status':'existing_file_conflict'});continue
    else:p.symlink_to(relative,target_is_directory=target.is_dir())
    if x.get('original_target_missing') and p.is_symlink() and not p.exists():links.append({**x,'status':'ORIGINAL_BROKEN_LINK_PRESERVED'})
    else:links.append({**x,'status':'PASS' if p.exists() and p.resolve()==target.resolve() else 'FAIL'})
# 다른 research 링크를 가리키는 체인은 모든 링크 생성 후 최종 확인한다.
for item in links:
    if item['status'] not in ('PASS','FAIL'):continue
    p=ROOT/item['destination'];target=ROOT/item['target_destination']
    item['status']='PASS' if p.exists() and p.resolve()==target.resolve() else 'missing_target'
status='PASS' if not errors and all(x['status'] in ('PASS','ORIGINAL_BROKEN_LINK_PRESERVED') for x in links) else 'FAIL'
out={'status':status,'checked_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'target_root':str(ROOT),'checked_files':len(records),'checked_bytes':sum(x['bytes'] for x in records),'mismatches':errors,'symlinks':links,'elapsed_seconds':time.monotonic()-start,'credential_preflight':a['credential_preflight'],'quarantined_count':len(a['quarantined'])}
(ROOT/'migration/verification.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
print(json.dumps({k:v for k,v in out.items() if k not in ('credential_preflight','symlinks','mismatches')},ensure_ascii=False),flush=True)
if errors:print(json.dumps({'mismatches':errors[:10]},ensure_ascii=False))
raise SystemExit(0 if status=='PASS' else 1)
