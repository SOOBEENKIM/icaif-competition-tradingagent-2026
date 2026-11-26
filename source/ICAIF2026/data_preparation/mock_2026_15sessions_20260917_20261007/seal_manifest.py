"""Seal all local deliverables; --check only reads and checks exact stored bytes.
After re-running any producer/validator, re-seal before distributing the hashes.
"""
import argparse,hashlib,json,pathlib
R=pathlib.Path(__file__).resolve().parent
EXCLUDE={'sha256_manifest.json','SHA256SUMS'}
def files():return sorted(p for p in R.rglob('*') if p.is_file() and p.name not in EXCLUDE and '__pycache__' not in p.parts and 'twelvedata_user_runs' not in p.parts)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 a=argparse.ArgumentParser();a.add_argument('--check',action='store_true');args=a.parse_args()
 if args.check:
  m=json.loads((R/'sha256_manifest.json').read_text());fail=[x['path'] for x in m['files'] if not (R/x['path']).exists() or sha(R/x['path'])!=x['sha256']];actual={str(p.relative_to(R)) for p in files()};known={x['path'] for x in m['files']};extra=sorted(actual-known);ok=not fail and not extra
  print(json.dumps({'status':'PASS' if ok else 'FAIL','files_checked':len(known),'mismatch_or_missing':fail,'unsealed_files':extra,'sha256_manifest_sha256':sha(R/'sha256_manifest.json')},indent=2));return 0 if ok else 1
 entries=[{'path':str(p.relative_to(R)),'bytes':p.stat().st_size,'sha256':sha(p)} for p in files()]
 (R/'sha256_manifest.json').write_text(json.dumps({'algorithm':'sha256','files':entries,'excludes':['sha256_manifest.json','SHA256SUMS','__pycache__/**','twelvedata_user_runs/**'],'exclusion_reasons':'manifestselfhashcycle; runtimebytecode; futuremanualrunsareseparateacquisitions'},indent=2)+'\n')
 (R/'SHA256SUMS').write_text(''.join(f'{x["sha256"]}  {x["path"]}\n' for x in entries));print('sealed',len(entries),'files; manifestSHA256',sha(R/'sha256_manifest.json'));return 0
if __name__=='__main__':raise SystemExit(main())
