"""Bounded actual Camelhub experiment; no account or trading endpoints."""
import argparse, concurrent.futures, datetime as dt, hashlib, json, sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'runtime/agent'))
from round_llm import classify,digest,PROMPT


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['pilot','all'],default='pilot');parser.add_argument('--max-new-calls',type=int,default=234);args=parser.parse_args()
    if not 1<=args.max_new_calls<=234:parser.error('Call limit must be 1..234')
    config=json.loads((ROOT.parent/'DeepAries_본대회준비_20261010/private/runtime_secrets.json').read_text())
    if config.get('LLM_BASE_URL')!='https://api.camel-hub.com/v1' or config.get('LLM_MODEL')!='gemini-2.5-flash':raise ValueError('Unexpected configured provider')
    entries=json.loads((ROOT/'INPUT_MANIFEST.json').read_text())
    if args.stage=='pilot':entries=[r for r in entries if r['round_id'].startswith('validation-')]
    output=ROOT/'actual_llm_outputs';output.mkdir(exist_ok=True)
    ledgerpath=ROOT/'llm_call_ledger.json';ledger=json.loads(ledgerpath.read_text()) if ledgerpath.exists() else dict(maximum_calls=234,calls={})
    tasks=[]
    for entry in entries:
        if len(tasks)>=args.max_new_calls:break
        key=entry['round_id']+'_'+entry['mode'];path=output/(key+'.json')
        if path.exists():continue
        frozen=json.loads(Path(entry['path']).read_text());data=frozen['payload']
        if digest(data)!=entry['input_sha256']:raise ValueError('Frozen payload was altered')
        if entry['mode']=='news' and not data['news']:
            path.write_text(json.dumps(dict(status='fallback',reason='no_eligible_news',input_sha256=digest(data)))+'\n');continue
        if key in ledger['calls']:
            path.write_text(json.dumps(dict(status='fallback',reason='uncertain_original_call_not_retried',input_sha256=digest(data)))+'\n');continue
        if len(ledger['calls'])>=ledger['maximum_calls']:raise ValueError('Declared experiment quota exhausted')
        ledger['calls'][key]=dict(reserved_at_utc=dt.datetime.now(dt.timezone.utc).isoformat(),input_sha256=digest(data),prompt_sha256=hashlib.sha256(PROMPT.encode()).hexdigest())
        tasks.append((key,data,path))
    # Reserve all operations before any external request. Never retry an uncertain
    # or unattractive opinion, and never expose the private configuration.
    ledgerpath.write_text(json.dumps(ledger,indent=2)+'\n')
    print(json.dumps(dict(status='EXPERIMENT_CALLS_RESERVED',stage=args.stage,pending=len(tasks),maximum_calls=234,official_uploads=0)),flush=True)
    def run(task):
        key,data,path=task;signal=classify(data,config['OPENAI_API_KEY'])
        signal.update(round_key=key,observation_mode=data['mode'],retrospective_news_proxy=True)
        path.write_text(json.dumps(signal,ensure_ascii=False,indent=2)+'\n')
        return dict(status='EXPERIMENT_LLM_REPLY',round_key=key,reply_status=signal['status'],reason=signal.get('reason'),latency_seconds=signal.get('latency_seconds'))
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        for result in pool.map(run,tasks):print(json.dumps(result),flush=True)
    results=[json.loads(p.read_text()) for p in output.glob('*.json')]
    print(json.dumps(dict(status='EXPERIMENT_CALLS_FINISHED',responses=len(results),successful=sum(r['status']=='ok' for r in results),fallback=sum(r['status']!='ok' for r in results),official_uploads=0)),flush=True)


if __name__=='__main__':main()
