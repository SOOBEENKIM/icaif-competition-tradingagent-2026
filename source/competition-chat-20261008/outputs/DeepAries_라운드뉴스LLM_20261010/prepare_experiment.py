"""Freeze causal price observations and deterministic public headline samples."""
from pathlib import Path
import argparse, datetime as dt, hashlib, json, sys

ROOT=Path(__file__).resolve().parent;WS=ROOT.parents[1]
sys.path.insert(0,str(ROOT/'runtime/agent'))
from context import enrich
from round_news import collect,select
from round_llm import payload,PROMPT,digest


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--collect-news',action='store_true');args=parser.parse_args()
    observations=json.loads((WS/'work/deeparies_joint_v2/mock/snapshots.json').read_text())
    observations.update({p.parent.name:json.loads(p.read_text())['observation'] for p in (WS/'outputs/DeepAries_지속개선/agent/manual_private/validation/rounds').glob('*/trace.json')})
    observations={k:v for k,v in observations.items() if k!='mock-2026-09-22-r5'}
    # The exact incomplete execution round is removed by the evaluation engine.
    for rid in list(observations):
        if '2026-09-22' in rid and observations[rid]['round_number']==5:del observations[rid]
    days=sorted({o['session_date'] for o in observations.values()})
    if args.collect_news:
        for day in days:
            news=collect(day,ROOT/'news_sources')
            (ROOT/'news_sources'/('day_'+day+'.json')).write_text(json.dumps(news,ensure_ascii=False,indent=2)+'\n')
            print(json.dumps(dict(status='PUBLIC_HEADLINES_COLLECTED',session=day,count=len(news['records']),failed_queries=news['errors'])),flush=True)
    folder=ROOT/'inputs';folder.mkdir(exist_ok=True);manifest=[]
    for rid,o in sorted(observations.items(),key=lambda kv:kv[1]['as_of']):
        o=enrich(o,ROOT/'runtime/agent/context')
        source=ROOT/'news_sources'/('day_'+o['session_date']+'.json')
        if not source.exists():raise ValueError('Collect the public news sample first')
        news=select(json.loads(source.read_text())['records'],o['as_of'],retrospective=True)
        for mode in ('price_only','news'):
            data=payload(o,news,mode)
            path=folder/(rid+'_'+mode+'.json')
            value=dict(round_id=rid,as_of=o['as_of'],decision_cutoff=o['decision_cutoff_utc_exclusive'],observation=o,payload=data,input_sha256=digest(data),
                       news_count=len(data['news']),historical_news_version_verified=False)
            path.write_text(json.dumps(value,ensure_ascii=False,separators=(',',':'))+'\n')
            manifest.append(dict(path=str(path),round_id=rid,mode=mode,input_sha256=digest(data),news_count=len(data['news'])))
    (ROOT/'INPUT_MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n')
    (ROOT/'LLM_TRANSMISSION_SPEC.json').write_text(json.dumps(dict(provider='https://api.camel-hub.com/v1/chat/completions',model='gemini-2.5-flash',
        maximum_calls=234,prompt=PROMPT,prompt_sha256=hashlib.sha256(PROMPT.encode()).hexdigest(),payloads=manifest,
        exact_payload_location='The payload key of each listed JSON; observation is NEVER transmitted',
        authorization='Latest explicit user instruction to modify and experiment with per-round price/news LLM',official_uploads=0),ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(status='EXACT_LLM_PAYLOADS_FROZEN',observations=len(observations),payloads=len(manifest),news_rounds=sum(x['mode']=='news' and x['news_count']>0 for x in manifest),official_uploads=0)),flush=True)


if __name__=='__main__':main()
