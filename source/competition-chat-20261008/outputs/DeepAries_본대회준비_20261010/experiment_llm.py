"""Actual LLM calls on each day's R1 inputs only; later same-day inputs never sent."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'agent'))
from llm_signal import classify,PROMPT

def main():
    secrets=json.loads((ROOT/'private/runtime_secrets.json').read_text());key=secrets['OPENAI_API_KEY']
    snaps=json.loads((ROOT.parents[1]/'work/deeparies_joint_v2/mock/snapshots.json').read_text())
    folder=ROOT/'llm_experiment';folder.mkdir(exist_ok=True)
    (folder/'prompt.txt').write_text(PROMPT+'\n');results=[]
    for o in sorted(snaps.values(),key=lambda x:x['round_id']):
        if o['round_number']!=1:continue
        path=folder/(o['session_date']+'.json')
        value=json.loads(path.read_text()) if path.exists() else {}
        if value.get('status')!='ok':value=classify(o,key,base_url=secrets.get('LLM_BASE_URL','https://api.openai.com/v1'),model=secrets.get('LLM_MODEL','gpt-5-mini'))
        path.write_text(json.dumps(value,indent=2)+'\n');results.append(value)
        print(json.dumps({'day':o['session_date'],'status':value['status'],'reason':value.get('reason'),'model':value.get('model'),'latency':value.get('latency_seconds')}),flush=True)
        if value['status']!='ok':break
    (ROOT/'stage4_llm_calls.json').write_text(json.dumps({'actual_calls_or_saved_responses':len(results),'successful':sum(v['status']=='ok' for v in results),'historical_prices_only':True,'future_news_used':False,'news_model_not_yet_tested':True},indent=2)+'\n')
if __name__=='__main__':main()
