"""Authorized prompt improvement: only anonymized public numeric facts leave Mac."""
from pathlib import Path
import sys,json,hashlib
ROOT=Path(__file__).resolve().parent;PREP=ROOT.parent/'DeepAries_본대회준비_20261010';WS=ROOT.parents[1]
sys.path.insert(0,str(PREP/'agent'))
import llm_signal
def main():
    llm_signal.PROMPT=(PREP/'LLM_개선프롬프트_v2.txt').read_text();out=ROOT/'llm_v2';out.mkdir(exist_ok=True)
    snaps=json.loads((WS/'work/deeparies_joint_v2/mock/snapshots.json').read_text());selected={o['session_date']:o for o in snaps.values() if o['round_number']==1}
    for p in (WS/'outputs/DeepAries_지속개선/agent/manual_private/validation/rounds').glob('*/trace.json'):
        o=json.loads(p.read_text())['observation']
        if o['round_number']==1:selected[o['session_date']]=o
    scope=dict(provider='Camelhub',model='gemini-2.5-flash',max_calls=len(selected),prompt=llm_signal.PROMPT,requests=[dict(local_label=day,transmitted_user_content=llm_signal.market_facts(o)) for day,o in sorted(selected.items())],secret_or_symbol_or_team_or_account_transmission=False,future_outcomes_transmission=False,real_uploads=0)
    (ROOT/'LLM_v2_transmission_scope.json').write_text(json.dumps(scope,indent=2)+'\n')
    if '--prepare-only' in sys.argv:return
    config=json.loads((PREP/'private/runtime_secrets.json').read_text());rows=[]
    for day,o in sorted(selected.items()):
        path=out/(day+'.json');result=json.loads(path.read_text()) if path.exists() else {}
        if result.get('status')!='ok':
            result=llm_signal.classify(o,config['OPENAI_API_KEY'],base_url=config['LLM_BASE_URL'],model=config['LLM_MODEL']);path.write_text(json.dumps(result,indent=2)+'\n')
        rows.append(dict(local_day=day,status=result.get('status'),reason=result.get('reason'),prompt_sha256=result.get('prompt_sha256')))
        print(json.dumps(dict(event='prompt_v2_call_complete',index=len(rows),total=len(selected),status=result.get('status'))),flush=True)
        (ROOT/'llm_v2_call_audit.json').write_text(json.dumps(rows,indent=2)+'\n')
        if result.get('status')!='ok':break
if __name__=='__main__':main()
