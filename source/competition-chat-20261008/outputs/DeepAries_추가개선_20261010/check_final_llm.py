from pathlib import Path
import sys,json,hashlib
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT/'runtime/agent'))
from llm_signal import classify,market_facts,PROMPT
from policy import Agent,trend_gate
scope=json.loads((ROOT/'LLM_본대회_전송명세.json').read_text());o=json.loads((ROOT/'runtime/private/official/dry_run/rounds/official-2026-10-12-r1/trace.json').read_text())['observation']
assert market_facts(o)==scope['transmitted_current_user_content'];assert PROMPT==scope['prompt'];cfg=json.loads((ROOT/'runtime/private/runtime_secrets.json').read_text())
response=classify(o,cfg['OPENAI_API_KEY'],base_url=scope['base_url'],model=scope['model'],timeout=30)
(ROOT/'LLM_final_connection_response.json').write_text(json.dumps(response,ensure_ascii=False,indent=2)+'\n')
plain=Agent().decide(o);with_llm=Agent().decide(dict(o,llm_signal=response));gate,detail=trend_gate(dict(o,llm_signal=response));same=plain['action']==with_llm['action'] and plain['weights']==with_llm['weights'];result=dict(status='PASS' if response['status']=='ok' and detail['llm_status']=='validated' and same else 'SAFE_FALLBACK' if same else 'FAIL',provider=scope['provider'],model=response.get('model'),classification_status=response['status'],semantic_status=detail['llm_status'],allocation_matches_validated_rule=same,anonymous_assets=30,network_llm_calls=1,remaining_authorized_calls=15,official_uploads=0)
(ROOT/'LLM_final_connection_check.json').write_text(json.dumps(result,indent=2)+'\n');(ROOT/'LLM_authorization_record.json').write_text(json.dumps(dict(max_calls=16,approved_by_user=True,approval_scope_file='LLM_본대회_전송명세.json',consumed_connection_calls=1,max_remaining_daily_calls=15,official_uploads_authorized=False),indent=2)+'\n');print(json.dumps(result));sys.exit(0 if result['status']=='PASS' else 2)
