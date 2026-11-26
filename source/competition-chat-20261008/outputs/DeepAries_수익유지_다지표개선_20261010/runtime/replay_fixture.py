from llm_signal import market_facts,PROMPT
import hashlib,json

def signal(o):
 facts=market_facts(o);rows=[]
 for i,f in enumerate(facts):
  p=f['facts'][f'a{i}_sign_pattern'];reg={'PPP':'stable_trend','NNN':'stable_trend','NPP':'reversal','PNN':'reversal'}.get(p,'unclear');conf='low' if 'Z' in p else 'high' if reg!='unclear' else 'medium';rows.append(dict(asset_id=i,regime=reg,confidence=conf,evidence_ids=[f'a{i}_m{k}' for k in [5,20,60]]))
 return dict(status='ok',assets=rows,as_of=o['as_of'],source_as_of=o['as_of'],input_sha256=hashlib.sha256(json.dumps(facts,separators=(',',':')).encode()).hexdigest(),prompt_sha256=hashlib.sha256(PROMPT.encode()).hexdigest(),provider='offline_fixture_not_external_call',model='truth_table_fixture',external_LLM_calls=0)
