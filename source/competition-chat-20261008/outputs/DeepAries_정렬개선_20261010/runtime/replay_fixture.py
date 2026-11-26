"""Offline fixtures only. No LLM request and no outcome-price access."""
from pathlib import Path
import sys,json,hashlib
ROOT=Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))
from aligned_head import ReplayAlignedSource
from llm_signal import market_facts,PROMPT
source=ReplayAlignedSource()
def enrich_fixture(o,with_llm=False):
    o=source.enrich(o)
    if with_llm:
        facts=market_facts(o);rows=[]
        for i,f in enumerate(facts):
            p=f['facts'][f'a{i}_sign_pattern'];r={'PPP':'stable_trend','NNN':'stable_trend','NPP':'reversal','PNN':'reversal'}.get(p,'unclear');c='low' if 'Z' in p else 'high' if r!='unclear' else 'medium';rows.append(dict(asset_id=i,regime=r,confidence=c,evidence_ids=[f'a{i}_m{k}' for k in [5,20,60]]))
        o=dict(o,llm_signal=dict(status='ok',assets=rows,as_of=o['as_of'],source_as_of=o['as_of'],input_sha256=hashlib.sha256(json.dumps(facts,separators=(',',':')).encode()).hexdigest(),prompt_sha256=hashlib.sha256(PROMPT.encode()).hexdigest(),provider='offline_fixture_not_external_LLM_call',model='truth_table_fixture',external_LLM_calls=0))
    return o
