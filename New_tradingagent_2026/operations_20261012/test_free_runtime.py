"""유료 호출 차단과 보존 정책의 gate 동치를 별도로 확인합니다."""
import hashlib
import itertools
import json
from pathlib import Path
from unittest.mock import Mock,patch
import numpy as np
import free_official_runner as runner
from policy import trend_gate
from llm_signal import market_facts,PROMPT

def main():
    checked=0
    for values in itertools.product([-0.01,0.,0.01],repeat=3):
        meta=np.zeros((30,10));meta[:,:3]=values
        o={'joint_metadata':meta.tolist(),'as_of':'2026-10-12T10:00:00+00:00'}
        facts=market_facts(o);rows=[]
        for f in facts:
            i=f['asset_id'];pattern=f['facts'][f'a{i}_sign_pattern']
            regime={'PPP':'stable_trend','NNN':'stable_trend','NPP':'reversal','PNN':'reversal'}.get(pattern,'unclear')
            confidence='low' if 'Z' in pattern else 'medium' if regime=='unclear' else 'high'
            rows.append({'asset_id':i,'regime':regime,'confidence':confidence,'evidence_ids':[f'a{i}_m{k}' for k in [5,20,60]]})
        reference=dict(o,llm_signal={'status':'ok','assets':rows,'as_of':o['as_of'],
          'input_sha256':hashlib.sha256(json.dumps(facts,separators=(',',':')).encode()).hexdigest(),
          'prompt_sha256':hashlib.sha256(PROMPT.encode()).hexdigest()})
        agent=Mock();agent.decide.side_effect=lambda obs:trend_gate(obs)
        free=runner.NoPaidAgent(agent,runner.PRIVATE/'test_fixture_unused')
        with patch.object(runner.llm_signal,'classify',side_effect=AssertionError('LLM 호출 발생')) as llm:
            actual,_=free.decide(o);expected,_=trend_gate(reference)
            assert np.array_equal(actual,expected)
            llm.assert_not_called()
        checked+=1
    try:runner.prohibited_llm()
    except runner.AutomationError:checked+=1
    else:raise AssertionError('유료 호출 차단 실패')
    result={'status':'통과','checks':checked,'truth_table_patterns':27,'paid_api_calls':0,'official_uploads':0,
      'scope':'검증된 분류 응답 fixture와 0원 결정론적 gate의 동치. 실제 LLM 호출을 수행했다고 주장하지 않음',
      'operation_identity':runner.operation_identity()}
    (runner.HERE/'free_runtime_tests.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False))

if __name__=='__main__':main()
