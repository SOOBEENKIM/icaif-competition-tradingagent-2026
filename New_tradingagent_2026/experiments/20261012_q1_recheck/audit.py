"""수정본의 같은 기간·비용·보유 간격·공개 시각 및 지표를 별도 검산."""
import datetime as dt
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
PARENT=HERE.parent/'20261012_grpo_agent_v2'
sys.path[:0]=[str(PARENT/'diagnostics'),str(PARENT)]
from diagnose_saved import independent_replay,independent_decode
from data_pipeline import save,sha


def main():
    plan=json.loads((HERE/'plan.json').read_text())
    assert all(sha(p)==h for p,h in plan['frozen_sha256'].items())
    schedules=json.loads((PARENT/'schedules.json').read_text())['2024_Q1']
    source=json.loads((PARENT/'tool_bundles.json').read_text())
    corrected=json.loads((HERE/'corrected_bundles.json').read_text())
    for rid,b in corrected.items():
        assert {k:v for k,v in b.items() if k!='news'}=={k:v for k,v in source[rid].items() if k!='news'}
    reports={}
    for p in sorted((HERE/'results').glob('*/summary.json')):
        arm=p.parent.name
        summary=json.loads(p.read_text())
        rows=json.loads((p.parent/'ledger.json').read_text())
        assert len(rows)==len(schedules)==427
        independent=independent_replay(rows,schedules,.001)
        assert independent['maximum_saved_account_error']<1e-6
        delta={k:v-summary[k] for k,v in independent['metrics'].items()}
        assert max(abs(v) for v in delta.values())<1e-9
        next_allowed=0;blocked=0;model_calls=0;exposures=[]
        for i,(row,event) in enumerate(zip(rows,schedules)):
            assert row['round_id']==event['round_id'] and row['deadline']==event['deadline']
            assert np.array_equal(row['prices'],event['prices'])
            q=np.array(row['shares']);px=np.array(row['prices'])
            exposures.append(float(q@px/(row['cash']+q@px)))
            detail=row['detail']
            for e in detail.get('evidence',[]):assert pd.Timestamp(e['available_at'])<pd.Timestamp(row['deadline'])
            if arm in ('hold7','combined'):
                if i<next_allowed:
                    assert row['action']=='HOLD' and detail['model_called'] is False
                    blocked+=1
                elif detail.get('model_called'):
                    model_calls+=1
                    b=corrected[row['round_id']] if arm=='combined' else source[row['round_id']]
                    target=independent_decode(detail['codes'],b['valid'])
                    if row['weights'] is not None:
                        assert target is not None and np.max(np.abs(target-row['weights']))<1e-10
                        next_allowed=i+7
                        assert detail['next_allowed_index']==next_allowed
                    elif target is not None:
                        price=np.array(b['observed_prices']);values=np.array(row['shares_before'])*price
                        before_weights=values/(row['cash_before']+values.sum())
                        assert np.max(np.abs(target-before_weights))<=1e-10
                else:raise AssertionError('예정된 보유 보호 이외의 비정상 무추론')
        if arm in ('hold7','combined'):
            assert blocked==summary['blocked'] and model_calls==summary['model_calls']
        fee_free=independent_replay(rows,schedules,0.)
        reports[arm]={'status':'통과','metric_differences':delta,'replayed':independent,
                      'fixed_actions_no_fee_return':fee_free['metrics']['cumulative_return'],
                      'mean_equity_exposure':float(np.mean(exposures)),
                      'positive_notional_rounds':sum(r['traded_notional']>1e-6 for r in rows),
                      'guarded_hold_rounds':blocked,'verified_model_calls':model_calls,
                      'sha256':{f.name:sha(f) for f in [p,p.parent/'ledger.json']}}
    out={'as_of_utc':dt.datetime.now(dt.timezone.utc).isoformat(),'status':'전체 검산' if len(reports)==4 else '부분 검산',
         'reports':reports,'input_news_only_change_verified':True,'plan_sha256':sha(HERE/'plan.json'),
         'reviewer':'주 agent의 별도 수식·보유 간격 검산. 독립 하위 agent 검토 아님'}
    save(HERE/'audit_result.json',out)
    print(json.dumps(out,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
