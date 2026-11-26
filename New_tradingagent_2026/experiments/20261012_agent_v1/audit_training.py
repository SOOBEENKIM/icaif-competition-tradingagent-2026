"""독립 고정점 수수료 계산으로 학습 보상과 시점·동결 해시를 검산합니다."""
import json
import numpy as np
import pandas as pd
from experiment_core import *

def main():
    data = Data()
    examples = json.loads((HERE/'training_prompts_eligible.json').read_text())
    cases = {v['round']['round_id']:v for v in json.loads((HERE/'training_observations.json').read_text())}
    max_error, checked = 0., 0
    events = pd.read_parquet(STORE/'corporate_actions.parquet')
    for record in examples:
        case = cases[record['round_id']]
        r, future = case['round'],case['future']
        row = data.row(r['round_id'])
        assert pd.Timestamp(record['label_end']) < pd.Timestamp('2024-01-01',tz='UTC')
        assert not ((events.provider_kind=='splits')&(events.event_time>pd.Timestamp(r['execution_time']))&
                    (events.event_time<=pd.Timestamp(record['label_end']))).any()
        for ev in record['evidence']:
            assert pd.Timestamp(ev['available_at']) < pd.Timestamp(record['cutoff'])
        allocations = data.candidates(row)
        w0 = np.zeros(30) if case['initial_state']==0 else allocations[4 if case['initial_state']==1 else 3]
        shares = w0*1e6/data.observed_prices(row)
        cash = (1-w0.sum())*1e6
        px = np.array(r['prices'])
        before = cash+shares@px
        rewards = []
        for w in allocations:
            if w is None:
                c,q,gross = cash,shares,0.
            else:
                post = before
                for _ in range(30):
                    post = before-.001*np.abs(w*post-shares*px).sum()
                q = w*post/px
                c = post*(1-w.sum())
                gross = np.abs(w*post-shares*px).sum()
            navs = np.array([before]+[c+q@np.array(f['prices']) for f in future])
            dd = max(1-navs/np.maximum.accumulate(navs))
            rewards.append(float(np.log(navs[-1]/before)-.5*dd-.0005*gross/before))
        error = float(np.max(np.abs(np.array(rewards)-record['rewards'])))
        max_error=max(max_error,error)
        assert error<1e-10
        checked+=6
    frozen=json.loads((HERE/'comparison_freeze.json').read_text())
    for name,value in frozen['code_sha256'].items():
        assert sha(HERE/name)==value, name
    for seed in [17,29,43]:
        folder=HERE/'models'/f'B_seed{seed}'
        assert sha(folder/'adapter_model.safetensors')==frozen['models'][str(seed)]['adapter_sha256']
        assert frozen['models'][str(seed)]['steps']==len(examples)
        history=[json.loads(v) for v in (folder/'history.jsonl').read_text().splitlines()]
        assert len(history)==len(examples) and all(np.isfinite(x['loss']) for x in history)
    save(HERE/'training_audit.json',{'status':'통과','observations':len(examples),'action_rewards_recomputed':checked,
         'max_reward_error':max_error,'frozen_code_and_adapters_unchanged':True,
         'training_drawdown_scope':'7개 후속 체결 경계의 대용 낙폭. 일별 종가를 추가하는 최종 평가 낙폭과 구분'})
    print(json.dumps({'status':'학습 보상·자료 시점·동결 모델 검산 통과','actions':checked,'max_error':max_error},ensure_ascii=False))

if __name__=='__main__':
    main()
