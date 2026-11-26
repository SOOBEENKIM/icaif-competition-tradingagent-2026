"""고정 훈련 입력에서 행동 숫자의 의미를 맞바꾼 단일 진단. 학습 없음."""
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(EXP))
from data_pipeline import initial_account, save, sha
from policy import Policy, account_state, action_text, categorical_logprobs


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '0'
    assert not (HERE / 'action_encoding_probe.json').exists()
    status = json.loads((EXP / 'jobs/untrained/status.json').read_text())
    interrupted = (HERE / 'untrained_interruption.json').exists()
    assert status.get('status') == '완료' or (interrupted and status.get('status') == '실패 또는 부분 완료'), '이전 GPU 평가가 실행 중입니다.'
    with (EXP.parent / 'physical_gpu_0.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        start = time.monotonic()
        examples = json.loads((EXP / 'training_examples.json').read_text())
        bundles = json.loads((EXP / 'tool_bundles.json').read_text())
        contract = json.loads((HERE / 'encoding_probe_plan.json').read_text())
        selected = {x['round']['round_id']: x for x in examples}
        policy = Policy(trainable=False)
        results = []
        for round_id in contract['training_round_ids']:
            example = selected[round_id]
            bundle = bundles[round_id]
            cash, shares = initial_account(bundle, example['initial_state'])
            state = account_state(bundle, cash, shares)
            original = action_text(bundle, state, 3)
            old = '첫 숫자는 0=현재 보유 유지(출력 종료), 1=새 비중으로 거래.'
            new = '첫 숫자는 1=현재 보유 유지(출력 종료), 0=새 비중으로 거래.'
            assert old in original
            swapped = original.replace(old, new)
            with torch.no_grad():
                x = policy.inputs([original, swapped])
                logits = policy.model(**x, use_cache=False, logits_to_keep=1).logits[:, -1, policy.digits]
                lp = categorical_logprobs(logits, 2)
                probs = lp.exp().cpu().numpy()
            chosen = probs.argmax(-1).tolist()
            decoded = ['HOLD' if chosen[0] == 0 else 'TRADE', 'HOLD' if chosen[1] == 1 else 'TRADE']
            results.append({'round_id': round_id, 'initial_state': example['initial_state'],
                            'original_probabilities': probs[0].tolist(), 'swapped_probabilities': probs[1].tolist(),
                            'chosen_digits': chosen, 'decoded_actions': decoded,
                            'same_semantic_action': decoded[0] == decoded[1]})
        output = {'status': '완료', 'as_of_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
                  'results': results, 'semantic_consistency_count': sum(r['same_semantic_action'] for r in results),
                  'total_pairs': len(results), 'elapsed_seconds': time.monotonic() - start,
                  'plan_sha256': sha(HERE/'encoding_probe_plan.json'),
                  'limitations': '훈련 전 기본 모델의 첫 행동 숫자 민감도만 검사. 의미 일관성 실패가 전체 손실의 단독 원인임을 입증하지 않음',
                  'new_training_updates': 0, 'evaluation_price_labels_read': 0, 'official_orders': 0}
        save(HERE / 'action_encoding_probe.json', output)
        print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
