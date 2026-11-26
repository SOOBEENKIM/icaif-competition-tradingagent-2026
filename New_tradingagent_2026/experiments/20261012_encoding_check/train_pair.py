"""인코딩 비교 결과가 재학습을 지지할 때만 쓰는 별도 대응 훈련 실행기.

plan_training.json이 없으면 실행하지 않습니다. 현재 실행 중인 본실험과 출력 경로를 공유하지 않습니다.
"""
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from field_policy import HERE, PARENT, FieldPolicy, action_text as field_text
from policy import Policy, account_state, routing_text, action_text
from data_pipeline import initial_account, save, sha
from runner import reward, update


def trainable_hash(policy):
    digest=hashlib.sha256()
    for name,value in policy.model.named_parameters():
        if value.requires_grad:
            digest.update(name.encode());digest.update(value.detach().cpu().float().numpy().tobytes())
    return digest.hexdigest()


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='0'
    plan=json.loads((HERE/'plan_training.json').read_text())
    assert plan['status']=='대응 재학습 실행 승인'
    assert all(sha(p)==h for p,h in plan['frozen_sha256'].items())
    examples={x['round']['round_id']:x for x in json.loads((PARENT/'training_examples.json').read_text())}
    bundles=json.loads((PARENT/'tool_bundles.json').read_text())
    order=list(np.random.default_rng(plan['seed']).permutation(len(plan['training_round_ids'])))
    initial_sha=None
    with (PARENT.parent/'physical_gpu_0.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for arm in plan['arms']:
            folder=HERE/'paired_training'/arm
            folder.mkdir(parents=True,exist_ok=True)
            assert not (folder/'history.jsonl').exists()
            start=time.monotonic()
            policy=(FieldPolicy if arm=='field_headers' else Policy)(seed=plan['seed'],trainable=True)
            identity=trainable_hash(policy)
            if initial_sha is None:initial_sha=identity
            else:assert identity==initial_sha,'초기 LoRA 가중치 불일치'
            optimizer=torch.optim.AdamW([p for p in policy.model.parameters() if p.requires_grad],lr=plan['learning_rate'])
            save(folder/'started.json',{'status':'진행 중','initial_trainable_sha256':identity,
                                      'started_at_utc':dt.datetime.now(dt.timezone.utc).isoformat(),'plan_sha256':sha(HERE/'plan_training.json')})
            for step,index in enumerate(order,1):
                assert time.monotonic()-start < plan['maximum_train_seconds_per_arm']
                assert dt.datetime.now(dt.timezone.utc)<dt.datetime.fromisoformat(plan['absolute_stop_utc'])
                round_id=plan['training_round_ids'][int(index)]
                example=examples[round_id];bundle=bundles[round_id]
                cash,shares=initial_account(bundle,example['initial_state'])
                state=account_state(bundle,cash,shares);rt=routing_text(bundle,state)
                text_fn=field_text if arm=='field_headers' else action_text
                sample=policy.rollout(rt,lambda route:text_fn(bundle,state,route),group=4)
                rewards=[reward(example,bundle,cash,shares,c)[0] for c in sample['codes']]
                result=update(policy,optimizer,rt,sample,rewards)
                row={'arm':arm,'step':step,'round_id':round_id,'elapsed_seconds':time.monotonic()-start,**result}
                with (folder/'history.jsonl').open('a') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')
                if step<=3 or step%20==0:print(json.dumps(row,ensure_ascii=False),flush=True)
                if step<=3 or step%64==0:
                    save(folder/f'trajectory_step{step}.json',{'round_id':round_id,'rollout':sample,'rewards':rewards})
                if step%64==0:
                    policy.model.save_pretrained(folder/f'step{step}',safe_serialization=True)
            policy.model.save_pretrained(folder/'final',safe_serialization=True)
            save(folder/'complete.json',{'status':'완료','steps':step,'seed':plan['seed'],'arm':arm,
                'elapsed_seconds':time.monotonic()-start,'initial_trainable_sha256':identity,
                'adapter_sha256':sha(folder/'final/adapter_model.safetensors'),'max_allocated_bytes':torch.cuda.max_memory_allocated()})
            del optimizer,policy
            import gc
            gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
        save(HERE/'paired_training/completed.json',{'status':'두 대응 조건 학습 완료','plan_sha256':sha(HERE/'plan_training.json')})


if __name__=='__main__':
    main()
