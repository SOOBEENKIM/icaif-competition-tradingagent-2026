"""같은 개발 구간에서 뉴스 치환과 출력 직렬화를 각각 하나씩 바꿔 비교."""
import collections
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

from field_policy import HERE, PARENT, FieldPolicy, action_text as field_action_text
from policy import Policy, action_text, routing_text, account_state, allocation
from data_pipeline import replay, save_replay, save, sha
from audit_results import audit


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='0'
    plan=json.loads((HERE/'plan.json').read_text())
    assert all(sha(p)==h for p,h in plan['frozen_sha256'].items())
    source=json.loads((PARENT/'tool_bundles.json').read_text())
    corrected=json.loads((HERE/'corrected_news_bundles.json').read_text())
    schedules=json.loads((HERE/'schedules.json').read_text())
    assert not (HERE/'completed.json').exists()
    with (PARENT.parent/'physical_gpu_0.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        start=time.monotonic()
        model=FieldPolicy(trainable=False)
        results=[]
        for period,schedule in schedules.items():
            original_rows=json.loads((PARENT/'results'/period/'untrained/ledger.json').read_text())
            by_id={x['round_id']:x for x in original_rows}
            old=replay(schedule,lambda r,c,q,l:(by_id[r['round_id']]['weights'],{'source':'동결된 원래 무학습 모델의 같은 시작 구간 행동'}))
            old['summary'].update(arm='original',period=period,seed=None)
            folder=HERE/'results'/period/'original'
            save_replay(folder,old);audit(folder)
            results.append(old['summary'])
            for arm in ['news_fixed','field_headers']:
                out=HERE/'results'/period/arm
                assert not (out/'summary.json').exists()
                def decide(r,cash,shares,ledger):
                    bundle=(corrected if arm=='news_fixed' else source)[r['round_id']]
                    state=account_state(bundle,cash,shares)
                    rt=routing_text(bundle,state)
                    if arm=='field_headers':
                        sample=model.rollout(rt,lambda route:field_action_text(bundle,state,route),group=1,greedy=True)
                    else:
                        sample=Policy.rollout(model,rt,lambda route:action_text(bundle,state,route),group=1,greedy=True)
                    route=sample['routes'][0];codes=sample['codes'][0]
                    evidence=list(bundle['evidence']['price'])
                    if route in (1,3):evidence+=bundle['evidence']['news']
                    if route in (2,3):evidence+=bundle['evidence']['fundamentals']
                    assert all(pd.Timestamp(e['available_at'])<pd.Timestamp(r['deadline']) for e in evidence)
                    text=sample['texts'][0]
                    detail={'route':route,'codes':codes,'evidence':evidence,'prompt':text,
                            'input_sha256':hashlib.sha256(text.encode()).hexdigest(),'arm':arm}
                    if (len(ledger)+1)%10==0:
                        print(json.dumps({'stage':'한 요소씩 수정 비교','period':period,'arm':arm,'completed':len(ledger)+1,'total':len(schedule)},ensure_ascii=False),flush=True)
                    return allocation(codes,bundle['valid']),detail
                result=replay(schedule,decide)
                result['summary'].update(arm=arm,period=period,seed=None)
                save_replay(out,result);audit(out)
                results.append(result['summary'])
                print(json.dumps(result['summary'],ensure_ascii=False),flush=True)
                save(HERE/'partial_results.json',{'status':'부분 완료','results':results,'elapsed_seconds':time.monotonic()-start})
        final={'status':'완료','results':results,'elapsed_seconds':time.monotonic()-start,
               'plan_sha256':sha(HERE/'plan.json'),'new_training_updates':0,'official_orders':0,
               'scope':'2024년 개발 세 구간 각 첫10거래일. 이미 노출된 개발 자료에서의 원인 확인이며 일반화 시험 아님'}
        save(HERE/'completed.json',final)
        print(json.dumps(final,ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
