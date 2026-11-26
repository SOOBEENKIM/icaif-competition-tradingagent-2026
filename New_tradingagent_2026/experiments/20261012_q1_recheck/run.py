"""같은 2024년 1분기 전체에서 뉴스 수정과 최소 보유 기간을 분리 검증."""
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

HERE=Path(__file__).resolve().parent
PARENT=HERE.parent/'20261012_grpo_agent_v2'
sys.path.insert(0,str(PARENT))
from data_pipeline import replay,save_replay,save,sha
from policy import Policy,account_state,routing_text,action_text,allocation
from audit_results import audit


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='0'
    plan=json.loads((HERE/'plan.json').read_text())
    assert all(sha(p)==h for p,h in plan['frozen_sha256'].items())
    schedule=json.loads((PARENT/'schedules.json').read_text())['2024_Q1']
    source=json.loads((PARENT/'tool_bundles.json').read_text())
    corrected=json.loads((HERE/'corrected_bundles.json').read_text())
    assert len(schedule)==427
    assert not (HERE/'completed.json').exists()
    with (PARENT.parent/'physical_gpu_0.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        start=time.monotonic()
        old_dir=PARENT/'results/2024_Q1/untrained'
        rows={r['round_id']:r for r in json.loads((old_dir/'ledger.json').read_text())}
        original=replay(schedule,lambda r,c,q,l:(rows[r['round_id']]['weights'],{'source':'같은 시작 계좌에서 실행한 기존 무학습 agent의 동결 행동'}))
        old=json.loads((old_dir/'summary.json').read_text())
        for k in ['cumulative_return','sharpe_ratio','maximum_drawdown','turnover']:
            assert abs(original['summary'][k]-old[k])<1e-10
        original['summary'].update(arm='original',period='2024_Q1',model_calls=0,execution='기존 실제 판단의 동일 가격 회계 재실행')
        save_replay(HERE/'results/original',original);audit(HERE/'results/original')
        results=[original['summary']]
        model=Policy(trainable=False)
        for arm in plan['new_arms']:
            folder=HERE/'results'/arm
            assert not (folder/'summary.json').exists()
            gate={'next_allowed':0,'model_calls':0,'blocked':0,'noop':0}
            news_fix=arm in ('news_fixed','combined')
            hold_guard=arm in ('hold7','combined')
            def decide(r,cash,shares,ledger):
                i=len(ledger);bundle=(corrected if news_fix else source)[r['round_id']]
                if hold_guard and i<gate['next_allowed']:
                    gate['blocked']+=1
                    return None,{'reason':'훈련 보상과 동일한 7라운드 최소 보유','model_called':False,'next_allowed_index':gate['next_allowed']}
                state=account_state(bundle,cash,shares)
                sample=model.rollout(routing_text(bundle,state),lambda route:action_text(bundle,state,route),group=1,greedy=True)
                gate['model_calls']+=1
                route=sample['routes'][0];codes=sample['codes'][0]
                weights=allocation(codes,bundle['valid'])
                evidence=list(bundle['evidence']['price'])
                if route in (1,3):evidence+=bundle['evidence']['news']
                if route in (2,3):evidence+=bundle['evidence']['fundamentals']
                assert all(pd.Timestamp(e['available_at'])<pd.Timestamp(r['deadline']) for e in evidence)
                text=sample['texts'][0]
                detail={'route':route,'codes':codes,'prompt':text,'input_sha256':hashlib.sha256(text.encode()).hexdigest(),
                        'evidence':evidence,'model_called':True,'guard':'7라운드' if hold_guard else '없음'}
                if hold_guard and weights is not None:
                    observed=np.asarray(bundle['observed_prices'],float)
                    current_values=shares*observed
                    current_weights=current_values/(cash+current_values.sum())
                    # 현재 관측 가격만 사용. 미래 체결가격·수익으로 거래 여부를 결정하지 않습니다.
                    if np.max(np.abs(weights-current_weights))<=1e-10:
                        weights=None;detail['reason']='경제적 비중 변화 없는 목표';gate['noop']+=1
                    else:
                        gate['next_allowed']=i+plan['minimum_hold_rounds']
                        detail['next_allowed_index']=gate['next_allowed']
                if gate['model_calls']%20==0:
                    print(json.dumps({'stage':'1분기 전체 재평가','arm':arm,'round':i+1,'total':427,**gate},ensure_ascii=False),flush=True)
                return weights,detail
            result=replay(schedule,decide)
            result['summary'].update(arm=arm,period='2024_Q1',**gate)
            save_replay(folder,result);audit(folder)
            results.append(result['summary'])
            print(json.dumps(result['summary'],ensure_ascii=False),flush=True)
            save(HERE/'partial_results.json',{'status':'부분 완료','results':results,'elapsed_seconds':time.monotonic()-start})
        final={'status':'완료','results':results,'elapsed_seconds':time.monotonic()-start,'plan_sha256':sha(HERE/'plan.json'),
               'new_training_updates':0,'official_orders':0,'scope':'2024년1분기 전체427라운드의 개발 재실험. 수정 후 미학습 모델이며 훈련된 모델 결과가 아님'}
        save(HERE/'completed.json',final)
        print(json.dumps(final,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
