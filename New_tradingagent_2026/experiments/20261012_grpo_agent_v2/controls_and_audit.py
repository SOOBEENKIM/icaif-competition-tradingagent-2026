"""대조군 생성과 저장된 실제 원장의 별도 수식 검산. 새 학습은 실행하지 않습니다."""
import argparse
import json
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
from data_pipeline import *
from policy import allocation
from audit_results import audit as audit_account

def controls():
    schedules=json.loads((HERE/'schedules.json').read_text())
    bundles=json.loads((HERE/'tool_bundles.json').read_text())
    for period,schedule in schedules.items():
        b=bundles[schedule[0]['round_id']];valid=np.array(b['valid'])
        equal=np.where(valid,.95/30,0.)
        order=np.argsort(np.where(valid,b['momentum5'],-np.inf),kind='stable')[-10:]
        momentum=np.zeros(30);momentum[order]=np.where(valid[order],.095,0.)
        for name,target in [('cash',None),('equal_buy_hold',equal),('momentum_buy_hold',momentum)]:
            folder=HERE/'results'/period/name
            if (folder/'summary.json').exists():continue
            result=replay(schedule,lambda r,c,q,ledger:(target if not ledger else None,{'baseline':name}))
            result['summary'].update({'arm':name,'period':period})
            save_replay(folder,result)
    # 기존 후보는 보존된 의사결정 원장을 같은104라운드 가격으로 다시 회계 처리합니다.
    folder=HERE/'results/legacy_2026/legacy_candidate'
    if not (folder/'summary.json').exists():
        source=V1/'results/legacy_2026/legacy_candidate'
        old={x['round_id']:x for x in json.loads((source/'ledger.json').read_text())}
        result=replay(schedules['legacy_2026'],lambda r,c,q,ledger:(old[r['round_id']]['weights'],{'source':'보존된 기존 후보 의사결정 원장'}))
        expected=json.loads((source/'summary.json').read_text())
        assert all(abs(result['summary'][k]-expected[k])<1e-9 for k in METRICS)
        result['summary'].update({'arm':'legacy_candidate','period':'legacy_2026','source':str(source),
                                 'execution':'보존된 기존 후보 행동의 동일가격 회계 재실행; 새 신경망 추론 아님'})
        save_replay(folder,result)
    print('단순 대조군 15개와 기존 후보 동일조건 회계 재실행 완료',flush=True)

def audit_one(folder,schedules,bundles):
    result=audit_account(folder)
    summary=json.loads((folder/'summary.json').read_text())
    rows=json.loads((folder/'ledger.json').read_text())
    payload=json.loads((folder/'metrics_input.json').read_text())
    schedule=schedules[summary['period']]
    assert len(rows)==len(schedule)
    points={schedule[0]['execution_time']:1e6};checks=0
    for i,(x,r) in enumerate(zip(rows,schedule)):
        assert x['round_id']==r['round_id'] and x['deadline']==r['deadline']
        assert np.array_equal(x['prices'],r['prices'])
        q=np.array(x['shares']);c=x['cash']
        last=i==len(rows)-1
        endpoint=np.array(r['close_prices'] if last else schedule[i+1]['prices'])
        endpoint_time=r['close_time'] if last else schedule[i+1]['execution_time']
        assert np.array_equal(x['endpoint_prices'],endpoint)
        points[endpoint_time]=float(c+q@endpoint)
        if last or schedule[i+1]['session']!=r['session']:
            points[r['close_time']]=float(c+q@np.array(r['close_prices']))
        detail=x['detail']
        if 'codes' in detail:
            target=allocation(detail['codes'],bundles[r['round_id']]['valid'])
            assert (target is None)==(x['weights'] is None)
            if target is not None:assert np.allclose(target,x['weights'],rtol=0,atol=1e-12)
            assert detail['route'] in (0,1,2,3)
        checks+=4
    expected=[{'as_of':t,'nav':v} for t,v in sorted(points.items())]
    assert len(expected)==len(payload['valuation_points'])
    for a,b in zip(expected,payload['valuation_points']):
        assert pd.Timestamp(a['as_of'])==pd.Timestamp(b['as_of'])
        assert abs(a['nav']-b['nav'])<1e-6;checks+=1
    result['additional_schedule_valuation_checks']=checks
    result['route_counts']=dict(Counter(str(x['detail'].get('route','대조군')) for x in rows))
    result['unique_action_codes']=len({tuple(x['detail']['codes']) for x in rows if 'codes' in x['detail']})
    result['mean_post_trade_equity_exposure']=float(np.mean([np.array(x['shares'])@np.array(x['prices'])/(x['cash']+np.array(x['shares'])@np.array(x['prices'])) for x in rows]))
    result['selected_news_rounds']=sum(x['detail'].get('route') in (1,3) for x in rows)
    result['selected_news_with_observed_records']=sum(x['detail'].get('route') in (1,3) and bool(bundles[x['round_id']]['evidence']['news']) for x in rows)
    save(folder/'audit.json',result)
    return result

def independent_reward(example,bundle,cash,shares,codes):
    w=allocation(codes,bundle['valid']);px=np.array(example['round']['prices']);before=cash+shares@px
    gross=0.
    if w is not None:
        # 원래 이분법과 다른 고정점 반복으로 비용 차감 NAV를 구합니다.
        post=before
        for _ in range(20):post=before-.001*np.abs(w*post-shares*px).sum()
        q=w*post/px;gross=np.abs((q-shares)*px).sum();c=cash-(q-shares)@px-.001*gross
    else:c,q=cash,shares
    point_rows=[(example['round']['execution_time'],float(before))]
    point_rows.extend((f['execution_time'],float(c+q@np.array(f['prices']))) for f in example['future'])
    point_rows.extend((f['time'],float(c+q@np.array(f['prices']))) for f in example['closes'])
    series=pd.Series(dict(point_rows)).sort_index()
    dd=(1-series/series.cummax()).max()
    return float(np.log(series.iloc[-1]/before)-.5*dd-.0005*gross/before)

def audit_training(require_complete):
    examples={x['round']['round_id']:x for x in json.loads((HERE/'training_examples.json').read_text())}
    bundles=json.loads((HERE/'tool_bundles.json').read_text());out={}
    for seed in (17,29,43):
        folder=HERE/'models'/f'seed{seed}';path=folder/'history.jsonl'
        if not path.exists():
            if require_complete:raise ValueError('학습 원장 없음')
            continue
        rows=[json.loads(line) for line in path.read_text().splitlines()]
        if require_complete:
            assert (folder/'training_complete.json').exists()
            assert len(rows)==686 and len({r['round_id'] for r in rows})==686
            complete=json.loads((folder/'training_complete.json').read_text())
            assert complete['final_adapter_sha256']==sha(folder/'epoch1/adapter_model.safetensors')
        assert all(np.isfinite(r['gradient_norm']) and r['training_path_recompute_error']<=1e-4 for r in rows)
        reward_errors=[]
        for path in folder.glob('trajectory_step*.json'):
            sample=json.loads(path.read_text());ex=examples[sample['round_id']];b=bundles[sample['round_id']]
            c,q=initial_account(b,ex['initial_state'])
            for codes,value in zip(sample['rollout']['codes'],sample['rewards']):
                reward_errors.append(abs(independent_reward(ex,b,c,q,codes)-value))
        assert not reward_errors or max(reward_errors)<1e-10
        out[str(seed)]={'status':'완료 검산' if require_complete else '진행 중 표본 검산','updates':len(rows),
          'nonzero_route_gradient_updates':sum(r['route_gradient_norm']>1e-8 for r in rows),
          'nonzero_reward_variation_updates':sum(r['reward_std']>1e-8 for r in rows),
          'sampled_route_counts':dict(Counter(str(v) for r in rows for v in r['selected_routes'])),
          'maximum_training_recompute_error':max(r['training_path_recompute_error'] for r in rows),
          'reward_recalculation_checks':len(reward_errors),'maximum_reward_error':max(reward_errors,default=None),
          'mean_importance_correction_clipped_fraction':float(np.mean([r['importance_correction_clipped_fraction'] for r in rows])),
          'mean_kl_last_50_updates':float(np.mean([r['mean_action_kl'] for r in rows[-50:]])),
          'history_sha256':sha(folder/'history.jsonl') if require_complete else None}
    return out

def audit_all(require_complete=False):
    schedules=json.loads((HERE/'schedules.json').read_text());bundles=json.loads((HERE/'tool_bundles.json').read_text())
    results={}
    for path in sorted((HERE/'results').glob('*/*/summary.json')):
        results[str(path.parent.relative_to(HERE))]=audit_one(path.parent,schedules,bundles)
    if require_complete:assert len(results)==36,len(results)
    protected=json.loads((V1/'preservation_before.json').read_text())
    assert all(sha(p)==h for p,h in protected.items())
    contract=json.loads((HERE/'preregistration.json').read_text())
    assert all(sha(p)==h for p,h in contract['frozen_sha256'].items())
    result={'status':'완료 검산' if require_complete else '부분 산출물 검산','evaluations':results,'training':audit_training(require_complete),
            'preserved_original_files':len(protected),'preregistration_sha256':sha(HERE/'preregistration.json'),
            'paid_api_calls':0,'official_orders':0,'reviewer':'주 agent의 별도 수식 검산; 독립 하위 agent 검토는 아님'}
    save(HERE/('final_audit.json' if require_complete else 'partial_audit.json'),result)
    print(json.dumps({'status':result['status'],'evaluations':len(results),'training':result['training']},ensure_ascii=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['controls','partial-audit','final-audit']);a=p.parse_args()
    if a.mode=='controls':controls()
    else:audit_all(a.mode=='final-audit')
