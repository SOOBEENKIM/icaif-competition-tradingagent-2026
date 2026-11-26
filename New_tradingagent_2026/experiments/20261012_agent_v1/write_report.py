"""성공·실패와 모든 비교 조건을 실제 결과에서 보고서로 만듭니다."""
import csv
import json
from collections import Counter
import numpy as np
from experiment_core import *

LABELS = {'legacy_candidate':'기존 보존 후보', 'A':'A: 고정 프롬프트', 'C':'C: 프롬프트 갱신',
          'B_seed17':'B: LoRA 학습 시드 17', 'B_seed29':'B: LoRA 학습 시드 29', 'B_seed43':'B: LoRA 학습 시드 43',
          'cash':'현금 유지', 'equal_buy_hold':'균등 95% 최초 배분·보유', 'momentum_buy_hold':'모멘텀 상위 10종목 최초 배분·보유'}

def main():
    audit = json.loads((HERE/'audit_summary.json').read_text())
    assert audit['status']=='통과'
    rows, diagnostics = [], {}
    for period in ['development_2024','legacy_2026']:
        arms = ['cash','equal_buy_hold','momentum_buy_hold','A','B_seed17','B_seed29','B_seed43','C']
        if period=='legacy_2026':
            arms.insert(0,'legacy_candidate')
        for arm in arms:
            folder=HERE/'results'/period/arm
            value=json.loads((folder/'summary.json').read_text())
            assert json.loads((folder/'audit.json').read_text())['status']=='통과'
            rows.append({'period':period,'condition':arm,**value})
            ledger=json.loads((folder/'ledger.json').read_text())
            actions=Counter(str(x['detail'].get('selected_action')) for x in ledger if 'selected_action' in x['detail'])
            routes=Counter(str(x['detail'].get('route')) for x in ledger if 'route' in x['detail'])
            counts=Counter(v['kind'] for x in ledger for v in x.get('detail',{}).get('evidence',[]))
            diagnostics[f'{period}/{arm}']={'actions':dict(actions),'routes':dict(routes),'evidence_rows':dict(counts),
                  'mean_decision_seconds':float(np.mean([x['detail'].get('elapsed_seconds',0) for x in ledger])),
                  'average_stock_exposure':float(np.mean([1-x['cash']/(x['nav_before']-x['fee']) for x in ledger]))}
    compare=[x for x in rows if x['period']=='legacy_2026']
    old=next(x for x in compare if x['condition']=='legacy_candidate')
    decisions={}
    for x in compare:
        if x['condition'] in ['A','C','B_seed17','B_seed29','B_seed43']:
            gates={k:(x[k]>=old[k]-1e-10 if i<2 else x[k]<=old[k]+1e-10) for i,k in enumerate(METRICS)}
            decisions[x['condition']]={'four_metric_non_worsening':all(gates.values()),'metric_gates':gates,
                'delta_to_legacy':{k:x[k]-old[k] for k in METRICS}}
    means={period:{k:float(np.mean([x[k] for x in rows if x['period']==period and x['condition'].startswith('B_seed')]))
                   for k in METRICS} for period in ['development_2024','legacy_2026']}
    equal_actions={}
    rewrite_details={}
    for period in ['development_2024','legacy_2026']:
        a=json.loads((HERE/'results'/period/'A/ledger.json').read_text())
        c=json.loads((HERE/'results'/period/'C/ledger.json').read_text())
        equal_actions[period]={'same_action_rounds':sum(x['detail']['selected_action']==y['detail']['selected_action'] for x,y in zip(a,c)),
                               'total_rounds':len(a)}
        updates=json.loads((HERE/'results'/period/'C/policy_updates.json').read_text())
        rewrite_details[period]={'rewrite_calls':len(updates),'actual_text_changes':sum(x['before']!=x['after'] for x in updates)}
    result={'status':'첫 유한 비교 완료','rows':rows,'B_seed_means':means,'comparison_to_legacy':decisions,
            'prompt_update_action_comparison':equal_actions,'policy_rewrite_observations':rewrite_details,'diagnostics':diagnostics,
            'candidate_replaced':False,'official_rank':None,'official_orders':0,'paid_api_cost_krw':0,
            'conclusion':'기존 대비 네 지표 모두 유지·개선한 조건 있음' if any(x['four_metric_non_worsening'] for x in decisions.values()) else '기존 대비 네 지표 종합 개선을 확인하지 못함'}
    save(HERE/'comparison.json',result)
    fields=['period','condition']+METRICS+['total_fees','trade_rounds','completed_periods']
    with (HERE/'comparison.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
    lines=['새 논문 기반 대회 적응 agent — 실제 실행 결과','',result['conclusion'],
       '기존 후보는 보존했다. 아래 수치는 개발 구간의 모의 성능이며 공식 대회 점수·순위가 아니다.','',
       '1. 실행한 구성',
       'Qwen3-4B 공개 모델을 BF16으로 로컬 실행했다. 유료 API는 사용하지 않았다.',
       '단일 LLM이 가격/뉴스/재무 도구 묶음 하나를 선택하고, 시점 제한 조회 결과와 자기 보유 상태를 보고 6개 배분 후보 중 하나를 선택한다.',
       '행동 번호를 유효 토큰으로 제한해 출력한다. 자유로운 30개 비중 생성이나 긴 ReAct 추론을 재현한 것은 아니다.',
       'A: 고정 프롬프트와 동결 가중치. B: 같은 백본의 배분 선택만 LoRA 강화학습, 도구 선택은 동결. C: 동결 가중치에서 5거래일마다 종료된 과거 피드백으로 프롬프트 갱신.',
       'AlphaQuanter의 단일 agent·도구 조회·수익 피드백 학습과 EvolveTrade의 정책 문장 갱신을 차용했다. AlphaQuanter 전체 GRPO 재현은 아니다.',
       'B는 6개 이산 행동의 비용·낙폭 조정 보상을 표준화한 뒤 정책 기대 보상을 최대화하는 작은 적응 실험이다.',
       '학습 보상의 낙폭은 7개 후속 체결 경계에서 계산한 대용값이다. 평가 낙폭은 별도로 일별 종가까지 포함한다.',
       '2021~2023년 월 2개 관측 72개 중 기업행동 경계를 넘은 GE 관련 1개를 제외하고 71개 관측을 사용했다. 1epoch, 71step, 시드 17/29/43, LoRA 학습 파라미터 2,949,120개.',
       '전체 3년의 연속 계좌 학습이나 충분한 학습 규모를 완료했다는 뜻이 아니다. 데이터 전체와 도구가 준비된 것과 실제 학습에 소비한 양은 구분한다.','',
       '2. 기존과 동일한 조건 비교 — 2026-09-17~10-07',
       '104라운드, 최초 현금 100만 USD, 동일한 보존 1분 시가·일별 종가·취소 라운드, 매수+매도 0.1% 비용. Sharpe 연율화 sqrt1764, 일별 종가 포함 MDD, 초기 매수 포함 평균 라운드 회전율.',
       '조건 | 수익률(%) | Sharpe | MDD(%) | 평균 라운드 회전율(%) | 수수료(USD)']
    for x in compare:
        lines.append(f"{LABELS[x['condition']]} | {x['cumulative_return']*100:.6f} | {x['sharpe_ratio']:.6f} | {x['maximum_drawdown']*100:.6f} | {x['turnover']*100:.6f} | {x['total_fees']:.2f}")
    m=means['legacy_2026']
    lines += [f"B 세 시드 지표 평균(앙상블 아님) | {m['cumulative_return']*100:.6f} | {m['sharpe_ratio']:.6f} | {m['maximum_drawdown']*100:.6f} | {m['turnover']*100:.6f}",'',
       '3. 별도 개발 진단 — 2024-09-17~10-07, 105라운드',
       '조건 | 수익률(%) | Sharpe | MDD(%) | 평균 라운드 회전율(%)']
    for x in rows:
        if x['period']=='development_2024':
            lines.append(f"{LABELS[x['condition']]} | {x['cumulative_return']*100:.6f} | {x['sharpe_ratio']:.6f} | {x['maximum_drawdown']*100:.6f} | {x['turnover']*100:.6f}")
    lines += ['', '4. 실제 agent 행동과 입력 사용']
    for name,v in diagnostics.items():
        if v['actions']:
            lines.append(name+': '+json.dumps(v,ensure_ascii=False))
    lines += ['행동 번호: '+json.dumps(dict(enumerate(ACTION_NAMES)),ensure_ascii=False),
       '도구 번호: '+json.dumps(dict(enumerate(TOOL_NAMES)),ensure_ascii=False),
       '프롬프트 갱신 전후 같은 행동을 선택한 라운드: '+json.dumps(equal_actions,ensure_ascii=False),
       '갱신 호출과 실제 문장 변경을 구분한 검사: '+json.dumps(rewrite_details,ensure_ascii=False),
       '원래 summary.json의 prompt_updates는 갱신 호출 횟수다. 실제 정책 문장 변경 횟수는 위 actual_text_changes를 따른다.',
       '이번 C는 매번 이전과 동일한 정책 문장을 반환했다. 따라서 정책 변화 효과를 검증한 것으로 해석할 수 없으며 EvolveTrade 방식 자체가 효과 없다는 결론도 낼 수 없다.',
       'B는 두 평가 구간의 모든 라운드에서 행동 4(주식 40% 균등 배분)를 선택했다. 학습 전 대비 비용은 줄었지만, 시점별 판단이나 종목 선택 능력의 개선은 확인되지 않았다.',
       '도구가 제공된다는 사실과 실제로 선택되어 성과에 기여했다는 사실은 다르다. 뉴스 조회 선택이 0회이면 뉴스 활용 성과를 주장하지 않는다.', '',
       '5. 검증과 해석 범위',
       '네 RTX 3090에서 실제 행렬곱·역전파 통과. torch 2.7.1+cu126, transformers 4.51.3, peft 0.15.2. 새 가상환경의 의존성 검사 통과.',
       '기존 후보의 저장 행동을 재실행해 기존 네 지표와 1e-8 이내 일치를 확인했다.',
       f"별도 수식 계좌·수수료·비중·지표·시각 검산 {len(audit['results'])}개 평가 통과, 보존 파일 {audit['preserved_files']}개 해시 일치.",
       '검산은 동일 주 agent가 작성한 별도 계산이다. 독립 하위 agent 검토를 수행한 것으로 표시하지 않는다.',
       '2025년 닫힌 진단 구간은 평가하지 않았다. 2026 비교는 이미 노출된 개발 구간이며 결과로 재튜닝하거나 좋은 시드만 고르지 않았다.',
       '2024는 15거래일 진단일 뿐 연간 성능 증거가 아니다. 최신 LLM의 사전학습에서 과거 시장 정보에 노출됐을 가능성이 있다.',
       '시점 검사를 통과했으나 모든 뉴스 원문의 과거 불변성·실제 수신 시각과 외부 가격의 주최 원장 일치를 인증한 것은 아니다.',
       '2021~2023 학습 및 2024 진단에는 새 전처리의 Twelve Data 30분 자료를 사용했다. 공식 원본 archive는 보존했으며 이번 학습에 사용한 것으로 바꾸어 표기하지 않는다.',
       '경쟁자 데이터가 없어 공식 순위는 계산할 수 없다. 네 지표 각각의 변화와 상충 관계만 판단한다.', '',
       '6. 차용 범위와 공식 출처',
       'https://github.com/horizon-llm/AlphaQuanter',
       'https://arxiv.org/html/2609.17632v1',
       'https://huggingface.co/Qwen/Qwen3-4B',
       'https://github.com/DeepIntoStreams/2026ICAIF_Trading_Agent_Competition/blob/main/starter-kit/docs/evaluation.md',
       'https://github.com/DeepIntoStreams/2026ICAIF_Trading_Agent_Competition/blob/main/starter-kit/docs/llm_and_external_data.md', '',
       '재현 파일: 같은 폴더의 preregistration.json, data_eligibility_amendment.json, comparison_freeze.json, 모델·학습 로그, results의 ledger/metrics_input/audit, requirements-agent.lock.txt.',
       '기존 자동 연구 서비스·후보 교체·공식 제출은 이번 실행에 포함하지 않았다.']
    (ROOT/'reports/FIRST_AGENT_EXPERIMENT_KO.txt').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'conclusion':result['conclusion'],'legacy_comparisons':decisions,'B_seed_means':means},ensure_ascii=False,indent=2))

if __name__=='__main__':
    main()
