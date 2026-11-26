"""Summarize fixed actual-API comparisons, without selecting favorable metrics."""
import csv,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
LABELS={'runtime_baseline':'보존한 최신 DeepAries',
        'runtime_price_only_5bp':'가격 LLM 5bp','runtime_price_only_10bp':'가격 LLM 10bp','runtime_price_only_20bp':'가격 LLM 20bp',
        'runtime_news_5bp':'뉴스 LLM 5bp','runtime_news_10bp':'뉴스 LLM 10bp','runtime_news_20bp':'뉴스 LLM 20bp',
        'runtime_news_10bp_trust25':'뉴스 LLM 10bp + 비중 변경 제한',
        'cash':'현금 100%','equal31_buy_hold':'30종목·현금 동일비중 매수 후 보유',
        'diffolio_LW_RISK25':'Diffolio LW RISK25','training_prior_risk_1_budget95':'기존 통계전략'}
def main():
    result=json.loads((ROOT/'COMPARISON_ALL.json').read_text())
    audit=json.loads((ROOT/'BASELINE_HASH_AUDIT.json').read_text())
    calls=json.loads((ROOT/'llm_call_ledger.json').read_text())
    rows=result['comparisons']
    controls=[]
    for scenario in ['15_sessions_one_round_cancelled','complete_11_sessions','actual_validation_dates_replay']:
        for policy in ['cash','equal31_buy_hold','diffolio_LW_RISK25','training_prior_risk_1_budget95']:
            controls.append(json.loads((ROOT/'experiments'/scenario/policy/'summary.json').read_text()))
    all_rows=rows+controls
    fields=['scenario','policy','cumulative_return','sharpe_ratio','maximum_drawdown','turnover','total_fees','trade_rounds']
    with (ROOT/'ALL_STRATEGIES_COMPARISON.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(all_rows)
    lines=['매 라운드 가격·뉴스 LLM 후보: 실제 호출 및 동일 조건 비교 결과','',
      '결론: '+('숫자 조건을 통과한 후보: '+', '.join(result['metric_qualified_candidates']) if result['metric_qualified_candidates'] else '모든 구간에서 네 지표를 동시에 유지·개선한 LLM 후보는 없다.'),
      '기존 최신 후보를 유지한다. 이 실험 후보의 대회 제출은 0회이며 ACTIVE_CANDIDATE.json은 바꾸지 않았다.',
      '과거 뉴스 원본 버전은 미검증이므로 숫자 조건을 통과하더라도 본대회 우월성을 확정하지 않는다.','',
      '1. 실제 수행 범위',
      f"117라운드 × 가격만/가격+뉴스 두 조건. 외부 요청 예약 {len(calls['calls'])}회, 완료 응답 {result['actual_successful_LLM_responses']+result['actual_fallback_responses']}개.",
      'Camelhub Gemini 2.5 Flash, temperature=0, 최대 출력 6000토큰. 같은 입력에 성과를 보고 재호출하지 않았다.',
      '승인한 234개 고정 입력 이외의 후속 라이브 LLM 요청은 실행하지 않았다.',
      '형식 통과와 실제 신호 적용을 분리한 집계:']
    for mode,d in result['LLM_coverage_by_mode'].items():
        lines.append(f"  {mode}: 응답 {d['responses']}, 형식 통과 {d['format_accepted']}, 실패 대체 {d['fallbacks']}, 비중 보정 가능한 응답 {d['responses_with_active_adjustment']}, 적용 가능 종목 의견 {d['active_asset_opinions']}, 근거 부족으로 중립화한 종목 의견 {d['neutralized_unsupported_assets']}")
    lines+=['처음 26회 파일럿의 원본 미저장 실패 24개는 재표본하지 않고 기존 판단 유지로 남겼다.',
      '추가 4개 저장 원본은 근거 검사를 고쳐 새 API 요청 없이 재처리했다. 이후 동일 검사로 나머지 204회를 실행했다.',
      '가격 ID가 원문 thesis에 실제 존재할 때만 구조를 복구한다. 없는 뉴스 근거는 만들어 넣지 않는다.','',
      '2. 동일 조건 결과: 수익률%, Sharpe, 최대낙폭%, 평균 회전율%, 수수료USD, 거래라운드 수',
      '회전율은 공식 kit의 결정 구간별 정의이다. 일간/연간 회전율로 임의 변환하지 않았다.']
    for scenario in ['15_sessions_one_round_cancelled','complete_11_sessions','carried_account_11_sessions','actual_validation_dates_replay']:
        lines+=['',scenario]
        for d in all_rows:
            if d['scenario']!=scenario:continue
            lines.append(f"  {LABELS[d['policy']]}: {100*d['cumulative_return']:.6f} | {d['sharpe_ratio']:.6f} | {100*d['maximum_drawdown']:.6f} | {100*d['turnover']:.6f} | {d['total_fees']:.4f} | {d['trade_rounds']}")
    lines+=['','3. 지표 통과 여부와 원인 추적']
    for policy in LABELS:
        if not policy.startswith('runtime_') or policy=='runtime_baseline':continue
        candidate=[d for d in rows if d['policy']==policy]
        failed=[d['scenario']+': '+','.join(k for k,p in d['metric_gates'].items() if not p) for d in candidate if not d['all_four_non_worsening']]
        lines.append('  '+LABELS[policy]+': '+('; '.join(failed) if failed else '악화 지표 없음; 엄격한 개선 여부는 COMPARISON_ALL.json 확인'))
    full={d['policy']:d for d in rows if d['scenario']=='15_sessions_one_round_cancelled'}
    base,news=full['runtime_baseline'],full['runtime_news_10bp']
    lines+=['',f"15일 뉴스 10bp는 수익률을 {base['cumulative_return']*100:.6f}%에서 {news['cumulative_return']*100:.6f}%로 올렸지만, 최대낙폭은 {base['maximum_drawdown']*100:.6f}%에서 {news['maximum_drawdown']*100:.6f}%로 커졌다.",
      f"평균 주식 노출도 {base['average_stock_exposure']*100:.6f}%에서 {news['average_stock_exposure']*100:.6f}%로 늘었다. 이 후보의 수익 개선을 단순한 보수적 노출 축소로 설명할 수는 없다.",
      '5bp 뉴스는 전체 15일의 거래·비중이 기존 모델과 같았다. 더 강한 10/20bp는 배분을 바꾸었지만 모든 구간의 지표를 동시에 개선하지 못했다.',
      '핵심 한계는 정성 의견을 수익 예측값으로 바꾸는 고정 매핑이 통계적으로 보정되지 않았다는 점과, 출력의 근거 누락이 많다는 점이다. 이 자료의 점수가 높아지도록 강도나 프롬프트를 다시 선택하지 않았다.']
    lines+=['','4. 정확히 수정한 부분',
      '모델 학습 가중치를 새로 학습한 것이 아니다. 기존 기대수익·공분산·비용 배분 경로를 보존하고 실제 LLM 의견을 기대수익 보정으로 연결했다.',
      'round_llm.py: 매 라운드 완료 가격 특징·최대 24개 공개 뉴스 제목 → 종목별 방향·확신·새로움·이미 반영 정도·근거·반론.',
      'round_news_agent.py: 고정 5/10/20bp × 방향 × 확신 × 새로움 × (1-반영 정도)를 기대수익에 더하고 같은 비용·상한·현금 제약으로 배분한다.',
      '이는 보정된 수익 예측값이 아니라 정성 의견의 고정 매핑이다. 시장 노출 감소를 성능 개선으로 대신 주장하지 않는다.',
      '파일럿에서 작은 의견이 큰 비중 변경으로 이어질 수 있어 10bp 후보에 총 L1 비중 변경 0.025 상한을 추가했다. 전체 결과 전 추가했지만 파일럿 후 설계이므로 완전한 사전 등록 실험은 아니다.',
      'official_runner.py: 일일 응답 재사용 대신 라운드별 새 뉴스 수집·입력 해시·응답 캐시, 마감 시간 점검, 실패 시 기존 판단, 제출 차단을 구현했다.',
      'LLM은 매 라운드 최신 정보를 재평가하되 의견의 예측 기간은 다음 거래일이다. 1시간 수익률 예측으로 학습·보정한 모델이라고 주장하지 않는다.',
      '근거 없는 의견·오래된 입력·호출 실패는 기존 판단으로 돌아간다. 대회 제출을 위한 추가 운영 승인은 이 실험 승인과 별개다.','',
      '5. 평가 범위와 한계',
      '15일: 2026-09-17~10-07. GS 09-22 13:30 체결가 결측 라운드 한 개는 모든 정책에서 동일 제외. 결측 없는 15일 대회 재현이라고 부르지 않는다.',
      '11일 현금 시작: 09-23~10-07을 새 현금 계좌로 시작. 이어받은 11일: 전체 15일 계좌를 유지한 같은 부분 구간. 두 결과를 혼동하지 않는다.',
      '사전검증 재연: 10-08~09. r2 관측 부재는 모든 정책 HOLD. 체결·수익 끝점은 공식 가격, 10-08 낙폭용 종가는 Twelve Data이며 주최 일치 미검증.',
      'Diffolio 거시 입력 일부는 2025년 자료 연장이다. 동일한 최신 거시 입력을 모두 재현했다고 주장하지 않는다.',
      '뉴스는 현재 조회한 Google News 공개 RSS 제목이다. 발행 시각을 과거 가용성 대용으로 사용했지만 당시 원본 제목 버전·실제 배포 시각 미검증이다.',
      '뉴스 제목 표본은 전체 기사·전체 뉴스가 아니다. 본문을 읽은 이벤트 분석이나 완전한 사실 검증으로 표현하지 않는다.',
      '계좌·보유량·팀 정보·평가용 미래 가격을 LLM에 전송하지 않았다. 알려진 회사명을 마스킹해도 익명성이 수학적으로 보장되는 것은 아니다.',
      '이 기간은 반복적으로 본 개발 자료다. 추가 선택에 따른 과적합 가능성이 있고 새로운 미관측 검증으로 부르지 않는다.',
      '네 지표의 동시 개선 및 실제 대회 상대 순위 상승을 보장할 수 없다.','',
      '6. 검증과 보관',
      '뉴스 시각·근거 ID·중복/잘못된 종목·숫자 유효성·입력 해시·무효 의견 대체·HTTP 실패·실제 API 응답 비중 변경 제한 관련 16개 테스트 통과.',
      '기존 후보 재연의 세 구간 네 지표가 보존 버전과 일치. 보호한 런타임·컨텍스트 파일 57개 해시 변경 0개.',
      'ACTIVE_CANDIDATE.json 변경 없음: '+str(audit['active_candidate_unchanged']),
      '정확한 프롬프트·입력: LLM_TRANSMISSION_SPEC.json 및 inputs/',
      '실제 응답과 실패: actual_llm_outputs/ 및 llm_call_ledger.json',
      '모든 정책 비교: ALL_STRATEGIES_COMPARISON.csv',
      '구간별 원시 판단·비중·수수료·NAV: experiments/<구간>/<정책>/ledger.json (사전검증 재연에는 수량도 기록)',
      '지표 및 통과 판정: COMPARISON_ALL.json',
      '15일 판단·목표 비중 차이: TRADE_DIFFERENCES.json',
      '보존 확인: BASELINE_HASH_AUDIT.json',
      '실험 런타임: '+str(ROOT/'runtime'),
      '보존한 제출 후보: '+str(ROOT.parent/'DeepAries_전구간_낙폭개선_20261010/runtime'),
      '공식 외부 데이터·LLM 규칙: https://raw.githubusercontent.com/DeepIntoStreams/2026ICAIF_Trading_Agent_Competition/main/starter-kit/docs/llm_and_external_data.md']
    (ROOT/'최종_실험결과_및_채택판정.txt').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(report=str(ROOT/'최종_실험결과_및_채택판정.txt'),all_strategy_rows=len(all_rows),qualified=result['metric_qualified_candidates'],official_uploads=0),ensure_ascii=False))
if __name__=='__main__':main()
