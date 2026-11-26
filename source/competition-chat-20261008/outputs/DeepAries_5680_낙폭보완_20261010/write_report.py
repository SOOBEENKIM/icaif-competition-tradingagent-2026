"""Exact experiment evidence, explicit unmet requirements and trade attribution."""
from pathlib import Path
import json,csv,hashlib
import pandas as pd,numpy as np
ROOT=Path(__file__).resolve().parent

def main():
    result=json.loads((ROOT/'COMPARISON.json').read_text());verify=json.loads((ROOT/'VERIFICATION.json').read_text());assert verify['status']=='PASS'
    configs=json.loads((ROOT/'VARIANT_CONFIGS.json').read_text());assert len(result['comparisons'])==4*len(configs)
    attribution=json.loads((ROOT/'DRAWDOWN_ATTRIBUTION.json').read_text());symbols='AAPL MSFT NVDA INTC CRM JPM BAC GS V PYPL LLY JNJ UNH PFE TMO AMZN TSLA WMT NKE KO CAT GE BA XOM CVX GOOGL META DIS T NEE'.split()
    rows=[]
    for policy,data in attribution.items():
        for trade in data['trades']:
            for symbol,delta in trade['notional_delta'].items():
                if abs(delta)>1e-7:rows.append(dict(policy=policy,round_id=trade['round_id'],execution_kst=pd.Timestamp(trade['start']).tz_convert('Asia/Seoul').isoformat(),symbol=symbol,side='BUY' if delta>0 else 'SELL',notional_usd=abs(delta),target_weight=trade['stock_weights'][symbol],whole_round_fee=trade['fee'],inside_drawdown=trade['inside_drawdown'],source_status=trade['ensemble_status'],forecast=trade['forecast'][symbols.index(symbol)]))
    with (ROOT/'TRADE_DETAIL.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    primary=[x for x in result['comparisons'] if x['scenario']=='15_sessions_one_round_cancelled'];by={x['policy']:x for x in primary}
    review=['runtime_baseline','runtime_reference5680','runtime_tail50_sector0','runtime_tail100_sector0','runtime_h1_downside'];lines=[
      '5.680% 수익률 유지 + 기존 최대낙폭 이하: 거래 분석 및 추가 실험',
      '',
      '판정: 요청한 목표 미달. 합격 후보가 없어 본대회 ACTIVE_CANDIDATE.json을 변경하지 않았다.',
      f'이번 작업의 총 비교: 신규 {len(configs)-2}개 설정 + 보존한 기준 2개 = {len(configs)}개 × 4구간 = {len(result["comparisons"])}개 지표 행.',
      f'전체 목표 합격: {result["metric_qualified"]}; 15일 네 지표만 합격: {result["primary_qualified"]}. 실행 오류: {result["failed_variants"]}.',
      '',
      '판정 기준 (반올림값이 아닌 원본값으로 비교)',
      '15일: 수익률 >=5.68036420099507%; 최대낙폭 <=1.3041878727624422%; 샤프 >=7.7486008973157805; 회전율 <=0.9233445588129737%.',
      '다른 3구간: 기존 본대회 후보보다 수익률·샤프가 낮지 않고 낙폭·회전율이 높지 않아야 한다.',
      '각 구간에서 기존 본대회 후보 및 5.680% 후보 둘 중 더 좋은 지표를 동시에 요구하는 더 엄격한 비교도 COMPARISON.json에 별도로 기록했다.',
      '',
      '같은 15거래일 계좌/가격/비용 결과',
      '후보 | 수익률(%) | 최대낙폭(%) | 샤프 | 회전율(%) | 평균 주식노출(%)']
    for v in review:
        x=by[v];lines.append(f'{v} | {100*x["cumulative_return"]:.9f} | {100*x["maximum_drawdown"]:.9f} | {x["sharpe_ratio"]:.9f} | {100*x["turnover"]:.9f} | {100*x["average_stock_exposure"]:.6f}')
    lines += ['',
      '하방 위험 모듈 후보(강도0.5/1.0)는 수익률·샤프를 높이면서 5.680% 후보보다 낙폭도 낮췄다. 그러나 기존 1.304% 낙폭 상한과 회전율 상한은 통과하지 못했다.',
      '낙폭1.300% 후보는 수익률4.858%로 목표에 미달했다. 낙폭 감소만으로 성능 개선이라고 판정하지 않았다.',
      '새 예측 모듈의 높은 혼합 비중은 거래와 노출을 거의 없애기도 했다. 해당 결과도 탈락으로 기록했다.',
      '',
      '낙폭 확대 원인 — 5.680% 후보의 실제 체결별 분석']
    ref=attribution['runtime_ensemble05_agent']
    lines += [f'고점: {pd.Timestamp(ref["peak_time"]).tz_convert("America/New_York").isoformat()} / NAV {ref["peak_nav"]:,.6f} USD',f'저점: {pd.Timestamp(ref["trough_time"]).tz_convert("America/New_York").isoformat()} / NAV {ref["trough_nav"]:,.6f} USD',f'고점→저점 손실 {ref["drawdown_dollars"]:,.6f} USD; 최대낙폭 {ref["maximum_drawdown"]*100:.9f}%.']
    for s,pnl in ref['asset_pnl_peak_to_trough'].items():
        if abs(pnl)>1e-7:lines.append(f'  {s}: {pnl:,.6f} USD')
    lines += [f'  같은 구간 매매 수수료: -{ref["fees_peak_to_trough"]:,.6f} USD ({100*ref["fees_peak_to_trough"]/ref["drawdown_dollars"]:.3f}% 기여)',
      '9/17: NVDA30% 편입. 9/21: LLY30% 편입. 9/23 r3: MSFT30% 추가. 9/29: XOM 약5% 추가.',
      '9/23 r3는 직전30분 입력 불완전으로 LightGBM 앙상블 전체가 기본 DeepAries로 폴백했고, 이때 MSFT를 새로 편입했다.',
      '고점 이후 NVDA·LLY의 동반 하락이 주된 손실 원인이다. 하락 구간의 MSFT 추가 편입 손실과 비용도 낙폭에 기여했다.',
      '단, MSFT는 전체15일에서는 큰 이익에 기여했다. 해당 매수를 지우면 자동으로 좋은 전략이 되는 것이 아니다.',
      '새 하방 위험 강도1 후보는 MSFT를9/23 r2에 편입했다. 기존r3 편입보다 한 라운드 빠르며, 최대낙폭 구간 MSFT 손실이1,809.834→803.389 USD로 줄었다.',
      '그러나 새 후보도 같은 고점→저점에서 NVDA9,047.745+LLY5,973.774=15,021.520 USD의 손실을 냈다. MSFT 편입만 고쳐서1.304% 상한까지 충족하는 것은 이번 경로에서 부족했다.',
      '기존 본대회 후보의 최대낙폭 구간은 9/30~10/1로 서로 다르다. 두 최대낙폭 숫자의 차이를 동일 구간의 인과 효과라고 해석하지 않았다.',
      '거래와 각 가격 구간별 shares×가격변화−수수료를 실제 NAV 변화와 대조했다. 오차 <1e-6 USD.',
      '',
      '단계별 변경 및 학습',
      '1. 투자기간과 거래비용 정렬: 1/2/3/5일 계획, 첫 편입에만 긴 계획 적용, 매 라운드 재판단.',
      '2. 업종/종목 집중과 공분산: 공식 업종 기준 상한, 종목20/25/30% 상한, 최근20일 및 하방60일 위험 추정.',
      '3. 실제5일 예측: DeepAries5일 조건부 헤드 및 별도 LightGBM5일 모델. 하루 평균으로 환산하는 변형은 가정을 명시했다.',
      '4. 과거 통계 사전값 적응: 고정 사전값과 완료된 일봉의 최근 추세 차이로 적응 비중을 조정.',
      '5. 새 DeepAries 예측 모듈: 무작위 초기화한 동일 인코더, 다음1/5/20거래일 동일 :30 체결수익률로 학습. 별도 PPO 재학습은 수행하지 않았다.',
      '6. 에이전트 신규 편입 게이트: 관측된 계좌 낙폭 또는 불완전한 분봉 입력에서 신규 종목 편입만 연기. 특정 종목/날짜 예외 없음.',
      '7. 실제 LightGBM 하방 위험 모듈: 다음1거래일 절대 로그수익률의10% 분위수. 예측 하방 위험/기존 변동성 비율로 공분산을 상대 조정.',
      '8. 하방 위험 강도 및 업종 중복 상한 보완: 강도0.25/0.5/1/2/3, 업종40/50/55% 등. 주식 투자 한도 자체를 일괄 낮추지 않았다.',
      '',
      '모델 학습 데이터 시간 순서',
      '2021~2023 학습,2024 설정 선택,2025 회고적 확인, 선택을 고정한 뒤2021~2025 재학습.',
      '1/5/20일 타깃의 끝 날짜를 기준으로 분리하고 경계 너머 미래 라벨을 학습/선택에서 제외했다.',
      '새 인코더는2024/2025까지 학습한 기존 체크포인트로2024 선택을 하지 않았다. 새 무작위 초기화를 사용했다.',
      '2026년 평가 가격을 gradient 학습에 넣지 않았다. 다만2026년 비교를 보고 후보/에이전트 설정을 고쳤으므로 전체 과정은 이미 본 자료를 사용한 개발이다. 새로운 미관측 검증이 아니다.',
      '',
      '공통 평가 조건과 한계',
      '15일:9/17~10/7,104개 체결 구간. GS9/22 13:30ET 결측으로 해당 라운드를 모든 후보에서 취소했고 평가 시점에서도 공통 제외했다.',
      '따라서105개 라운드의 완전한 실제 대회 복제라고 주장하지 않는다. 결측을 다른 시각 가격으로 대체하지 않았다.',
      '다른 구간:9/23부터 새 계좌11일, 앞선 보유를 이어받은11일, 공식 Validation10/8~9 가격을 사용한14개 라운드 재생.',
      'Validation10/8 r2 입력이 없어 모든 후보에서 HOLD. 새 후보의 Validation 결과는 공식 체결 이력이 아니라 동일 공식 가격을 사용한 재생 실험이다.',
      '매수/매도 각각 실제 거래대금의0.1%, 비용 후 NAV를 풀어 보유 수량을 계산. 주식30개와 현금, 종목당30% 상한.',
      '제공 학습 가격의 조정 기준과2026 Twelve Data 비조정 가격의 차이, 주최 피드/경매 종가 일치, 당시 입력의 실제 공개 시각은 아직 완전히 확인되지 않았다.',
      '새 학습 모델의 예측 입력은 과거에 완료된20일 OHLCV와 메타데이터. 하방 LightGBM은 같은 과거 일봉 및 정해진30분 마감 이전 특징만 사용한다.',
      '이번에 LLM 프롬프트/호출을 변경하지 않았다. 새 LLM 요청0회, 공식 업로드0회. 기존LLM의 독립 수익 기여가 입증됐다고 주장하지 않는다.',
      '',
      '최종 검산',
      json.dumps(verify['checks'],ensure_ascii=False,indent=2),
      '',
      '보존 및 본대회 상태',
      '기존 본대회57파일 및 이전 앙상블440파일의 해시 동일. ACTIVE_CANDIDATE.json 해시 동일.',
      '기존 본대회 자동운영 경로는 보존했다. 새 후보는 ReplayAlignedSource를 사용하는 연구 코드다. 실시간 입력 어댑터·재시작 상태 저장·본대회dry-run을 검증한 제출 후보로 표기하지 않는다.',
      '합격 후보가 없으므로 최신 연구 후보를 본대회 명령어에 자동 연결하지 않았다.',
      '10/12 전에 수행한 것은 이번 오프라인 학습/4구간 재생/독립 검산이다. 목표 달성이나 새 후보의 live 운영 검증 완료를 주장하지 않는다.',
      '',
      '파일 경로',str(ROOT),
      'COMPARISON.csv / COMPARISON.json:모든 후보4구간 지표와 원본값 합격 조건',
      'TRADE_DETAIL.csv / DRAWDOWN_ATTRIBUTION.json:종목별 매수/매도·비중·예측값·손실 기여',
      'VERIFICATION.json:독립 검산 결과',
      'aligned_encoder.pt / ALIGNED_NEURAL_TRAINING.json:새 인코더 및 학습/선택/회고적 결과',
      'lightgbm_h35.joblib / TRAINING_H5_RESULTS.json:실제5일 LightGBM',
      'lightgbm_tail_h7.joblib / TAIL_RISK_TRAINING.json:실제1일 하방 위험 LightGBM',
      'candidate_policy.py / risk_allocator.py / VARIANT_CONFIGS.json:연구 에이전트·배분기·설정',
      'experiments/<scenario>/<variant>/:매 라운드 계좌·판단·지표 원본',
      'PRESERVATION_5680.json / BASELINE_PRESERVATION.json:원본 보존 해시',
      'SOURCE_MODEL_SHA256.json:이번 코드/모델 해시',
      '기존 본대회 실행순서: '+str(ROOT.parent/'본대회_10월12일_실행순서.txt'),
      '기존 활성 후보: '+str(ROOT.parent/'ACTIVE_CANDIDATE.json')]
    (ROOT/'검증결과_거래별분석.txt').write_text('\n'.join(lines)+'\n')
    digest={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.iterdir() if p.is_file() and p.suffix in ['.py','.pt','.joblib']}
    (ROOT/'SOURCE_MODEL_SHA256.json').write_text(json.dumps(digest,indent=2)+'\n')
    status=dict(objective_achieved=False,qualified=result['metric_qualified'],primary_qualified=result['primary_qualified'],new_variants=len(configs)-2,all_variants=len(configs),four_period_comparisons=len(result['comparisons']),best_return_candidate='runtime_tail100_sector0',balanced_research_candidate='runtime_tail50_sector0',original_production_preserved=True,original_5680_preserved=True,new_candidates_promoted=False,new_candidates_live_operating=False,official_uploads=0,new_llm_calls=0,verification='PASS',unmet=['15day_maximum_drawdown_ceiling','15day_turnover_non_worsening','all_other_period_metric_gates'])
    (ROOT/'FINAL_STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
    print(json.dumps(status),flush=True)

if __name__=='__main__':main()
