"""Create a reviewable release; never connect or submit to any external service."""
from pathlib import Path
import json,hashlib,sys,datetime,shutil
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT),str(ROOT/'runtime/agent')]
from live_adapter import LiveAgent,promotion_gate

def read(name):return json.loads((ROOT/name).read_text())
def write(name,value):(ROOT/name).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    candidate='runtime_partial_add50_conviction_reserve2'
    comparison=read('COMPARISON.json');contract=read('EXPERIMENT_CONTRACT.json')
    assert candidate in comparison['metric_qualified'] and not comparison['failed_variants']
    checks=['EXPERIMENT_VERIFICATION.json','LIVE_ADAPTER_VERIFICATION.json','SERVER_DRY_RUN_VERIFICATION.json','PARTIAL_PIPELINE_VERIFICATION.json','runtime/stage6_offline_tests.json']
    for file in checks:assert read(file)['status']=='PASS',file
    agent=LiveAgent(candidate);identity=agent.policy.artifact_identity()
    server=read('SERVER_DRY_RUN_VERIFICATION.json')
    assert identity==server['artifact_identity'] and server['real_uploads']==0 and server['llm_calls']==0
    rows=[r for r in comparison['comparisons'] if r['policy']==candidate]
    assert len(rows)==4 and all(r['all_four_non_worsening'] for r in rows)
    primary=next(r for r in rows if r['scenario']=='15_sessions_one_round_cancelled')
    assert primary['cumulative_return']>=contract['primary_return_floor']
    assert primary['maximum_drawdown']<=contract['maximum_drawdown_ceiling']
    assert primary['turnover']<=contract['primary_turnover_ceiling']
    now=datetime.datetime.now(datetime.timezone.utc).isoformat()
    cert=dict(status='QUALIFIED_READY_NOT_STARTED',candidate=candidate,artifact_identity=identity,created_at_utc=now,replay_verified=True,live_adapter_parity=True,restart_verified=True,all_105_windows_verified=True,read_only_server_dry_run_verified=True,production_started=False,official_uploads=0,new_llm_calls=0,actual_future_executions_verified=False,selection_is_reused_retrospective_2026=True,primary=primary,contract=contract,other_period_gate_reference='Preserved production baseline; not best of every reference',evidence_sha256={f:sha(ROOT/f) for f in ['COMPARISON.json']+checks})
    write('DEPLOYMENT_CERTIFICATE.json',cert)
    promotion_gate(candidate,True)
    active=ROOT.parent/'ACTIVE_CANDIDATE.json';previous=ROOT/'PREVIOUS_ACTIVE_CANDIDATE.json'
    oldhash=read('PRESERVATION_5680.json')['active_pointer_sha256']
    if not previous.exists():
        assert sha(active)==oldhash
        shutil.copyfile(active,previous)
    assert sha(previous)==oldhash
    pointer=dict(current_user_objective='Return >= preserved5.790%, MDD <=1.304%, turnover <= preserved5.680% reference; official dry-run and automatic operation verified',selected_runtime=str(ROOT/'runtime'),selected_policy=candidate,model_identity=identity,new_runtime_selected=True,primary_metric_gates_passed=True,all_latest_subperiod_baseline_metric_gates_passed=True,strict_best_of_all_subperiod_references_proven=False,selection_is_retrospective_development=True,official_server_preflight_passed=True,read_only_dry_run_passed=True,official_uploads=0,production_started=False,certificate=str(ROOT/'DEPLOYMENT_CERTIFICATE.json'),runbook=str(ROOT/'RUNBOOK_KO.txt'))
    active.write_text(json.dumps(pointer,ensure_ascii=False,indent=2)+'\n')
    names=['candidate_policy.py','ensemble_reference.py','aligned_source.py','features.py','risk_allocator.py','turnover_budget.py','entry_confirmation.py','joint_downside_model.py','sector_alpha.py','graph_alpha.py','partial_graph.py','partial_source.py','masked_allocation.py','diversified_allocation.py','live_adapter.py','VARIANT_CONFIGS.json','runtime/official_runner.py']
    files=[ROOT/n for n in names if (ROOT/n).exists()]+list(ROOT.glob('*.joblib'))+list(ROOT.glob('*.pt'))+list((ROOT/'runtime/agent').rglob('*.py'))+list((ROOT/'runtime/agent').glob('*.json'))+list((ROOT/'runtime/agent').glob('*.pt'))
    manifest={str(p.relative_to(ROOT)):sha(p) for p in sorted(files)}
    assert hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()==identity
    write('RELEASE_MANIFEST.json',dict(candidate=candidate,artifact_identity=identity,inference_files_sha256=manifest,selected_settings=agent.policy.settings,private_credentials_included=False,source_models_are_file_copies_not_symlinks=True))
    write('FINAL_STATUS.json',dict(status='QUALIFIED_READY_NOT_STARTED',candidate=candidate,artifact_identity=identity,primary=primary,all_four_baseline_period_gates_passed=True,preserved_5790_unchanged=True,production_started=False,official_uploads=0,new_llm_calls=0,new_source_gets=90,selected_runtime=str(ROOT/'runtime'),runbook=str(ROOT/'RUNBOOK_KO.txt'),report=str(ROOT/'IMPROVEMENT_REPORT_KO.txt'),no_unseen_validation_claim=True))
    py='/Users/soobeenkim/Projects/ICAIF2026/.venv-generative-v4/bin/python';runner=str(ROOT/'runtime/official_runner.py')
    runbook=f'''본대회 실행 안내 — 2026-10-12 한국시간
확정 후보: {candidate}
실행 코드: {runner}
현재 상태: 검증 완료, 실제 자동운영 미시작, 대회 업로드 0건.

1. 20:30 서버 연결·공식 계좌·일정 검사 (업로드 없음)
{py} '{runner}' --check-only --no-llm-request
OFFICIAL_PREFLIGHT_OK 확인. official 계좌와 approved team/universe/schedule을 검사한다.

2. 21:00 당일 새 입력으로 dry-run (업로드·LLM 호출 없음)
{py} '{runner}' --once --prepare-now --no-llm-request --probe-id prelaunch-20261012 --remaining-credits 600
DRY_RUN_TARGET_VALIDATED 또는 정상 HOLD 결과를 확인한다. 10/11 시험 상태와 별도인 새 probe다.
기존 probe-id를 반복 실행하면 동일 결정이 재사용될 수 있다. 새로운 당일 시험이 필요하면 새로운 probe-id를 사용한다.
Twelve Data 수집은 최대 60회(분봉30 + 이전 일봉 갱신30); API 간격을 지켜 약4~10분 소요 가능.
검사에 실패하면 오류를 해결한 뒤 진행한다. 실제 제출 성공 영수증을 의미하지 않는 dry-run이다.

3. 21:15 자동운영 시작 (이 명령부터 실제 업로드 가능)
/usr/bin/caffeinate -i {py} '{runner}' --upload --remaining-credits 600
첫 수집 예정21:40, 첫 제출 마감22:10 이전, 첫 체결 예정22:30.
첫 라운드부터105개 공식 라운드의 수집→계좌 확인→매 라운드 판단→TRADE 자동제출/HOLD 유지→체결 확인을 반복한다.
decision.json을 홈페이지에 수동으로 추가 업로드할 필요 없다. 이미 소비된 라운드 슬롯에는 다시 제출하지 않는다.
첫 라운드 입력은 실제 실행 당시 새로 수집한다. 10/11 dry-run 비중을 본대회 고정 결정으로 제출하지 않는다.
현재 원본 거래 코드/인증 설정은 유지하고 자동운영 도중 모델 파일을 수정하거나 체크포인트를 삭제하지 않는다.

4. 운영 상태 조회 (다른 터미널 창, 업로드 없음)
{py} '{runner}' --status --upload
--status는 저장된 production 상태만 읽으며 실제 업로드하지 않는다.
중단 후 재시작은3번의 같은 명령으로 한다. 재시작 상태·거래 영수증·누적 회전율이 복구된다.
실제 수신이 불명확한 업로드는 STOPPED_AMBIGUOUS_UPLOAD로 정지하고 원본 체크포인트를 보존한다. 중복 새 결정 제출로 해결하지 않는다.

5. 컴퓨터와 종료 조건
이것은 Mac에서 실행하는 로컬 프로세스다. 창 최소화는 가능하지만 해당 터미널을 종료하거나 Ctrl+C를 누르면 자동운영이 멈춘다.
거래 운영 동안 인터넷·충전·Mac 깨어있음이 필요하다. caffeinate -i는 유휴 잠자기 방지이며 덮개 닫기/명시적 잠자기까지 보장하지 않는다. 덮개를 열어둔다.
낮에 끄려면 프로세스도 중단되므로 그날 첫 수집 전에 반드시3번으로 재시작해야 한다. 계속 켜두는 경우 자동으로 다음 날도 처리한다.
최종 OFFICIAL_FINISHED_EXECUTIONS_AND_CLOSE_CONFIRMED가 떠야 마지막 거래 영수증과 공식 마지막 CLOSE 평가까지 확인된 종료다.
WAITING_FOR_FINAL_EXECUTIONS/WAITING_FOR_OFFICIAL_FINAL_CLOSE_VALUATION이면 종료 확인 전이다.

6. 비용·LLM·재현 범위
remaining-credits600은 로컬 일일 제한이며 Twelve Data 계정의 실제 잔여량을 뜻하지 않는다. 무료800/일(UTC자정 초기화),8/분 내에서 다른 프로그램 사용량도 고려한다.
production 기본값은 승인된 Camelhub Gemini2.5Flash 하루1회 숫자 입력 분류기다. 실패/지연/호출한도에는 기존 결정론적 대체 경로가 작동한다.
모델/agent는 매 라운드 새 가격·실계좌로 판단한다. 이번 개선 실험은 대체 경로이며 LLM 독립 수익 기여는 검증되지 않았다. 매 라운드 뉴스 LLM 후보는 이번 확정본이 아니다.
규칙: https://raw.githubusercontent.com/DeepIntoStreams/2026ICAIF_Trading_Agent_Competition/main/starter-kit/docs/rules.md
공식 기간10/12~10/30,15거래일105라운드. 현재는 실제 운영을 시작하지 않았다.
'''
    (ROOT/'RUNBOOK_KO.txt').write_text(runbook)
    lines=['개선본 확정 및 검증 보고 — 2026-10-11',f'후보: {candidate}',f'실행 폴더: {ROOT}',f'코드·모델 identity: {identity}','상태: QUALIFIED_READY_NOT_STARTED / 대회 업로드0 / 새LLM호출0','', '1. 동일한 15거래일 모의대회 결과 (2026-09-17~10-07)', '30종목·현금, 초기100만USD, 종목별30% 상한, 매수/매도 거래대금0.1% 비용, 같은 체결가·종가·일정.', 'GS 09/22 13:30ET 체결가1개가 없어서 해당 라운드는 모든 후보에 공통 취소. 104개 기간의 부분 확보 연구이며105개 무결측 공식 재현은 아니다.', '기존5.790 후보: 수익률5.789768548%, 최대낙폭1.577395086%, 평균기간회전율0.925388701%, Sharpe7.92719595.', '기존5.680 후보 회전율 상한: 0.923344558812974%. 목표 MDD 상한1.304000000%(반올림 이전 기준도 완화하지 않음).', f"확정본: 수익률{primary['cumulative_return']*100:.9f}%, 최대낙폭{primary['maximum_drawdown']*100:.9f}%, 평균기간회전율{primary['turnover']*100:.12f}%, Sharpe{primary['sharpe_ratio']:.9f}.", f"거래{primary['trade_rounds']}라운드, 비용{primary['total_fees']:.6f}USD, 평균주식노출{primary['average_stock_exposure']*100:.9f}% (5.790후보80.299031540%).", '수익률/MDD/회전율/Sharpe 고정 목표를 모두 통과했다. 현금 비중을 일괄 늘린 결과가 아니며 평균 주식 노출은 늘었다.', '', '2. 다른 기간 — 동일 기준 생산 버전 대비4지표 통과']
    for r in rows:
        lines.append(f"{r['scenario']}: return{r['cumulative_return']*100:.9f}%, MDD{r['maximum_drawdown']*100:.9f}%, turnover{r['turnover']*100:.9f}%, SR{r['sharpe_ratio']:.9f}; baseline gates={r['metric_gates']}")
    lines += ['cold11은 기존 생산 버전과 같은 결과이며5.790/5.680 후보의cold11수익률3.7324%보다 낮다. 모든 참조 모델의 모든 부분기간에서 우월하다는 주장은 하지 않는다.', '10/8~9 validation은 반사실적 replay이며 당시 제출한 원본 공식 계좌 결과가 아니다. 검증구간 손실을 수익으로 표현하지 않는다.', '', '3. 낙폭 원인과 수정', '기존5.790후보 최대낙폭창09/22 15:30UTC→09/24 13:30UTC: 손실16,133.726818USD, NVDA−9,047.745330, LLY−5,973.774496, MSFT−803.389158, 수수료308.817835.', '동반 하락 노출이 주요 원인이었다. 확정본의 같은 창 하락은0.877925957%로 줄었다.', '확정본의 실제 최대낙폭창은09/30 15:30UTC→20:00UTC로 바뀌었고1.207136994%다. LLY−5,689.155854, MSFT−3,486.630736, NVDA−2,691.064808, XOM−730.897545.', '종목별 결측30분 입력을 별도 판정하고 valid 종목끼리 masked attention을 계산하도록 했다. 결측 노드는 신규/추가매수에서 제외하며 가격을 채우거나 다른 시각으로 바꾸지 않는다.', 'DeepAries+기존LightGBM5% 앙상블을 유지하고 신규 masked Graph 상대예측을0.5 additive 결합했다. 공동위험 조정·비용기반 배분을 유지한다.', '첫 계좌에서 약한 보조모델이 기존 분산종목을 제거하기만 할 때 초기 분산을 유지한다. 기존 baseline 주식질량이2종목 상한보다 큰 경우 해당 confidence guard를 지속한다. 날짜/종목 이름에 맞춘 예외 규칙은 없다.', '누적 실제 체결 회전율 상한0.9598166688860863을 사용하고 제안 거래에는2% quote reserve를 적용한다. 실제 영수증 notional/nav_before로 예산을 차감한다. 미래 체결가/실현수익을 판단에 넣지 않는다.', '', '4. 학습과 구조', '신규 partial_graph.pt:65가격/거래량 특징+6섹터4차원 embedding,32폭×2개 attention block×4head, FFN64 GELU/dropout0.1,1/5session 상대 logreturn2출력,2seed.', '2021~23 학습/정규화,2024 epoch8/16/32 선택(16선택)·보정,2025 회고적 audit, 최종2021~25 재학습. 15% 독립 random node mask, SmoothL1(beta0.5)+0.05 IC loss, AdamWlr0.0005wd0.01,batch64,gradclip1.', 'DeepAries 원본 encoder/policy checkpoint 및 기존LightGBM component는 보존했다. holding head는 남아 있으나 production round_cost는 매 라운드 재판단한다.', '2025 신규 Graph RankIC:1session−0.015650348,5session−0.039108965. 독립적 미래 예측 우위가 입증된 모델로 부르지 않는다.', '과거 학습의 coarse hour 가격은 실제 대회분봉 체결가와 다른 연구 대용값이다. 2026가격/실계좌/비용평가는 동일한 고정 조건으로 비교했다.', '', '5. 검증', '59개 설정(3참조+56새설정)×4기간=236결과,177계좌ledger,16,048기간 독립 검산. 공식kit와 별도numpy의 return/MDD/TO/SR 오차1e−9 미만.', 'live 전용 입력 경로로181판단 replay: 최대비중차0,8체크포인트 복구,11충돌 영수증 거부. live 생성자는 회고적 평가 archive를 읽지 않는다.', '17개 자동운영 tests:105공식창,마감배타성,phase격리,재시작,중복/불명확업로드 복구,실계좌,최종체결·공식종가 확인. 추가 입력 pipeline5tests 통과.', '인증된 공식 계좌/일정과 실제 Twelve Data GET을 이용한3회 dry-run 완료(새분봉GET총90). 공식계좌100만USD/보유0,30종목 정확입력창,수집영수증<판단시각,목표비중kit검사통과.', '마지막 dry-run 임시 제안MSFT30%,NVDA30%,XOM30%,현금10%; 업로드하지 않았고10/12확정비중이 아니다. 본대회는 해당시점 새계좌·가격으로 다시 판단한다.', '미래 실제 체결은 아직 검증할 수 없으며 server dry-run은 제출 영수증이 아니다. 업로드0건/LLM0회/production미시작.', '', '6. 보존·경로', f"5.790원본: {read('PRESERVATION_5790.json')['original_path']}", f"5.790동결사본: {read('PRESERVATION_5790.json')['frozen_path']}", f"5.680원본: {read('PRESERVATION_5680.json')['path']}", f'새모델: {ROOT}/partial_graph.pt', f'비교표: {ROOT}/COMPARISON.csv', f'매거래기여분석: {ROOT}/TRADE_ATTRIBUTION.csv', f'운영코드: {runner}', f'실행안내: {ROOT}/RUNBOOK_KO.txt', f'최종선택: {ROOT.parent}/ACTIVE_CANDIDATE.json', f'해시검증묶음: {ROOT}/DEPLOYMENT_CERTIFICATE.json', '이전 ACTIVE pointer도 PREVIOUS_ACTIVE_CANDIDATE.json으로 보존했다. 이전 후보 소스/결과/model 해시 검증 통과. 새모델은 실제 파일복사본으로 독립 배치했다.', '', '7. 해석 범위', '2026모의대회 결과를 이미 보고 반복 선택했다. 이 수치는 회고적 개발 결과이며 새로운 미관측 test나 본대회 성과보장이 아니다. 개선 목표를 수치상 달성했지만 향후시장 위험이 사라진 것은 아니다.', 'Twelve Data와 주최 피드/공식경매종가 일치 및 과거입력의 당시 실배포시각은 미확인. Basic 미국 feed는 일부거래량 feed이므로 입력과 공식체결가격 차이가 남는다.', 'LLM은 기존 승인된 CamelhubGemini2.5Flash daily numeric classifier 경로만 유지. 이번 개선은 deterministic fallback 조건이며 독립LLM수익효과 미입증. 매라운드 뉴스LLM 후보를 확정본으로 표시하지 않는다.', '공식규칙: https://raw.githubusercontent.com/DeepIntoStreams/2026ICAIF_Trading_Agent_Competition/main/starter-kit/docs/rules.md', '가격feed: https://support.twelvedata.com/en/articles/9935903-us-equities-market-data', '쿼터: https://support.twelvedata.com/en/articles/5615854-credits']
    (ROOT/'IMPROVEMENT_REPORT_KO.txt').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(status='QUALIFIED_READY_NOT_STARTED',candidate=candidate,artifact_identity=identity,official_uploads=0,production_started=False)))

if __name__=='__main__':main()
