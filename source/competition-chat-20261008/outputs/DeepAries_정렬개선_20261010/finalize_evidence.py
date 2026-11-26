"""Record the frozen operational candidate, successes and counterexamples."""
from pathlib import Path
import datetime as dt,hashlib,importlib.util,json,sys
import numpy as np
ROOT=Path(__file__).resolve().parent;RT=ROOT/'runtime';OLD=ROOT.parent/'DeepAries_추가개선_20261010'
sys.path.insert(0,str(RT));sys.path.insert(0,str(RT/'agent'))
from live import public_model_identity
SELECTED='riskmatchedtree_h35_b25_matched'
SCENARIOS=['complete_11_sessions','15_sessions_one_round_cancelled','actual_validation_dates_replay']

def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    tests=[read(ROOT/'contract_tests.json'),read(ROOT/'aligned_source_tests.json'),read(ROOT/'improvement_tests.json'),read(ROOT/'forecast_runtime_tests.json'),read(RT/'stage6_offline_tests.json')]
    assert all(t.get('passed',t.get('status')=='PASS') for t in tests)
    parity=read(ROOT/'runtime_parity_verification.json');assert parity['status']=='PASS'
    early=read(ROOT/'official_early_read_only_verification.json');assert early['status']=='EARLY_READ_ONLY_PREPARATION_PASS' and early['aligned_status']=='ok';assert early['official_uploads']==0 and early['non_GET_requests']==0 and early['LLM_calls']==0
    identity=public_model_identity('deeparies_hybrid');assert early['model_identity']==identity
    oldmanifest=read(OLD/'runtime_build_manifest.json');assert all(sha(OLD/'runtime'/k)==v for k,v in oldmanifest['files'].items())
    registry=read(ROOT/'all_trial_registry.json');eight=read(ROOT/'fixed_eight_cohort_rank.json');nine=read(ROOT/'strong_nine_cohort_sensitivity.json');four=next(v for v in read(ROOT/'requested_four_cohort_sensitivity.json') if v['candidate']==SELECTED)
    primary=[v for v in eight['rows'] if v['scenario']==SCENARIOS[1]];selected_primary=next(v for v in primary if v['policy']==SELECTED)
    assert selected_primary['mean_rank_round10']<min(v['mean_rank_round10'] for v in primary if v['policy']!=SELECTED)
    selected=[]
    for scenario in SCENARIOS:
        selected.append(dict(scenario=scenario,new=read(ROOT/'experiments'/scenario/SELECTED/'summary.json'),same_risk_control=read(ROOT/'experiments'/scenario/'riskcore_h35_b0_free'/'summary.json'),preserved_return_candidate=read(ROOT/'experiments'/scenario/'current_verified_candidate'/'summary.json'),original_submission=read(ROOT/'experiments'/scenario/'original_submission'/'summary.json')))
    (ROOT/'selected_candidate_comparison.json').write_text(json.dumps(dict(candidate=SELECTED,primary_scenario=SCENARIOS[1],comparisons=selected,fixed_eight_primary_rank=primary,diagnostic_mean_eight=eight['scores'],diagnostic_mean_nine=nine['scores'],requested_four_mean=four['scores'],eleven_is_subset_of_fifteen=True,retrospective_not_unseen_test=True,all_scenarios_and_cohorts_dominance=False,LLM_unique_alpha_proven=False),indent=2)+'\n')
    files={str(p.relative_to(RT)):sha(p) for p in sorted(RT.rglob('*')) if p.is_file() and 'private' not in p.parts and '__pycache__' not in p.parts and p.suffix!='.log'}
    (ROOT/'runtime_build_manifest.json').write_text(json.dumps(dict(candidate=SELECTED,model_identity=identity,files=files,private_files_excluded=True,old_runtime_unchanged=True),indent=2)+'\n')
    verification=dict(verified_at_utc=dt.datetime.now(dt.timezone.utc).isoformat(),status='PASS',candidate=SELECTED,model_identity=identity,base_neural_checkpoint_sha256=sha(RT/'agent/model.pt'),aligned_expert_sha256=sha(RT/'agent/correction_tree_h35.joblib'),aligned_dataset_sha256=sha(ROOT/'aligned_data.npz'),offline_tests=sum(t['tests'] for t in tests),test_failures=0,test_errors=0,replay_rounds_verified=sum(v['rounds'] for v in parity['cases']),maximum_research_runtime_weight_difference=max(v['max_weight_absolute_difference'] for v in parity['cases']),real_official_account_read_only_preparation=early['status'],formal_submission_or_execution_test_for_new_version=False,official_uploads=0,production_state_created=(RT/'private/official/production').exists(),background_process_started=False,new_LLM_calls=0,existing_authorized_connection_test_used=1,remaining_approved_daily_LLM_calls=15,LLM_incremental_return_proven=False,new_completed_policy_settings=registry['new_completed_settings'],total_development_policy_settings=registry['total_policy_settings_across_rounds'],candidate_frozen_for_official_operation=True,selected_primary_eight_cohort_best=True,primary_rank=selected_primary['mean_rank_round10'],every_period_every_cohort_best=False,all_benchmark_raw_return_dominance=False,future_performance_guaranteed=False,first_official_deadline_utc=early['first_deadline_utc'],first_official_weights_finalized=False,first_live_input_must_be_refreshed=True)
    assert not verification['production_state_created']
    (ROOT/'final_verification.json').write_text(json.dumps(verification,indent=2)+'\n')
    lines=['DeepAries 体결시각 정렬·예측 보정 추가 개선 검증 보고서'.replace('体','체'),'',
    '1. 운영 후보 고정 범위',f'선정 후보: {SELECTED}',f'런타임 버전: aligned_tree_risk4_exposure_control_v2',
    '고정한 것은 연구용 모의대회의 주 평가인15일·동일8개정책·4지표 평균순위 기준 운영 후보입니다. 현금/동일비중/Diffolio/별도통계/원제출/이전고수익후보/예측보정없는동일위험대조군과 같은 가격·계좌·비용으로 비교했습니다.',
    '평균순위3.25로 해당15일의8개정책 중1위였습니다. 원제출과이전고수익후보는각3.625,현금과Diffolio는각4.0입니다. 다양화대조군을추가한9개정책에서도같은15일평균순위3.25로1위였습니다.',
    '9개정책 전체의 중첩3시나리오 진단 평균순위는 새후보3.666667, 현금/Diffolio/동일위험대조군각4.166667, 이전고수익후보4.958333입니다. 이것은 본대회 점수나3개의독립검증 결과가 아닙니다.',
    '중요한 반례: 요청했던4개정책만으로3시나리오를평균하면현금/Diffolio각2.166667보다새후보2.25가낮은성과입니다(순위는작을수록좋음).15일주평가에서는현금·Diffolio·새후보각2.0동률입니다. 모든 비교군에서엄밀히우수하다고확정하지않습니다.',
    '원제출보다수익률을무조건높인모델또는미래대회우승확정으로표현하지않습니다. 비교군·기간·주식노출과모든반례를함께보존했습니다.','',
    '2. 수정 내용',
    '데이터:2021~2025년30종목의30분봉150개연간응답을추가확보했습니다. 원본487791행중잘못된OHLCV29행은격리했고, 유효학습기원7673개·무효53개를기록했습니다. 보간하지않았습니다.',
    '체결정렬:09:30~15:30NewYork관측OPEN을라벨기준으로사용합니다. 입력은체결30분전까지끝난정확한30분봉과전일까지완료된일봉만사용합니다. h35는같은시각의5NYSE거래일뒤이며배열35칸이동으로대체하지않습니다. h1은다음관측체결이벤트로야간도포함하므로정확히1시간이라고표현하지않습니다.',
    '학습가격:원본비조정가격을기존역사일봉의시가기준으로정규화했습니다. 특징은그시각에이미관측한시가만사용하고미래시가는라벨에만사용합니다. 이정규화학습을비조정원본계좌백테스트로표현하지않습니다.',
    '거래량계약:처음학습은과거정규장합계분모,실행은공급자일봉거래량분모를사용해불일치가있었습니다. V2는log1p(정확한30분원본주식거래량)/20으로통일했습니다. V1모델·데이터·결과는before_volume_alignment에보존하고승격하지않았습니다.',
    '예측:2021~2023학습,2024설정과calibration선택,2025회고감사후2021~2025전체로최종refit했습니다. 2026라벨로gradient를업데이트하지않았습니다. 다만정책설정선택에는이미보았던2026모의대회성과를사용했습니다.',
    '선정예측기는66개숫자특징을받는HistGradientBoostingRegressor입니다. 잎7개,L2=1000,150회,학습률0.05,최소잎표본200. 5거래일횡단면초과로그수익률을예측하며2024calibration beta0.3782849107을적용해5로나눕니다. 중심화한일로그예측을25%반영합니다. 2024RankIC0.0216873,2025회고RankIC0.0683481입니다.',
    '기존DeepAries기반신경망가중치는보존했습니다.31자산×20시점×6일봉특징,30종목×10메타특징,31자산×6시간/실시간특징과계좌상태를사용합니다. 기존추세기반20일통계사후예측및126완료일의25%LedoitWolf공분산보정도유지합니다.',
    '배분:위험계수4,종목당30%상한,주식95%예산상한입니다. 예측보정없는위험계수4정책을같은현재계좌에서계산한주식비중합에맞추고종목구성을최적화합니다. 별도그림자계좌의전체노출경로를정확히맞춘실험은아닙니다.',
    '매수·매도합계에0.1%씩비용을부과하고비용후NAV의효용을비교해TRADE/HOLD를결정합니다. 하루1회또는작은거래무조건HOLD규칙은없습니다. 각라운드에결정하되비용을감수할개선이없으면보유를유지합니다.',
    'LLM:승인된CamelhubGemini2.5Flash숫자추세분류와원본근거검사를연결해둔상태입니다. 결정적동등규칙과결과가같으며독립수익기여는입증되지않았습니다. 이추가개선작업에서실제LLM호출0회,기존연결시험1회사용·본대회하루1회15회승인잔여입니다.','',
    '3. 전 기간 결과 (수익률/MDD/회전율은%)']
    for v in selected:
        lines.append(v['scenario'])
        for key in ['original_submission','preserved_return_candidate','same_risk_control','new']:
            d=v[key];lines.append(f"  {key}: 수익{d['cumulative_return']*100:.6f}, Sharpe{d['sharpe_ratio']:.6f}, MDD{d['maximum_drawdown']*100:.6f}, 평균회전율{d['turnover']*100:.6f}, 평균주식노출{d['average_stock_exposure']*100:.4f}, 거래{d['trade_rounds']}라운드, 총비용{d['total_fees']:.6f}")
    lines+=['15일은GS2026-09-22 13:30체결OPEN결측1라운드를모든정책에공통취소한104라운드입니다.11일77라운드는15일의부분집합입니다.2일사전검증재생14라운드는누락관측r2에모든정책공통HOLD를적용했습니다.',
    '주평가15일에서는동일위험대조군보다수익·Sharpe·MDD·회전율4지표가모두개선됐습니다. 평균주식노출은40.0661→41.0861%로조금늘었으므로이추가이득을단순히주식노출축소결과라고설명하지않습니다.',
    '이전고수익후보와비교하면15일수익4.9384→2.0261%,평균주식노출80.3694→41.0861%입니다. 전체순위개선에는더작은위험노출의기여가분명히있으며예측력의향상으로모두설명하지않습니다.',
    '2일사전검증재생은새후보+0.052796%로이전고수익후보-0.445966%보다높지만동일위험대조군+0.200059%보다낮습니다. 모든기간에서개선된것은아닙니다.',
    '실제로실행한사전검증공식최종NAV992878.355045와새모델회고재생결과를구분합니다. 새모델을사전검증당시서버에제출하거나실행한것이아닙니다.','',
    '4. 실험·검사 근거',f"이번추가완료정책설정{registry['new_completed_settings']}개,기존187개와합계{registry['total_policy_settings_across_rounds']}개입니다. 다른학습모델개수가아니며동일결과정책도있습니다.",
    '선형예측,체결정렬GBDT,2seed교차종목attention신경망보정,시장평균예측,5일최적화기간,다양화,추세방향gate,동일노출보정,진입후자유재배분,단기예측을모두같은3시나리오에서비교했습니다. 실패명령과재수행기록도보존했습니다.',
    f"오프라인검사{verification['offline_tests']}개통과. 미래특징·라벨오염·완료일검사,누락/중복/잘못된OHLCV,회계,105라운드일정,재시작/중복제출/실패복구,LLM잘못된근거/timeout/승인예산,예측파일해시변조를확인했습니다.",
    f"연구코드·운영코드{verification['replay_rounds_verified']}라운드(중첩시나리오포함)의action·weights·fee·NAV·4지표일치. 비중최대차이{verification['maximum_research_runtime_weight_difference']}. LLM동등규칙fixture도같았으며이를실제LLM예측실험으로표현하지않습니다.",
    '공식개인API·팀연결·official초기계좌(현금1000000,주식0),새30종목분봉GET,추론,공식payloadvalidator를실서버에서읽기전용으로검사했습니다. 새체결정렬입력이모두유효했습니다. 실제업로드0회·nonGET0회·LLM0회입니다.',
    '첫제출창은공식schedule상이미열려있었습니다. 최초보조기록의before_window상수표시는저장된실제schedule로정정했고원기록도보존했습니다. 마감2026-10-12 13:10UTC=22:10KST,첫체결13:30UTC=22:30KST. 지금비중은사전준비검사이며10/12최종비중은아닙니다.',
    '입력당시공급자가실제로배포했는지과거검증과주최피드전종목일치·공식경매종가일치는미확인입니다.2일입력의분봉은이후조회로재구성해원래실시간에받았다고표시하지않습니다. Diffolio의2026거시/팩터는마지막자료carry-forward가정으로원방법의완전최신입력재현이아닙니다.','',
    '5. 보존·운영 상태',f'새런타임: {RT}',f'기존고수익런타임(변경없음): {OLD/"runtime"}',f'새예측모델: {RT/"agent/correction_tree_h35.joblib"}',f'기존신경망: {RT/"agent/model.pt"}',f'설정/비중판단: {RT/"agent/model_config.json"} / {RT/"agent/policy.py"}',f'입력검사: {RT/"agent/forecast_features.py"}',f'LLM: {RT/"agent/llm_signal.py"}',f'자동운영: {RT/"official_runner.py"}',f'background제어: {RT/"official_background.py"}',
    '새버전의production상태는없고자동운영프로세스도아직시작하지않았습니다. 이전버전과팀공통잠금·TwelveDataUTC일별요청예산·승인LLM하루예산을공유합니다. 키값은파일·보고서·프롬프트출력에포함하지않습니다.',
    'Mac에서background로시작하면Terminal을닫을수있지만전원·인터넷·잠자기방지가필요합니다.10/12당일새계좌·가격으로판단하고첫수집은마감30분전,이후15분전입니다. 이사전검사비중을홈페이지에수동으로재업로드하지않습니다.',
    '본대회실행을원할때사용하는명령(현재실행하지않음):',f"/Users/soobeenkim/Projects/ICAIF2026/.venv-generative-v4/bin/python '{RT/'official_background.py'}' start --upload",'상태확인은같은명령의마지막을status로,중단은stop으로바꿉니다.',
    '후보를고정했다는것은모델·코드·설정의해시가확정됐다는뜻입니다. 아직시작하지않은미래시장수익률이나다른참가자전체에대한등수가확정됐다는뜻은아닙니다.']
    (ROOT/'정렬개선_최종검증보고서.txt').write_text('\n'.join(lines)+'\n')
    print(json.dumps(verification))

if __name__=='__main__':main()
