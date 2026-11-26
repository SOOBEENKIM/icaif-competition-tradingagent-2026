"""개발 성능을 보기 전에 실험 범위와 코드·자료를 동결합니다."""
import json
from datetime import datetime,timezone
from transformers import AutoTokenizer
from data_pipeline import *
from policy import SYSTEM,account_state,routing_text,action_text

def main():
    if (HERE/'preregistration.json').exists():raise SystemExit('이미 동결한 실험은 덮어쓰지 않습니다.')
    assert json.loads((HERE/'input_checks.json').read_text())['status']=='통과'
    assert json.loads((HERE/'grpo_smoke.json').read_text())['status']=='통과'
    bundles=json.loads((HERE/'tool_bundles.json').read_text())
    model_path=json.loads((V1/'model_download.json').read_text())['path']
    tokenizer=AutoTokenizer.from_pretrained(model_path,local_files_only=True,trust_remote_code=False)
    lengths=[]
    # 비중의 숫자 자릿수가 큰 보수적인 계좌 예시로 모든 도구 경로를 검사합니다.
    state={'현금비중_pct':100.00,'종목별보유_pct':[29.99]*30}
    for bundle in bundles.values():
        texts=[routing_text(bundle,state)]+[action_text(bundle,state,r) for r in range(4)]
        rendered=[tokenizer.apply_chat_template([{'role':'system','content':SYSTEM},{'role':'user','content':t}],
                  tokenize=False,add_generation_prompt=True,enable_thinking=False) for t in texts]
        lengths.extend(len(t) for t in tokenizer(rendered,add_special_tokens=False)['input_ids'])
    assert max(lengths)+32<4096,max(lengths)
    save(HERE/'context_check.json',{'status':'통과','checked_prompts':len(lengths),'maximum_tokens':max(lengths),'limit':4096})
    files=[HERE/n for n in ['runner.py','policy.py','data_pipeline.py','verify_inputs.py','register_experiment.py','run_job.py',
                           'training_examples.json','tool_bundles.json','schedules.json','dataset_manifest.json','input_checks.json','grpo_smoke.json']]
    files.extend([V1/'experiment_core.py',ROOT/'starter-kit/kit/evaluation.py'])
    contract={'registered_at_utc':datetime.now(timezone.utc).isoformat(),'status':'본실험 전 동결',
      'hypothesis':'도구 경로와 30종목 배분을 순수익·낙폭·비용 보상으로 함께 학습하면 같은 무학습 agent보다 네 지표의 균형이 개선되는지 확인한다.',
      'model':'Qwen/Qwen3-4B','revision':'1cfa9a7208912126459214e8b04321603b3df60c',
      'method':'도구 선택과 구조화 숫자 행동 토큰의 GRPO 변형, Q/K/V/O LoRA r8 alpha16',
      'seeds':[17,29,43],'epochs':1,'training_days':686,'updates_per_seed':686,'rollouts_per_update':4,
      'total_rollouts':8232,'learning_rate':1e-5,'gradient_clip':1.,'kl_coefficient':.02,'ppo_clip':.2,
      'exploration_mixture':.05,'sampling_training_correction':'토큰별 exp(학습 경로의 갱신 전 로그확률 - 실제 캐시 수집 로그확률), 상한 2',
      'training_span':['2021-01-01','2023-12-31'],'label_horizon_rounds':7,
      'training_state':'현금·균등80%·모멘텀80%의 사전 고정 초기계좌 순환, 거래일별 맥락 에피소드',
      'training_selection':'모든 적격 거래일에서 순환 라운드 1개, 장중 모든 관측을 소비하는 것은 아님',
      'reward':'다음7유효라운드 순로그수익 - 0.5*최대낙폭 - 0.0005*거래금액/초기NAV, 매수매도 각각0.001 수수료',
      'evaluation_periods':['2024_Q1','2024_Q2','2024_Q3','2024_Q4','legacy_2026'],
      'evaluation_policy':'동결 epoch1의 greedy 경로·행동, 분기별 초기 NAV 100만 달러·현금으로 시작',
      'controls':['같은 구조의 무학습 Qwen3-4B','균등95% 매수보유','초기 모멘텀 상위10종목95% 매수보유','현금',
                  '2026년 동일104라운드에서 보존된 기존 후보'],
      'decision_rule':'수익·Sharpe 높음, 낙폭·회전율 낮음의 네 지표를 각 구간·시드에서 보고. 모두 우위일 때만 해당 비교의 종합 개선, 그 외 상충/열위. 경쟁자 순위 평균은 계산 불가.',
      'budget':{'gpu_count':4,'training_timeout_seconds_per_seed':10800,'evaluation_timeout_seconds_per_arm':7200,
                'maximum_train_jobs':3,'paid_api_budget_krw':0,'automatic_submission':False},
      'epoch_choice':'GPU smoke 3회가 모델 로딩 포함35.7초였으므로 최초 본실험은 전체686거래일 1epoch로 제한. 초기 구상5epoch는 동결 전 자원 추정에서 제외. 수렴을 입증했다고 주장하지 않음.',
      'exposure':'2024 개발 자료; 2025 폐쇄 구간 미평가; 2026 비교는 이미 노출된 기존 진단 구간이며 최종 미관측 시험 아님.',
      'limitations':['AlphaQuanter 완전 재현 아님: 그룹4·LoRA·구조화행동·다른시장과기간·과정평가 보상 없음',
       '시점 제한 로컬 조회 도구를 사용하지만 임의 Python 코드 실행이나 자유형 ReAct 사고 학습은 아님',
       '기사 결측이 존재하고 가격은 현재 수집한 수정주가 스냅샷. 당시 뉴스 원문 불변성과 주최 체결 원장 일치 인증 아님',
       '2024는 30분봉 시작가격의 과거 연구 대용체결, 2026 비교는 보존된 1분 시가와 종가',
       '기존 후보는2025까지 학습했으므로2024 공정한 미관측 비교 대상에서 제외',
       '네 지표의 공식 순위평균을 직접 최적화하지 않고 순수익·낙폭·거래비용 보상을 사용'],
      'sources':['https://arxiv.org/html/2510.14264v2','https://github.com/horizon-llm/AlphaQuanter',
                 'https://huggingface.co/docs/trl/grpo_trainer'],
      'frozen_sha256':{str(p):sha(p) for p in files}}
    save(HERE/'preregistration.json',contract)
    print(json.dumps({'status':'본실험 동결 완료','training_days':686,'seeds':contract['seeds'],'maximum_prompt_tokens':max(lengths)},ensure_ascii=False))

if __name__=='__main__':main()
