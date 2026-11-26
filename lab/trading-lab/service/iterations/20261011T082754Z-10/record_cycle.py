"""이번 연구 전용 반복의 근거와 계약 기록. 모델 실행 기능은 없다."""
from pathlib import Path
import datetime
import fcntl
import hashlib
import json
import os

FOLDER = Path(__file__).resolve().parent
LAB = FOLDER.parents[2]
ROOT = LAB.parents[1]
ROLES = ('model_strategy', 'rules_reviewer', 'validation_reviewer')
IDS = {role: '/root/' + role for role in ROLES}

def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def read(path):
    return json.loads(Path(path).read_text())

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(1048576), b''):
            h.update(block)
    return h.hexdigest()

def ref(path):
    path = Path(path).resolve()
    path.relative_to(ROOT)
    return {'path': str(path), 'sha256': sha(path)}

def write(name, value):
    path = FOLDER / name
    temporary = path.with_name(path.name + '.' + str(os.getpid()) + '.tmp')
    with temporary.open('w') as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)

def append(name, value):
    with (LAB / 'service' / name).open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())

def prepare():
    release = read(FOLDER / 'evidence-release.json')
    literature = ROOT / release['artifacts'][0]['path']
    assert sha(literature) == release['artifacts'][0]['sha256']
    paper = read(literature)
    assert hashlib.sha256(paper['body_text'].encode()).hexdigest() == paper['body_sha256']
    previous = LAB / 'service/iterations/20261011T081102Z-9'
    original = LAB / 'remote-verification/cuda-graph-environment/workers/wider_policy_seed_20261010'
    initial_sources = [ref(original / (name + '.json')) for name in ('results', 'independent-audit', 'ledger', 'surrogate_discrepancy', 'architecture-lineage')]
    gradient = LAB / 'research-evidence/artifacts/cycle8-gradient-gradient-review.json'
    state_diagnostic = LAB / 'service/iterations/training-state-diagnostic.json'
    train_manifest = LAB / 'research-inputs/train-only-manifest.json'
    manifest = read(train_manifest)
    history_records = []
    previous_results = []
    for arm in ('real', 'detach'):
        for seed in (20261010, 20261011, 20261012):
            worker = ROOT / 'runs/remote' / previous.name / 'workers' / f'{arm}_{seed}'
            history = read(worker / 'history.json')
            result = read(worker / 'results.json')
            history_records.append({'job_id': worker.name, 'artifact': ref(worker / 'history.json'), 'epochs': [row['epoch'] for row in history], 'fields': sorted(set().union(*(row.keys() for row in history))), 'initial_parameter_gradient_available': False})
            previous_results.append({'job_id': worker.name, 'result': ref(worker / 'results.json'), 'ledger': ref(worker / 'ledger.json'), 'audit': ref(worker / 'independent-audit.json'), 'period': '2024', 'evaluation_fee': .001, 'unit': 'fraction', 'values': result['results'][0]['validation'], 'scope': '직전 반복에서 생성한 결과이며 이번 학습 결과가 아니다.'})
    decisions = []
    for path in sorted((LAB / 'service/iterations').glob('*/decision.json')):
        if path.parent == FOLDER:
            continue
        d = read(path)
        decisions.append({'artifact': ref(path), 'iteration_id': d['iteration_id'], 'status': d['status'], 'verdict': d['verdict'], 'reason': d['reason'], 'improved': d['improved']})
    ledger_rows = []
    with (LAB / 'service/results.jsonl').open() as stream:
        for line_number, line in enumerate(stream, 1):
            d = json.loads(line)
            if d.get('iteration_id') == previous.name or d.get('cycle_id') == previous.name:
                ledger_rows.append({'line': line_number, 'line_sha256': hashlib.sha256(line.rstrip('\n').encode()).hexdigest(), 'type': d.get('type'), 'status': d.get('status')})
    evidence = {
        'iteration_id': FOLDER.name, 'observed_at': now(), 'release': ref(FOLDER / 'evidence-release.json'),
        'release_reason': release['reason'], 'release_is_authorization': False, 'released_artifacts': [ref(literature)],
        'source_body_hash_matches': True, 'initial_source_artifacts': initial_sources,
        'prior_decisions': decisions, 'prior_result_ledger_rows': ledger_rows,
        'prior_pairs': ref(previous / 'paired-results.json'), 'prior_job_results': previous_results,
        'training_history_inventory': history_records,
        'gradient_review': ref(gradient), 'selected_model_state_diagnostic': ref(state_diagnostic),
        'training_manifest': ref(train_manifest), 'training_rows': manifest['rows'],
        'training_source_end_max': manifest['max_source_end'], 'training_label_end_max': manifest['max_target_end'],
        'training_decision_max': manifest['max_decision_time'],
        'finding': '기존 자료에서 초기 parameter 수준의 비용 지배 또는 수익·위험 기울기 상충은 식별되지 않는다. 총손실, 선택 후 상태 민감도, 출력 좌표의 국소 기울기는 그 전제를 대체하지 못한다.',
        'initial_cost_gradient_norm': None, 'initial_reward_gradient_norm': None, 'initial_gradient_cosine': None,
        'initial_suppression_check': '미실행', 'new_training_jobs': 0, 'new_model_inferences': 0,
        'new_validation_evaluations': 0, 'new_test_evaluations': 0, 'paid_api_krw': 0,
        'limits': ['직전 detach 변경군의 회전율 증가는 초기 비용 억압의 인과 증거가 아니다.', '2024에서 선택한 모델의 훈련 구간 진단은 미관측 일반화 증거가 아니다.', '원본 전체 바이트 해시와 기존 문서의 2025 노출 언급을 읽었지만 닫힌 2025 새 분석·추론·평가·선택은 하지 않았다.', '공식 raw-only archive의 bar 시각·수정판·당시 공개 시점 가정은 기존 한계로 유지한다.']}
    write('evidence-review.json', evidence)
    write('literature-review.json', {
        'iteration_id': FOLDER.name, 'observed_at': now(), 'source_artifact': ref(literature),
        'sources': [{'url': 'https://arxiv.org/html/2502.02619v1', 'publication_date': '2025-02-04', 'sections': ['4.3', '4.4', '그림1'],
            'finding': '저자는 초기 거래비용이 보상 학습을 방해하는 관측에 대해 비용을 점진적으로 높이는 일정을 제시했다. 일정 단독 효과는 다른 구성과 결합했을 때보다 약하다고 보고한다.',
            'limits': 'PPO·Oracle·합성 자료·서로 다른 자산과 주기·평가 비용0.0025를 사용하므로 현재 모델의 원인 또는 개선 효과로 전이할 수 없다.'}],
        'scope': '2026 연구의 공개 문헌 재검토이며 2024 당시 거래 입력의 이용 가능성을 주장하지 않는다.',
        'new_market_data': False, 'new_method_registered': False, 'new_training_jobs': 0,
        'conclusion': '문헌은 조건부 가설의 동기이며 로컬 초기 억압의 실측을 대체하지 않는다.'})
    hypothesis = {
        'iteration_id': FOLDER.name, 'status': 'research_only', 'created_at': now(),
        'hypothesis': '비용 일정을 변경하기 위한 선행조건인 초기 비용 기울기 지배 또는 수익·위험 신호와의 강한 상충이 기존 훈련 전용 자료에서 식별되는지 검토한다.',
        'failure_evidence': [ref(FOLDER / 'evidence-review.json'), ref(FOLDER / 'literature-review.json'), ref(previous / 'decision.json'), ref(previous / 'paired-results.json'), ref(gradient), ref(state_diagnostic)],
        'changed_component': '변경 없음. 초기 비용 억압의 근거 충분성만 검토하며 비용 일정·모델·자료·계좌를 변경하지 않는다.',
        'development_period': '2024', 'closed_test_periods': ['2025'], 'control_set': [], 'seeds': [],
        'budget': {'max_epochs': 0, 'max_seconds': 0, 'max_gpus': 0, 'max_jobs': 0},
        'research_budget': {'max_cycle_seconds': 1800, 'stagnation_count_at_start': 9},
        'observed_failure': '직전 비용용 이전 목표 기울기 차단은 대응 세 시드 모두 회전율을 높였고 뒤 두 시드는 수익·Sharpe·낙폭도 악화했다.',
        'causal_status': '초기 비용 억압은 미확인 원인 후보다. 비용용 이전 목표 경로의 실패와 같은 원인이라고 단정하지 않는다.',
        'expected_observation': '기존 기록이 선행조건을 뒷받침한다면 초기 업데이트 이전의 비용·수익·위험별 parameter 기울기와 방향 상충이 훈련 경계·초기 tensor·코드 해시에 연결되어 있어야 한다.',
        'falsification_limit': '그 계측의 부재는 비용 일정 가설 자체의 반증이 아니라 이번 실행 근거의 부족이다.',
        'stop_condition': '초기 기울기 계측이 없거나 자료 계보·훈련 경계가 불충분하면 GPU·추론 없이 연구 전용으로 종료하고 근거 부족 대기를 요청한다.',
        'conditional_future_hypothesis': '초기 억압이 별도 사전등록 훈련 진단에서 관측될 때에 한해 최종0.001로 증가하는 훈련 비용 일정 전체의 효과를 고정 계수 대조와 검토할 수 있다. 이번에는 일정·seed·epoch·실험을 선택하거나 등록하지 않는다.',
        'future_evidence_requirements': ['동일 초기 tensor·훈련708행·전처리·자료 시점·코드 SHA를 연결한다.', '업데이트 전 gross mean·비용 mean·net variance·추가 turnover 각 항의 parameter 기울기 norm과 cosine을 분리한다.', 'clipping과 AdamW 적용 전후 방향을 구분하고 진단 기준을 관측 전에 고정한다.', '총손실 수준·출력 leaf gradient·선택 후 checkpoint를 초기 parameter 기울기 증거로 대체하지 않는다.'],
        'paid_api_krw': 0, 'new_test_evaluations': 0}
    write('hypothesis.json', hypothesis)
    write('implementation.json', {
        'iteration_id': FOLDER.name, 'status': 'research_only', 'hypothesis_sha256': sha(FOLDER / 'hypothesis.json'),
        'command_argv': [], 'changed_files': [], 'input_artifacts': [ref(FOLDER / 'evidence-review.json'), ref(FOLDER / 'literature-review.json'), ref(FOLDER / 'evidence-release.json'), ref(literature), ref(train_manifest)],
        'actual_execution': None, 'fit_cutoffs': {'new_fit': False, 'reference_training_rows': 708, 'source_end_max': manifest['max_source_end'], 'label_end_max': manifest['max_target_end'], 'purge': '기존 훈련 라벨 종료2024미만을 확인했고 새로운 fit·scaler·threshold 선택은 없다.'},
        'code_bundle': None, 'implementation_stage': '연구 전용 검토 완료. 실험 구현 미실행.',
        'new_training_jobs': 0, 'new_model_inferences': 0, 'registered_jobs': [],
        'recording_helper': ref(Path(__file__)), 'stateful_interface_changed': False,
        'note': '연구 근거가 부족하여 실행용 복사본과 모델 변경을 만들지 않았다. 기록 보조 코드는 모델 구현이 아니다.'})
    append('events.jsonl', {'type': 'research_preregistered', 'iteration_id': FOLDER.name, 'recorded_at': now(), 'is_summary': True,
        'summary': '새 세 역할과 근거 충분성을 검토했다. 초기 parameter 기울기 계측 부재로 GPU0 연구 전용 가설을 확정했다.',
        'actual_agent_ids': IDS, 'hypothesis': ref(FOLDER / 'hypothesis.json'), 'evidence_release': ref(FOLDER / 'evidence-release.json')})
    print(json.dumps({'hypothesis_sha256': sha(FOLDER / 'hypothesis.json'), 'status': 'research_only', 'input_artifact_count': len(initial_sources)}, ensure_ascii=False))

if __name__ == '__main__':
    prepare()
