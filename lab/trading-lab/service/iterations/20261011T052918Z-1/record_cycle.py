"""주 에이전트의 반복 기록 도우미. 감독기 상태·증거 파일은 수정하지 않는다."""
from pathlib import Path
import datetime, fcntl, hashlib, json, os

ROOT = Path('/home/ssd-990/soobeenkim/icaif_competition_tradingagent_2026')
LAB = ROOT / 'lab/trading-lab'
FOLDER = Path(__file__).resolve().parent
CID = FOLDER.name
SOURCE = LAB / 'remote-verification/cuda-graph-environment/workers/wider_policy_seed_20261010'
ROLES = ('model_strategy', 'rules_reviewer', 'validation_reviewer')

def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def read(path):
    return json.loads(Path(path).read_text())

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()

def artifact(path):
    path = Path(path).resolve()
    path.relative_to(ROOT)
    return {'path': str(path), 'sha256': sha(path)}

def atomic(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + '.' + str(os.getpid()) + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, path)

def append(name, value):
    with (LAB / 'service' / name).open('a') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')
        f.flush()
        os.fsync(f.fileno())

def jobs():
    values = []
    for arm, weight in [('control', '0'), ('regularized', '0.001')]:
        for gpu, seed in enumerate([20261010, 20261011, 20261012]):
            job = arm + '_seed_' + str(seed)
            argv = ['env', 'TRADING_PROJECT_ROOT=' + str(ROOT),
                    'TRADING_TURNOVER_REGULARIZATION=' + weight, 'PYTHONDONTWRITEBYTECODE=1',
                    str(ROOT / '.venv/bin/python'), str(LAB / 'remote-runtime/launch_job.py'),
                    '--run-id', CID, '--job-id', job, '--seed', str(seed), '--penalty', '0.001',
                    '--gpu', str(gpu), '--mode', 'fit', '--max-epochs', '40', '--max-seconds', '600',
                    '--code-dir', str(FOLDER / 'code')]
            values.append({'arm': arm, 'seed': seed, 'job_id': job, 'gpu': gpu,
                           'turnover_regularization': float(weight), 'command_argv': argv})
    return values

def initial():
    h = {
        'iteration_id': CID, 'status': 'research_only', 'created_at': now(),
        'hypothesis': '동일 wider 모델의 목표비중 변동이 큰 관측을 근거로, 순수익·분산·정확 평가비용은 고정하고 학습 효용에만 λ=0.001의 평균 회전율 벌점을 추가하면 λ=0 대조보다 세 대응 시드의 2024 정확 회전율과 목표비중 변화가 감소한다.',
        'failure_evidence': [artifact(SOURCE / n) for n in ['results.json', 'independent-audit.json', 'ledger.json', 'surrogate_discrepancy.json', 'architecture-lineage.json']],
        'changed_component': '학습 효용의 단일 추가 회전율 정규화 계수 λ: 0 대 0.001. 두 arm의 넓은 구조 복원은 공통 기준 맞춤이며 독립 실험요인이 아니다.',
        'development_period': '2024', 'closed_test_periods': ['2025'],
        'control_set': ['동일 wider 모델·동일 seed·λ=0', '같은 계좌의 30종목+현금 균등 equal31', '같은 계좌의 현금'],
        'seeds': [20261010, 20261011, 20261012],
        'budget': {'max_epochs': 40, 'max_seconds': 600, 'max_gpus': 3, 'max_jobs': 6},
        'execution_plan': jobs(),
        'preregistration': {
            'status': '사전등록 중', 'primary_seed': 20261010,
            'training': {'samples': 708, 'last_label_end': '2023-12-29T14:30:00+00:00', 'checkpoint_reuse': False},
            'development': {'samples': 251, 'first_origin': '2024-01-02T14:10:00+00:00', 'last_label_end': '2024-12-31T14:30:00+00:00'},
            'formula': 'net=sum(weights*returns)-0.001*turnover; utility=mean(net)-2.5*var(net)-λ*mean(turnover)',
            'unit': 'fraction', 'evaluation_fee': 0.001, 'initial_nav_usd': 1000000,
            'gpu_memory_max_mib_per_device': 24576,
            'validation_check_epochs': [5, 10, 20, 30, 40],
            'checkpoint_selection': '기존 고정 Sharpe·수익·낙폭·회전율 사전순과 연속 두 번 비개선 조기종료를 두 arm 동일 적용. 공식 종합 순위나 새 평가목표를 뜻하지 않음.',
            'mechanism_support': '세 대응 시드 모두 λ=0 대비 정확 회전율과 초기 이후 일별 stock 목표 L1 변화가 감소하는지 확인한다. 허용오차1e-12.',
            'performance_rule': '수익·Sharpe 증가, 낙폭·회전율 감소 방향을 전부 공개. equal31 네 지표 비열세·하나 이상 우위만 improved=true. 일부 개선은 상충 후보.',
            'stop_conditions': ['전체 반복1800초·작업600초·40epoch 상한', '새 실행 전 감사·최종 검토를 위한300초 잔여 예산 확보', '원본 해시 불일치 또는 잔여 worker면 후속 실행 중지', '독립 검토 미완료·학습 실패·누락은 실패 또는 부분완료로 기록하며 임의 추가 시드나 재탐색 금지'],
            'input_artifacts': [artifact(LAB / 'challenger-pilot/data.npz'), artifact(LAB / 'challenger-pilot/data-manifest.json'), artifact(ROOT / 'source/ICAIF2026/data/raw/hourly_market_data_2021_2026.parquet')],
            'common_model_source': artifact(LAB / 'service/iterations/cuda_graph_environment_v1/code/model_core.py'),
            'initialization': '시드별 새 초기화. 같은 seed에서 동일 구조·초기화·optimizer를 두 arm에 사용. 이전 checkpoint 사용 없음.',
            'code_hashes': None
        },
        'observations': {'source_turnover': 0.06284865212481382, 'equal31_turnover': 0.01509218442320288,
                         'source_fees_usd': 17741.83143414314, 'equal31_fees_usd': 4124.310740032874,
                         'source_mean_cash_weight': 0.0327897, 'source_mean_target_l1_change': 0.0620641,
                         'source_fallback_count': 0, 'source_missing_execution_count': 0,
                         'surrogate_mean_abs_return_difference': 4.688160512899606e-7},
        'interpretation': '높은 회전율만으로 비용계수나 모델 크기를 원인으로 확정하지 않는다. 자료·목적·회계 중 목표변동과 거래의 관측 연결을 검증한다. 근사차이 보고서는 기존 독립 감사 범위 밖이다.',
        'limitations': ['2024 일별 개발 진단이며 공식7라운드·경쟁자 순위·미관측 일반화가 아님', '2026 배포 archive는 과거 당시 버전·수신시각·bar 의미·corporate action 정합성을 증명하지 않음', '2025는 기존 노출을 유지하는 닫힌 진단 구간이며 이번 새 평가·추론·선택은0', '회전율은 일평균 매수+매도 notional/NAV이며 누적 회전율과 구분', '새 자료·외부 혼합 캐시·기존 전체자료 checkpoint 사용 없음']
    }
    atomic(FOLDER / 'hypothesis.json', h)
    append('events.jsonl', {'type': 'parent_preregistration', 'iteration_id': CID, 'timestamp': now(), 'summary': '세 역할 검토에 따라 λ 정규화 단일 가설과 대응6작업 사전등록 중. 구현과 해시 동결·검토 후에만 실행.', 'artifact': artifact(FOLDER / 'hypothesis.json')})
    print(json.dumps({'hypothesis': artifact(FOLDER / 'hypothesis.json'), 'jobs': len(jobs())}, ensure_ascii=False))

if __name__ == '__main__':
    initial()
