"""이번 대응 모델의 훈련 한정 상태 반응. 학습·개발성과 재평가·시험 추론 없음."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from runtime_config import Settings, atomic_json, now, sha256
from stateful_core import StatefulPortfolio, rollout

DATA_SHA = 'ac9a128660a03abb243b503134e67e302fa803d161c6b6bc247d87b89b366e49'
SEEDS = (20261010, 20261011, 20261012)


def tensor_hash(tensors):
    return hashlib.sha256(b''.join(tensors[k].numpy().tobytes() for k in sorted(tensors))).hexdigest()


def array_hash(array):
    value = np.ascontiguousarray(array)
    return hashlib.sha256(value.tobytes()).hexdigest()


def inspect_model(model, market, state):
    """좌표별 편미분이며 simplex 제약하의 거래방향 미분은 아니다."""
    tx = torch.as_tensor(market, dtype=torch.float32)
    ts = torch.as_tensor(state, dtype=torch.float32).clone().requires_grad_(True)
    output = model(tx, ts)
    with torch.no_grad():
        zero = model(tx, torch.zeros_like(ts))
        effect = (output - zero).abs().sum(1)
        scaled = ts * model.state_scale
        stock_input = torch.cat((tx, scaled[:, :30, None], scaled[:, 30:, None].transpose(1, 2).expand(-1, 30, -1)), -1)
        cash_input = torch.cat((tx.mean(1), scaled[:, 30:]), -1)
        preactivations = {'stock': model.stock[0](stock_input), 'cash': model.cash[0](cash_input)}
        saturation = {head: {'abs_preactivation_gt_2_fraction': float((z.abs() > 2).float().mean()),
                             'mean_tanh_derivative': float((1 - z.tanh().square()).mean())}
                      for head, z in preactivations.items()}
    own = []
    cash = []
    for coordinate in range(31):
        gradient = torch.autograd.grad(output[:, coordinate].sum(), ts, retain_graph=coordinate < 30)[0]
        if coordinate < 30:
            own.append(gradient[:, coordinate].abs().mean())
        cash.append(gradient[:, 30].abs().mean())
    return {'state_effect_l1_mean': float(effect.mean()), 'state_effect_l1_max': float(effect.max()),
            'first_tanh': saturation,
            'own_stock_coordinate_derivative_abs_mean': float(torch.stack(own).mean()),
            'cash_coordinate_derivative_abs_mean': float(torch.stack(cash).mean())}


def read(path):
    return json.loads(Path(path).read_text())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project-root', required=True)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    cfg = Settings(args.project_root)
    output_path = Path(args.output).resolve()
    cycle = Path(__file__).resolve().parent.parent
    if cycle not in output_path.parents or output_path.exists():
        raise ValueError('이번 반복 안의 새 출력 파일만 허용한다.')
    if sha256(cfg.data) != DATA_SHA:
        raise ValueError('사전등록 입력 SHA 불일치')
    data = dict(np.load(cfg.data, allow_pickle=False))
    train = data['train'].astype(bool)
    if int(train.sum()) != 708 or (data['target_end'][train].astype(str) >= '2024-01-01').any():
        raise ValueError('훈련708행/목표 종료시각 경계 불일치')
    torch.set_num_threads(2)
    rows = []
    bundle = {p.name: sha256(p) for p in Path(__file__).parent.glob('*.py')}
    for seed in SEEDS:
        models = {}
        inputs = {}
        initial = {}
        scalers = {}
        for arm, expected_scale in (('real', 1.), ('scale31', 31.)):
            job = cfg.job(args.run_id, f'{arm}_{seed}')
            result = read(job / 'results.json')
            audit = read(job / 'independent-audit.json')
            prereg = read(job / 'preregister.json')
            if (result['status'] != 'COMPLETED' or audit['status'] != 'PASS' or result['seed'] != seed
                    or result['epochs_completed'] != 40 or result['state_scale'] != expected_scale
                    or result['test_evaluations'] != 0 or result['selection_used_test']
                    or prereg['code_sha256'] != bundle or prereg['data_sha256'] != DATA_SHA):
                raise ValueError('대응 작업·감사·훈련·코드 계약 불일치')
            payload = torch.load(job / 'model.pt', map_location='cpu', weights_only=True)
            if payload['state_scale'] != expected_scale:
                raise ValueError('저장 모델 배율 불일치')
            model = StatefulPortfolio(state_scale=expected_scale)
            model.load_state_dict(payload['state_dict'])
            models[arm] = model.eval()
            initial[arm] = torch.load(job / 'initial-state.pt', map_location='cpu', weights_only=True)
            if tensor_hash(initial[arm]) != prereg['initial_state_sha256']:
                raise ValueError('초기 tensor 사전등록 해시 불일치')
            scalers[arm] = read(job / 'savedscaler.json')
            inputs[arm] = {name: {'path': str(job / name), 'sha256': sha256(job / name)}
                           for name in ('results.json', 'independent-audit.json', 'preregister.json',
                                        'model.pt', 'model_cpu.pt2', 'savedscaler.json', 'initial-state.pt')}
        if (initial['real'].keys() != initial['scale31'].keys()
                or any(not torch.equal(initial['real'][k], initial['scale31'][k]) for k in initial['real'])
                or scalers['real'] != scalers['scale31']):
            raise ValueError('대응 초기 tensor 또는 scaler 불일치')
        scaler = scalers['real']
        if scaler['fit_label_end'] >= '2024-01-01':
            raise ValueError('scaler 훈련 경계 위반')
        # 훈련 행만 변환한다. 나머지는 입력으로 사용하지 않는 영행이다.
        x = np.zeros_like(data['X'], dtype='float32')
        raw_train = data['X'][train].copy()
        raw_train -= np.asarray(scaler['mean'])
        raw_train /= np.asarray(scaler['scale'])
        x[train] = np.clip(raw_train, -8, 8)
        _, states, trace = rollout(models['real'], x, data, train, 'real', 'cpu')
        common_market = x[train]
        common_state = np.asarray(states, dtype='float32')
        values = {arm: inspect_model(model, common_market, common_state) for arm, model in models.items()}
        delta = values['scale31']['state_effect_l1_mean'] - values['real']['state_effect_l1_mean']
        rows.append({'seed': seed, 'train_origins': int(train.sum()), 'state_reference_arm': 'real',
                     'same_initial_tensors': True, 'initial_tensor_sha256': tensor_hash(initial['real']),
                     'common_market_shape': list(common_market.shape), 'common_state_shape': list(common_state.shape),
                     'common_market_sha256': array_hash(common_market), 'common_state_sha256': array_hash(common_state),
                     'source_end_max': str(data['source_end'][train][-1]),
                     'target_end_max': str(data['target_end'][train][-1]),
                     'state_observation_end_max': max(t for row in trace for t in row['source_times']),
                     'state_trace_sha256': hashlib.sha256(json.dumps(trace, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()).hexdigest(),
                     'values': values, 'delta_state_effect_l1_mean': delta,
                     'state_effect_increased': delta > 1e-12, 'input_artifacts': inputs})
    if sha256(cfg.data) != DATA_SHA:
        raise ValueError('입력 보존 실패')
    result = {'status': 'PASS', 'created_at': now(), 'cycle_id': cycle.name, 'run_id': args.run_id,
              'method_id': 'paired_common_train_state_sensitivity_v1', 'rows': rows,
              'all_three_state_effect_increased': all(row['state_effect_increased'] for row in rows),
              'input_data': {'path': str(cfg.data), 'sha256': DATA_SHA}, 'code_sha256': bundle,
              'new_training_jobs': 0, 'new_validation_evaluations': 0, 'new_test_evaluations': 0,
              'device': 'cpu', 'paid_api_krw': 0,
              'definitions': {'state_effect': '공통 훈련 X와 대응 real 정책의 과거 상태 s에서31출력의 절대차 합 ||f(X,s)-f(X,0)||1.',
                              'own_stock_coordinate_derivative_abs_mean': '각 행·종목의 |∂w_i/∂s_i|를708×30개에서 평균한다.',
                              'cash_coordinate_derivative_abs_mean': '각 행·31출력의 |∂w_j/∂s_cash|를708×31개에서 평균한다.',
                              'saturation': '첫 stock/cash Linear 출력의 |z|>2 비율과 평균1-tanh(z)^2를 기록한다.'},
              'limitations': ['2024 개발 선택 모델의 훈련 반응이며 미관측 일반화·인과 원인 확정이 아니다.',
                              '상태31배는 현금 통로도 확대하여 Tanh 포화와 기울기를 함께 바꾼다.',
                              '좌표별 편미분은 simplex 제약 거래방향이나 경제효과를 뜻하지 않는다.',
                              '공통 real 상태는 반사실적 비교 입력이며 scale31의 실제 보유 경로가 아니다.',
                              '민감도 증가는 성능 개선·표준화 성공이 아니다.']}
    atomic_json(output_path, result)
    print(json.dumps({'status': 'PASS', 'rows': len(rows), 'output': str(output_path)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
