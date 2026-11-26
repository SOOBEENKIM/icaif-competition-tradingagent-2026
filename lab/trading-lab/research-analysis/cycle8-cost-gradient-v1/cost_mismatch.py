"""8회 동결 모델의 훈련 한정 비용근사 진단. CPU만 사용하고 원격 파일을 쓰지 않는다.

stdout JSON을 호출자가 새 로컬 증거 파일에 저장한다. GPU 학습/주문/API/서비스
제어는 없다. 2024에서 선택된 모델을 2021~23 train708에 재추론하는 진단이다.
"""
import datetime as dt
import hashlib
import importlib.util
import json
import math
import io
from pathlib import Path

RUN = '20261011T074749Z-8'
ROOT = Path('/home/ssd-990/soobeenkim/icaif_competition_tradingagent_2026')
DATA_SHA = 'ac9a128660a03abb243b503134e67e302fa803d161c6b6bc247d87b89b366e49'
FEE = .001


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''): h.update(chunk)
    return h.hexdigest()


def read(path): return json.loads(path.read_text())


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    import numpy as np
    import torch
    torch.set_num_threads(2)
    code = ROOT / 'lab/trading-lab/service/iterations' / RUN / 'code'
    core = load('cost_diagnostic_source_core', code / 'stateful_core.py')
    auditor = load('cost_diagnostic_source_auditor', code / 'independent_audit.py')
    data_path = ROOT / 'lab/trading-lab/challenger-pilot/data.npz'
    assert sha(data_path) == DATA_SHA
    code_hashes = {p.name: sha(p) for p in code.glob('*.py')}
    input_bytes = globals()['TRAIN_INPUT_BYTES']; manifest = globals()['TRAIN_INPUT_MANIFEST']
    input_sha = hashlib.sha256(input_bytes).hexdigest()
    assert input_sha == manifest['train_input_sha256'] and manifest['source_sha256'] == DATA_SHA
    with np.load(io.BytesIO(input_bytes), allow_pickle=False) as a:
        original_rows = a['original_rows']
        assert len(original_rows) == 708
        selected = {k: a[k] for k in ('X', 'returns', 'current_open', 'calendar_index', 'decision_time', 'target_end', 'source_end')}
        assert all(str(v) < '2024-01-01' for k in ('target_end', 'source_end', 'decision_time') for v in selected[k])
        end = int(selected['calendar_index'][-1]) + 1
        # 당일 체결 비용까지만 계산한다. 최종 nextopen이나 2024 가격은 읽지 않는다.
        data = {k: a[k] for k in ('calendar_dates', 'calendar_open', 'calendar_last_close', 'calendar_last_close_time')}
        assert all(len(v) == end for v in data.values())
        data.update(selected)
    assert all(str(v)[:4] <= '2023' for v in data['calendar_dates'])
    compact_mask = np.ones(708, dtype=bool)
    jobs = ROOT / 'runs/remote' / RUN / 'workers'
    output = []
    for job in sorted(jobs.iterdir()):
        if not (job / 'results.json').exists(): continue
        result = read(job / 'results.json'); audit = read(job / 'independent-audit.json')
        assert result['run_id'] == RUN and audit['status'] == 'PASS'
        assert result['preregister']['code_sha256'] == code_hashes
        assert all(sha(job / n) == value for n, value in audit['input_sha256'].items())
        assert audit['run_id'] == result['run_id'] and audit['job_id'] == result['job_id']
        refs = {name: sha(job / name) for name in ('results.json', 'preregister.json', 'independent-audit.json', 'savedscaler.json', 'model.pt', 'model_cpu.pt2')}
        scale = float(result['state_scale']); mode = result['state_mode']
        scaler = read(job / 'savedscaler.json')
        mean = np.asarray(scaler['mean'], float); sd = np.asarray(scaler['scale'], float)
        assert scaler['clip'] == 8 and scaler['fit_label_end'] < '2024-01-01'
        fit = selected['X'].astype(float).reshape(-1, 18)
        expected = np.sqrt(fit.var(0)); expected[expected == 0] = 1
        assert np.allclose(mean, fit.mean(0), atol=1e-10, rtol=1e-9) and np.allclose(sd, expected, atol=1e-10, rtol=1e-9)
        x = selected['X'].astype('float32').copy(); x -= mean; x /= sd; x = np.clip(x, -8, 8)
        program = torch.export.load(job / 'model_cpu.pt2')
        assert auditor.actual_state_scale(program, scale) == scale
        graph = program.module()
        class FrozenGraph:
            def eval(self): return self
            def __call__(self, *args): return graph(*args)
        targets, states, trace = core.rollout(FrozenGraph(), x, data, compact_mask, mode, 'cpu')
        # 손실함수는 projection 이전 float32 graph 출력을 사용하므로 동일 입력에서 재생한다.
        given = states.astype('float32') if mode == 'real' else np.zeros((708, 31), dtype='float32')
        with torch.no_grad(): raw = graph(torch.from_numpy(x), torch.from_numpy(given))
        prices = torch.tensor(selected['current_open'], dtype=torch.float32)
        prev = torch.cat((torch.zeros_like(raw[:1, :30]), raw[:-1, :30]), 0)
        prevcash = torch.cat((torch.ones_like(raw[:1, 30:]), raw[:-1, 30:]), 0)
        relative = torch.ones_like(prices); relative[1:] = prices[1:] / prices[:-1]
        marked = prev * relative
        approx_before = marked / (prevcash + marked.sum(-1, keepdim=True)).clamp(min=1e-6)
        turn_a = (raw[:, :30] - approx_before).abs().sum(-1).numpy().astype(float)
        _, net = core.objective(raw, torch.tensor(selected['returns'], dtype=torch.float32), prices)
        reconstructed_net = (raw[:, :30] * torch.tensor(selected['returns'], dtype=torch.float32)).sum(-1) - FEE * torch.from_numpy(turn_a.astype('float32'))
        assert torch.equal(net, reconstructed_net)
        raw_np = raw.numpy().astype(float)
        previous = np.vstack((np.zeros((1, 30)), raw_np[:-1, :30]))
        previous_cash = np.r_[1., raw_np[:-1, 30]]
        rel = np.ones((708, 30)); rel[1:] = selected['current_open'][1:] / selected['current_open'][:-1]
        marks = previous * rel
        before_b = marks / np.maximum(1e-6, previous_cash[:, None] + marks.sum(1)[:, None])
        turn_b = np.abs(raw_np[:, :30] - before_b).sum(1)
        # 저장/체결 target projection 차이도 별도 항목으로 분리한다.
        turn_b_projected = np.abs(targets[:, :30] - before_b).sum(1)
        q = [0.] * 30; cash = 1e6; last = [math.nan] * 30
        calendar = data['calendar_dates'].astype(str); opens = data['calendar_open']; closes = data['calendar_last_close']
        start = int(selected['calendar_index'][0]); rows = {int(j): k for k, j in enumerate(selected['calendar_index'])}
        def mark(values):
            for a, v in enumerate(values):
                if math.isfinite(float(v)) and v > 0: last[a] = float(v)
            assert all(math.isfinite(p) and p > 0 for p in last)
        for j in range(start):
            for values in (opens[j], closes[j]):
                for a, v in enumerate(values):
                    if math.isfinite(float(v)) and v > 0: last[a] = float(v)
        records = []
        for j in range(start, end):
            mark(opens[j]); nav = cash + math.fsum(a * p for a, p in zip(q, last))
            k = rows.get(j)
            if k is not None:
                t = trace[k]
                assert np.allclose(q, t['shares'], atol=1e-7, rtol=1e-9) and math.isclose(cash, t['cash'], abs_tol=1e-5, rel_tol=1e-9)
                assert all(dt.datetime.fromisoformat(s) < dt.datetime.fromisoformat(t['decision_time']) for s in t['source_times'])
                actual_before = [a * p / nav for a, p in zip(q, last)]
                target = targets[k].tolist()
                c = math.fsum(abs(target[a] - actual_before[a]) for a in range(30))
                missing = not all(math.isfinite(float(p)) and p > 0 for p in opens[j])
                gross = fee = 0.
                if not missing:
                    lo, hi = 0., nav
                    for _ in range(60):
                        mid = (lo + hi) / 2
                        obligation = mid + FEE * math.fsum(abs(target[a] * mid - q[a] * last[a]) for a in range(30))
                        if obligation > nav: hi = mid
                        else: lo = mid
                    post = (lo + hi) / 2
                    nq = [target[a] * post / last[a] for a in range(30)]
                    gross = math.fsum(abs((nq[a] - q[a]) * last[a]) for a in range(30)); fee = FEE * gross
                    cash -= math.fsum((nq[a] - q[a]) * last[a] for a in range(30)) + fee; q = nq
                    assert cash >= -1e-7; cash = max(0., cash)
                d = gross / nav
                assert math.isclose(FEE * d, fee / nav, abs_tol=1e-15)
                records.append({'original_row_index': int(original_rows[k]), 'calendar_index': j, 'decision_time': t['decision_time'],
                                'execution_time': auditor.opened(calendar[j]).isoformat(), 'source_times': t['source_times'],
                                'turn_a_float32': float(turn_a[k]), 'turn_b_float64': float(turn_b[k]),
                                'turn_b_projected': float(turn_b_projected[k]), 'turn_c_actual_holdings': c,
                                'turn_d_exact_execution': d, 'exact_fee_fraction': fee / nav,
                                'actual_before_weight_l1_vs_approx': math.fsum(abs(actual_before[a] - before_b[k, a]) for a in range(30)),
                                'decision_vs_execution_weight_l1': math.fsum(abs(states[k, a] - actual_before[a]) for a in range(30)),
                                'global_cancel_missing_open': missing})
            mark(closes[j])
        assert len(records) == 708
        stats = {}
        def stat(name, values):
            v = np.asarray(values, float)
            stats[name] = {'mean': float(v.mean()), 'mean_abs': float(np.abs(v).mean()), 'p95_abs': float(np.quantile(np.abs(v), .95)), 'max_abs': float(np.abs(v).max()), 'sum': float(math.fsum(v.tolist()))}
        for name in ('turn_a_float32', 'turn_b_float64', 'turn_c_actual_holdings', 'turn_d_exact_execution', 'exact_fee_fraction', 'actual_before_weight_l1_vs_approx', 'decision_vs_execution_weight_l1'):
            stat(name, [v[name] for v in records])
        for name, left, right in (('a_minus_b_numeric', 'turn_a_float32', 'turn_b_float64'),
                                  ('b_minus_b_projected_projection', 'turn_b_float64', 'turn_b_projected'),
                                  ('b_projected_minus_c_holdings', 'turn_b_projected', 'turn_c_actual_holdings'),
                                  ('c_minus_d_postfee', 'turn_c_actual_holdings', 'turn_d_exact_execution'),
                                  ('fee_surrogate_minus_exact', 'turn_a_float32', 'turn_d_exact_execution')):
            values = [v[left] - v[right] for v in records]
            if name == 'fee_surrogate_minus_exact': values = [FEE * v for v in values]
            stat(name, values)
        assert all(sha(job / n) == value for n, value in refs.items())
        output.append({'job_id': result['job_id'], 'seed': result['seed'], 'state_mode': mode, 'state_scale': scale,
                       'selected_epoch': result['selected_epoch'], 'artifact_sha256': refs,
                       'training_origins': 708, 'native_sessions': end - start, 'missing_open_cancels': sum(r['global_cancel_missing_open'] for r in records),
                       'objective_net_reproduction_verified': True, 'summary': stats, 'days': records})
    assert len(output) == 9
    assert sha(data_path) == DATA_SHA and code_hashes == {p.name: sha(p) for p in code.glob('*.py')}
    report = {'status': 'COMPLETED', 'diagnostic_kind': 'frozen_train_cost_surrogate_vs_actual_drifted_holdings_v1',
              'checked_at': dt.datetime.now(dt.timezone.utc).isoformat(), 'run_id': RUN, 'source_code_sha256': code_hashes,
              'data_sha256': DATA_SHA, 'train_input_sha256': input_sha, 'input_manifest': manifest,
              'train_origins': 708, 'min_decision_time': str(selected['decision_time'][0]),
              'max_decision_time': str(selected['decision_time'][-1]), 'max_target_end': max(map(str, selected['target_end'])),
              'max_source_end': max(map(str, selected['source_end'])), 'models': output, 'paid_api_krw': 0,
              'gpu_training': False, 'closed_test_evaluations': 0, 'source_preservation_verified': True,
              'limitations': ['2024 개발지표로 선택한 동결checkpoint를train에 재추론한다. 훈련 중 각epoch 상태/기울기나 개선성과는 검증하지 않는다.',
                              '원자료 컨테이너 전체 배열 복호화 후 train만 추출한 별도 입력을 사용한다. 추출 단계의 2025바이트 미열람을 주장하지 않는다. 진단의2025시장행 추론/질문/분석은 없다.',
                              'B와C차이는priorfee/cash/목표투영/native HOLD에 의한 보유비중 재구성 차이다. C와D는postfee 고정점 차이다.',
                              '현재open은체결비용측정에만사용한다. 모델 결정상태는strictly previous 관측이다. 실제 공개시각 인증은 아니다.',
                              '추가 .001회전율정규화는수수료항과별개이며회계비용이아니다.',
                              '손실함수의비용불일치가개발성과부진의인과원인임을확정하지않는다.']}
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__': main()
