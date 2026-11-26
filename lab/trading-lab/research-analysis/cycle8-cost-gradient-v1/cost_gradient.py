"""훈련 출력에서 비용의 이전 행 gradient 통로만 제거했을 때 국소 기울기 비교.

동일 수치 손실/동일 frozen 출력에서의 기작 진단이다. 모델 재학습과 성과 증명은 아니다.
"""
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    import numpy as np
    import torch
    torch.set_num_threads(2)
    root = Path('/home/ssd-990/soobeenkim/icaif_competition_tradingagent_2026')
    run = '20261011T074749Z-8'; code = root / 'lab/trading-lab/service/iterations' / run / 'code'
    spec = importlib.util.spec_from_file_location('frozen_core_gradient', code / 'stateful_core.py')
    core = importlib.util.module_from_spec(spec); spec.loader.exec_module(core)
    hashes = {p.name: sha(p) for p in code.glob('*.py')}
    b = globals()['TRAIN_INPUT_BYTES']; manifest = globals()['TRAIN_INPUT_MANIFEST']
    assert hashlib.sha256(b).hexdigest() == manifest['train_input_sha256']
    with np.load(io.BytesIO(b), allow_pickle=False) as a: data = {k: a[k] for k in a.files}
    assert len(data['X']) == 708 and max(map(str, data['target_end'])) < '2024-01-01'
    mask = np.ones(708, bool); rows = []
    def relative_metrics(a, b):
        # 기울기 값은 유지하고, strided float32 reduction의 축약오차만 피한다.
        a, b = a.detach().double().contiguous(), b.detach().double().contiguous()
        diff = a - b; den = float(torch.linalg.vector_norm(a))
        return {'norm_original': den, 'norm_detached': float(torch.linalg.vector_norm(b)),
                'norm_difference': float(torch.linalg.vector_norm(diff)),
                'relative_l2_difference': float(torch.linalg.vector_norm(diff)) / den if den else None,
                'cosine': float(torch.nn.functional.cosine_similarity(a.reshape(1, -1), b.reshape(1, -1))),
                'sign_change_fraction': float(((a * b) < 0).double().mean()),
                'max_abs_difference': float(diff.abs().max())}
    for job in sorted((root / 'runs/remote' / run / 'workers').iterdir()):
        if not (job / 'results.json').exists(): continue
        result = json.loads((job / 'results.json').read_text()); assert result['preregister']['code_sha256'] == hashes
        s = json.loads((job / 'savedscaler.json').read_text())
        x = data['X'].astype('float32').copy(); x -= np.asarray(s['mean']); x /= np.asarray(s['scale']); x = np.clip(x, -8, 8)
        graph = torch.export.load(job / 'model_cpu.pt2').module()
        class Callable:
            def eval(self): return self
            def __call__(self, *args): return graph(*args)
        _, states, _ = core.rollout(Callable(), x, data, mask, result['state_mode'], 'cpu')
        given = states.astype('float32') if result['state_mode'] == 'real' else np.zeros((708, 31), dtype='float32')
        with torch.no_grad(): frozen = graph(torch.from_numpy(x), torch.from_numpy(given)).detach()
        y = torch.tensor(data['returns'], dtype=torch.float32); prices = torch.tensor(data['current_open'], dtype=torch.float32)
        original = frozen.clone().requires_grad_(True)
        loss_original, _ = core.objective(original, y, prices)
        gradient_original = torch.autograd.grad(loss_original, original)[0]
        detached = frozen.clone().requires_grad_(True)
        prior = torch.cat((torch.zeros_like(detached[:1, :30]), detached[:-1, :30]), 0)
        cash = torch.cat((torch.ones_like(detached[:1, 30:]), detached[:-1, 30:]), 0)
        relative = torch.ones_like(prices); relative[1:] = prices[1:] / prices[:-1]
        marked = prior * relative
        before = (marked / (cash + marked.sum(-1, keepdim=True)).clamp(min=1e-6)).detach()
        turnover = (detached[:, :30] - before).abs().sum(-1)
        net = (detached[:, :30] * y).sum(-1) - .001 * turnover
        loss_detached = -(net.mean() - 2.5 * net.var(unbiased=False) - .001 * turnover.mean()) * 10000.
        assert torch.equal(loss_original.detach(), loss_detached.detach())
        gradient_detached = torch.autograd.grad(loss_detached, detached)[0]
        # 총손실뿐 아니라 비용/정규화 gradient 자체를 별도로 비교한다.
        current = frozen.clone().requires_grad_(True)
        p = torch.cat((torch.zeros_like(current[:1, :30]), current[:-1, :30]), 0)
        c = torch.cat((torch.ones_like(current[:1, 30:]), current[:-1, 30:]), 0)
        m = p * relative; u = m / (c + m.sum(-1, keepdim=True)).clamp(min=1e-6)
        cost_original = ((current[:, :30] - u).abs().sum(-1)).mean()
        cost_detached = ((current[:, :30] - u.detach()).abs().sum(-1)).mean()
        cg = torch.autograd.grad(cost_original, current, retain_graph=True)[0]
        dg = torch.autograd.grad(cost_detached, current)[0]
        rows.append({'job_id': result['job_id'], 'seed': result['seed'], 'state_scale': result['state_scale'],
                     'state_mode': result['state_mode'], 'model_export_sha256': sha(job / 'model_cpu.pt2'),
                     'results_sha256': sha(job / 'results.json'), 'scaler_sha256': sha(job / 'savedscaler.json'),
                     'loss_value': float(loss_original.detach()), 'loss_values_identical': True,
                     'total_output_gradient': relative_metrics(gradient_original[:, :30], gradient_detached[:, :30]),
                     'turnover_output_gradient': relative_metrics(cg[:, :30], dg[:, :30]),
                     'cash_gradient_original_l2': float(torch.linalg.vector_norm(gradient_original[:, 30].double().contiguous())),
                     'cash_gradient_detached_l2': float(torch.linalg.vector_norm(gradient_detached[:, 30].double().contiguous()))})
    assert len(rows) == 9 and hashes == {p.name: sha(p) for p in code.glob('*.py')}
    print(json.dumps({'status': 'COMPLETED', 'method': 'frozen_output_gradient_prev_target_vs_detached_drifted_before_v1',
                      'run_id': run, 'train_input_sha256': manifest['train_input_sha256'], 'source_code_sha256': hashes,
                      'training_rows': 708, 'models': rows, 'gpu_training': False, 'paid_api_krw': 0,
                      'closed_test_evaluations': 0, 'limitations': ['2024선택checkpoint의train2021~23출력에서측정한국소gradient이다.',
                      '31softmax출력 좌표에대한gradient이며 parameter update·학습경로·개발성과의변화는검증하지않는다.',
                      '이전row 통로를끊으면정책목적자체의gradient가바뀐다. 기존통로가오류라는증거는아니며 detachedstate대조가설일뿐이다.',
                      'fullcontainer추출바이트접근은있었으나진단입력은별도train708만이다.']}, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__': main()
