import argparse, json, math, time, os
import numpy as np
import torch
from sklearn.covariance import ledoit_wolf
from common import H, Budget, Heavy, write, read, sha
from diffolio import Diffolio, transform_features, draw, scores, schedule

def fit(seed, stage):
    p = H / 'fits' / f'{stage}_{seed}'
    if (p / 'completed.json').exists():
        c = json.loads((p / 'completed.json').read_text()); assert sha(p / 'checkpoint.pt') == c['checkpoint_sha256']; return
    if p.exists(): raise FileExistsError('Inspect partial fit before resume: ' + str(p))
    Budget().use('fits', identity=f'{stage}_{seed}'); p.mkdir(parents=True)
    if not torch.backends.mps.is_available():raise RuntimeError('Matched MPS backend required; do not silently fall back to CPU')
    device = torch.device('mps')
    torch.set_num_threads(4)
    if device.type == 'mps': torch.mps.set_per_process_memory_fraction(.45)
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    z = np.load(H / 'features_factor_asof.npz'); y = np.load(H / 'labels.npz')['target1']
    days = z['days']; end = np.concatenate([days[1:], np.array(['9999-12-31'])])
    cutoff = '2023-09-29' if stage == 'development' else '2024-12-31'
    mask = (days >= '2021-01-01') & (days <= cutoff) & (end <= cutoff) & z['valid'] & np.isfinite(y).all(axis=1)
    A, M, sc = transform_features(z, mask=mask)
    ids = np.flatnonzero(mask)
    target = np.log1p(y); tm = target[mask].mean(axis=0); ts = target[mask].std(axis=0)
    assert ts.min() > 1e-6
    sc.update(target_mean=tm.tolist(), target_std=ts.tolist(), train_rows=len(ids), max_label_end=str(end[mask][-1]), feature_fit_maxdate=str(days[mask][-1]), target='next-R1 log(open_next/open_current)')
    C = [torch.from_numpy(A).to(device), torch.from_numpy(M).to(device)]
    Y = torch.tensor((target - tm) / ts, dtype=torch.float32, device=device)
    traincov = np.cov(np.log1p(z['history'][mask][:, -1]).T, ddof=1)
    correlations = []
    for hist in z['history'][:, -63:]:
        hist = np.log1p(hist); _, intensity = ledoit_wolf(hist)
        cov = (1 - intensity) * np.cov(hist.T) + intensity * traincov
        std = np.sqrt(np.diag(cov)); correlations.append(cov / np.outer(std, std))
    corr = torch.tensor(np.asarray(correlations), dtype=torch.float32, device=device)
    model = Diffolio().to(device)
    # Zero velocity head starts at a finite train-scaled Gaussian distribution.
    torch.nn.init.zeros_(model.decode.weight); torch.nn.init.zeros_(model.decode.bias)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=.01)
    ab = schedule('D', device)
    max_steps = 12000 if stage == 'development' else read('freeze.json')['steps'][str(seed)]
    valid = np.flatnonzero((days >= '2023-10-01') & (end <= '2023-12-31') & z['valid'] & np.isfinite(y).all(axis=1))
    valid = valid[np.unique(np.linspace(0, len(valid) - 1, 16).astype(int))]
    best = float('inf'); best_step = None; stale = 0; logs = []; validations = []; started = time.monotonic()
    write(f'fits/{stage}_{seed}/started.json', {'pid':os.getpid(),'seed': seed, 'stage': stage, 'device': str(device), 'training_rows': len(ids), 'cutoff': cutoff, 'steps_max': max_steps, 'scaler': sc, 'model_source': sha(H / 'paper_core.py'), 'trainer_source': sha(__file__)})
    with Heavy():
        for step in range(1, max_steps + 1):
            if step % 50 == 0: Budget().check_time()
            if time.monotonic() - started > 3600: raise TimeoutError('Fit one-hour limit')
            ii = rng.choice(ids, size=64, replace=True)
            x0 = Y[ii]; t = torch.randint(0, 1000, (64,), device=device); eps = torch.randn_like(x0)
            a = ab[t, None].sqrt(); b = (1 - ab[t, None]).sqrt()
            xt = a * x0 + b * eps; truth = a * eps - b * x0
            model.train(); pred, att = model(xt, t, C[0][ii], C[1][ii])
            mse = (pred - truth).square().mean(); reg = -torch.nn.functional.cosine_similarity(att, corr[ii], dim=-1).mean()
            loss = mse + .05 * reg
            opt.zero_grad(set_to_none=True); loss.backward(); norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            if not torch.isfinite(loss) or not torch.isfinite(norm): raise FloatingPointError('Nonfinite training')
            lr = 1e-4 * min(1., step / 500) * .5 * (1 + math.cos(math.pi * max(0, step - 500) / 11500))
            for g in opt.param_groups: g['lr'] = lr
            opt.step()
            if step % 250 == 0:
                logs.append({'step': step, 'velocity_mse': float(mse.detach().cpu()), 'correlation_loss': float(reg.detach().cpu()), 'loss': float(loss.detach().cpu()), 'seconds': time.monotonic() - started})
                write(f'fits/{stage}_{seed}/training_log.json', logs)
                print(json.dumps({'fit': f'{stage}_{seed}', **logs[-1]}), flush=True)
            if stage == 'development' and step % 1000 == 0:
                Budget().use('origins', len(valid), f'validation_{seed}_{step}')
                cpu_rng = torch.get_rng_state()
                gpu_rng = torch.mps.get_rng_state() if device.type=='mps' else None
                ss = [scores(draw(model, C[0][j:j+1], C[1][j:j+1], tm, ts, seed + 777, k=64), y[j]) for j in valid]
                torch.set_rng_state(cpu_rng)
                if gpu_rng is not None: torch.mps.set_rng_state(gpu_rng)
                score = float(np.mean([s['ES'] for s in ss])); row = {'step': step, 'ES': score, 'other': {k: float(np.mean([s[k] for s in ss])) for k in ss[0]}, 'dates': days[valid].tolist()}; validations.append(row)
                write(f'fits/{stage}_{seed}/validation.json', validations)
                if score < best:
                    best = score; best_step = step; stale = 0
                    torch.save({'model': {k: v.detach().cpu() for k, v in model.state_dict().items()}, 'scale': sc, 'seed': seed, 'step': step, 'target': 'logreturn', 'prediction': 'velocity'}, p / 'checkpoint.pt')
                else: stale += 1
                print(json.dumps({'validation': f'{stage}_{seed}', 'step': step, 'ES': score, 'best_step': best_step, 'stale': stale}), flush=True)
                if step >= 4000 and stale >= 3: break
        if stage == 'final':
            best_step = step
            torch.save({'model': {k: v.detach().cpu() for k, v in model.state_dict().items()}, 'scale': sc, 'seed': seed, 'step': step, 'target': 'logreturn', 'prediction': 'velocity'}, p / 'checkpoint.pt')
        write(f'fits/{stage}_{seed}/completed.json', {'seed': seed, 'stage': stage, 'updates_executed': step, 'selected_step': best_step, 'validation_ES': best if stage == 'development' else None, 'training_rows': len(ids), 'seconds': time.monotonic()-started, 'device': str(device), 'scaler': sc, 'checkpoint_sha256': sha(p/'checkpoint.pt')})
        Budget().duration('fit', time.monotonic() - started, f'{stage}_{seed}')
        print('FIT_COMPLETE', stage, seed, best_step, flush=True)

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('stage', choices=['development', 'final']); p.add_argument('seed', type=int); a = p.parse_args(); fit(a.seed, a.stage)
