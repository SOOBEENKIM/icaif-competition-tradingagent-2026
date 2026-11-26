"""Diffolio-LV: same hierarchical attention; log returns and velocity prediction.

This is an explicitly registered adaptation, not the authors' original model.
No generated sample clipping. All transforms fit training dates only.
"""
import numpy as np
import torch
from scipy.spatial.distance import pdist
from .paper_core import Diffolio, schedule

def transform_features(z, mask=None, scaler=None):
    a = z['asset'].copy(); a[..., 0] = np.log1p(a[..., 0]); m = z['market']
    if scaler is None:
        am = a[mask].mean(axis=(0, 1, 2)); sd = a[mask].std(axis=(0, 1, 2)); sd[sd < 1e-6] = 1
        mm = m[mask].mean(axis=(0, 1)); ms = m[mask].std(axis=(0, 1)); ms[ms < 1e-6] = 1
        scaler = {'asset_mean': am.tolist(), 'asset_std': sd.tolist(), 'macro_mean': mm.tolist(), 'macro_std': ms.tolist()}
    # Smooth, invertible tail compression, not hard clipping.
    A = np.arcsinh((a - np.asarray(scaler['asset_mean'])) / np.asarray(scaler['asset_std'])).astype(np.float32)
    M = np.arcsinh((m - np.asarray(scaler['macro_mean'])) / np.asarray(scaler['macro_std'])).astype(np.float32)
    return A, M, scaler

@torch.inference_mode()
def draw(model, asset, macro, target_mean, target_std, seed, k=100):
    assert k % 2 == 0
    device = asset.device; torch.manual_seed(seed)
    base = torch.randn((k // 2, 30), device=device)
    x = torch.cat([base, -base])
    ab = schedule('D', device)
    times = np.unique(np.linspace(999, 0, 50).astype(int))[::-1]
    ctx = model.context(asset, macro); model.eval()
    for pos, t in enumerate(times):
        v, _ = model(x, torch.full((k,), int(t), device=device), context=ctx)
        alpha, sigma = ab[t].sqrt(), (1 - ab[t]).sqrt()
        clean = alpha * x - sigma * v
        eps = sigma * x + alpha * v
        x = clean if pos == len(times) - 1 else ab[times[pos + 1]].sqrt() * clean + (1 - ab[times[pos + 1]]).sqrt() * eps
    log_returns = x.cpu().numpy().astype(float) * target_std + target_mean
    simple = np.expm1(log_returns)
    if not np.isfinite(simple).all() or (simple <= -1).any(): raise FloatingPointError('Invalid generated return')
    return simple

def scores(samples, y):
    # Antithetic draws are dependent; these are descriptive sample scores.
    energy = np.linalg.norm(samples - y, axis=1).mean() - .5 * pdist(samples).mean()
    crps = np.abs(samples - y).mean() - .5 * np.abs(samples[:, None] - samples[None, :]).mean(axis=(0, 1))
    lo, hi = np.quantile(samples, [.05, .95], axis=0)
    return {'ES': float(energy), 'CRPS': float(crps.mean()), 'MSE': float(np.mean((samples.mean(axis=0) - y) ** 2)), 'MAE': float(np.mean(np.abs(samples.mean(axis=0) - y))), 'coverage90': float(((y >= lo) & (y <= hi)).mean()), 'width90': float((hi - lo).mean()), 'sample_std': float(samples.std(axis=0).mean()), 'minimum': float(samples.min()), 'maximum': float(samples.max()), 'invalid': int((samples <= -1).sum())}
