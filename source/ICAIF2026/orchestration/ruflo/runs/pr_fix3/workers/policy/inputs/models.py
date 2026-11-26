"""Original proposal implementation. Importing this module never fits a model.

ReCAP_borrowed_frozen_supervised_gate_variant: chronological regime labels
replace the paper's RL gate objective. This is NOT a full paper reproduction.
All fitting is explicitly invoked by the director; no evaluation or accounts here.
"""
from pathlib import Path
import copy
import hashlib
import json
import signal
import sys
import threading
import time
from contextlib import contextmanager

import common

# Preserved prototype dependency directory only; never import local_agent.
_DEPS = Path(common.PROTOTYPE) / 'deps'
if _DEPS.is_dir():
    sys.path.insert(0, str(_DEPS))
import numpy as np
import torch
from torch import nn
from torch.func import functional_call
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.torch_layers import FlattenExtractor
import engine

torch.set_num_threads(2)
torch.set_default_dtype(torch.float32)
VARIANT = 'ReCAP_borrowed_frozen_supervised_gate_variant'
IMPLEMENTATION_PROPOSAL_INPUT_DIGEST = 'd8e802ab59ac958287f57d1a9904e22978eb45f908b4270340cd20a75918be43'


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _state_hash(state):
    h = hashlib.sha256()
    for key, value in sorted(state.items()):
        a = value.detach().cpu().contiguous().numpy()
        h.update(key.encode()); h.update(str(a.dtype).encode())
        h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()


def _directory(tag, create=False):
    if not isinstance(tag, str) or not tag or Path(tag).name != tag or tag in ('.', '..'):
        raise ValueError('tag must be one path component')
    path = Path(common.HERE) / 'models' / tag
    if create:
        path.mkdir(parents=True, exist_ok=False)
    return path


def _days(data):
    days = np.asarray(data.days).astype(str)
    cutoff = str(data.cutoff)
    rows = np.flatnonzero((days >= '2021-01-01') & (days <= cutoff))
    if not len(rows):
        raise ValueError('No training rows')
    return days, rows


def _identity(data):
    days, rows = _days(data)
    h = hashlib.sha256()
    # Only training slices; holdout mutations cannot change resume identity.
    for name in ('raw_features', 'features', 'market', 'market_scaled', 'valid', 'lastclose'):
        a = np.ascontiguousarray(np.asarray(getattr(data, name))[rows])
        h.update(name.encode()); h.update(str(a.shape).encode())
        h.update(str(a.dtype).encode()); h.update(a.tobytes())
    daily = np.asarray(data.daily)[rows]
    values = np.asarray(data.r.values)
    labels = np.asarray(data.r.days).astype(str)
    train = (labels >= '2021-01-01') & (labels <= str(data.cutoff))
    h.update(np.ascontiguousarray(values[train]).tobytes())
    h.update(np.ascontiguousarray(daily).tobytes())
    h.update(json.dumps(days[rows].tolist()).encode())
    h.update(json.dumps(list(data.starts_for(str(days[rows[0]]), str(days[rows[-1]]))), default=int).encode())
    cfg = getattr(data.r, 'cfg', {})
    return {'cutoff': str(data.cutoff), 'training_data_sha256': h.hexdigest(),
            'models_code_sha256': _hash(__file__),
            'engine_code_sha256': _hash(engine.__file__),
            'common_code_sha256': _hash(common.__file__),
            'replay_code_sha256': _hash(sys.modules[type(data.r).__module__].__file__),
            'clock_config': json.loads(json.dumps(cfg, default=str)),
            'torch_version': str(torch.__version__), 'sb3_version': __import__('stable_baselines3').__version__,
            'implementation_proposal_input_digest': IMPLEMENTATION_PROPOSAL_INPUT_DIGEST, 'approved_core_review_identity': hashlib.sha256(json.dumps({n:json.loads((Path(common.HERE)/'code_review_approved.json').read_text())['code'][n] for n in ['engine.py','models.py','common.py']},sort_keys=True).encode()).hexdigest()}


def _starts(data, lo, hi):
    starts = [int(s) for s in data.starts_for(lo, hi)]
    if not starts:
        raise ValueError('No eligible whole 16-day training episodes')
    days = np.asarray(data.days).astype(str)
    for s in starts:
        if s < 0 or s + 15 >= len(days) or not (lo <= days[s] <= days[s+15] <= hi <= str(data.cutoff)):
            raise ValueError('Episode exceeds training segment')
    return starts


def _reward_date(data, starts):
    return max(str(data.days[s + 15]) for s in starts)


@contextmanager
def _deadline():
    # A hard wall deadline must cover gradient updates too, not just callbacks.
    if threading.current_thread() is not threading.main_thread() or not hasattr(signal, 'setitimer'):
        raise RuntimeError('Fits require main-thread POSIX hard deadline support')
    old_handler = signal.getsignal(signal.SIGALRM)
    old_timer = signal.getitimer(signal.ITIMER_REAL)
    if old_timer[0] != 0:
        raise RuntimeError('Director must enforce cycle deadline via supervisor, not SIGALRM')
    def expired(signum, frame):
        raise TimeoutError('1800-second fit deadline')
    signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, 1800)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old_handler)


class _ExactSteps(BaseCallback):
    def __init__(self, steps):
        super().__init__(); self.steps = int(steps)
    def _on_step(self):
        return self.num_timesteps < self.steps


def _fit(model, steps, budget):
    begin = time.monotonic()
    try:
        with _deadline():
            model.learn(total_timesteps=steps, reset_num_timesteps=True,
                        callback=_ExactSteps(steps), progress_bar=False)
        if model.num_timesteps != steps:
            raise RuntimeError('Exact rollout step contract violated')
        return time.monotonic() - begin
    finally:
        pass  # Whole child compute is pre-reserved and settled once by run_cycle supervisor.


def _actor(policy):
    if not isinstance(policy.features_extractor, FlattenExtractor):
        raise ValueError('Expected unnormalized flat 331-observation MlpPolicy')
    return nn.Sequential(copy.deepcopy(policy.mlp_extractor.policy_net),
                         copy.deepcopy(policy.action_net)).cpu().float().eval()


def _freeze(module):
    module.eval()
    for p in module.parameters():
        p.requires_grad_(False)
    return module


def _observation(obs):
    obs = np.asarray(obs, dtype=np.float32)
    if obs.shape != (331,) or not np.isfinite(obs).all():
        raise ValueError('Expected finite 331-element own-account observation')
    return torch.from_numpy(obs.copy()).unsqueeze(0)


def _weights(action):
    fn = getattr(engine, 'weights', None)
    if fn is None:
        fn = engine.PortfolioEnv.weights
    return np.asarray(fn(action), dtype=np.float64)


class Policy:
    forward_cost = 1
    def __init__(self, model, metadata, artifact):
        self.model = model
        _freeze(model.policy)
        self.metadata = metadata
        self.artifact = Path(artifact)
    def target(self, obs, market_scaled):
        x = _observation(obs)
        with torch.no_grad():
            action, _, _ = self.model.policy(x, deterministic=True)
        return _weights(np.clip(action[0].cpu().numpy(), -4, 4))


def _save_ppo(model, path, data, starts, seed, steps, elapsed, kind):
    model.save(str(path / 'ppo.zip'))
    meta = {'kind': kind, 'identity': _identity(data), 'seed': int(seed),
            'actual_steps': int(model.num_timesteps), 'requested_steps': steps,
            'elapsed_seconds': elapsed, 'max_train_reward_date': _reward_date(data, starts),
            'episode_starts': starts, 'checkpoint_sha256': _hash(path / 'ppo.zip'),
            'policy_state_sha256': _state_hash(model.policy.state_dict()),
            'partial_rollout_discarded': steps % 512,
            'partial_rollout_note': 'Callback stops at exact step; final incomplete buffer is not optimized.',
            'checkpoint_selection': 'last completed fixed-budget fit; no holdout selection',
            'device': 'cpu', 'dtype': 'float32', 'threads': 2}
    common.dump(path / 'metadata.json', meta)
    return meta


def fit_base(data, seed, budget, tag, steps=200000):
    if steps != 200000:
        raise ValueError('Base fit requires exactly 200000 steps')
    days, rows = _days(data)
    starts = _starts(data, str(days[rows[0]]), str(days[rows[-1]]))
    path = _directory(tag, create=True)
    budget.use('fits', 1)  # before every actual fit attempt; no refunds
    env = engine.PortfolioEnv(data, starts=starts)
    try:
        model = PPO('MlpPolicy', env, seed=int(seed), device='cpu',
                    policy_kwargs={'net_arch': {'pi': [64, 64], 'vf': [64, 64]}},
                    n_steps=512, batch_size=128, n_epochs=5, learning_rate=0.0003,
                    gamma=0.99, gae_lambda=0.95, clip_range=0.2, verbose=0)
        elapsed = _fit(model, steps, budget)
        meta = _save_ppo(model, path, data, starts, seed, steps, elapsed, 'basic_PPO')
        return Policy(model, meta, path)
    finally:
        env.close()


def _regimes(data):
    days, train_rows = _days(data)
    market = np.asarray(data.market, dtype=np.float64)
    rows = train_rows[np.asarray(data.valid, dtype=bool)[train_rows] & np.isfinite(market[train_rows]).all(axis=1)]
    if len(rows) < 60:
        raise ValueError('CUSUM requires at least 60 valid daily training rows')
    reference = market[rows]
    mean = reference.mean(axis=0)
    scale = reference.std(axis=0, ddof=0)
    scale = np.where(scale > 1e-12, scale, 1.0)
    z = (reference - mean) / scale
    positive = np.zeros(3); negative = np.zeros(3)
    cuts = [0]
    for i, x in enumerate(z):
        positive = np.maximum(0, positive + x - 0.5)
        negative = np.minimum(0, negative + x + 0.5)
        if (np.max(positive) >= 8 or np.min(negative) <= -8) and i + 1 - cuts[-1] >= 60 and len(rows) - i - 1 >= 60 and len(cuts) < 3:
            cuts.append(i + 1); positive.fill(0); negative.fill(0)
    cuts.append(len(rows))
    labels = np.empty(len(rows), dtype=np.int64)
    segments = []
    for j, (a, b) in enumerate(zip(cuts[:-1], cuts[1:])):
        labels[a:b] = j
        lo = str(days[train_rows[0]]) if j == 0 else str(days[rows[a]])
        hi = str(days[rows[b]]) if b < len(rows) else str(days[train_rows[-1]])
        # Boundary day belongs only to the next segment.
        if b < len(rows):
            hi = str(days[int(rows[b]) - 1])
        segments.append({'label': j, 'lo': lo, 'hi': hi, 'valid_train_rows': b-a})
    return rows, labels, segments, {'mean': mean.tolist(), 'scale': scale.tolist(),
        'reference_maxdate': str(days[rows[-1]]), 'kappa': .5, 'h': 8,
        'minimum_daily_rows': 60, 'maximum_regimes': 3,
        'signal': 'two-sided componentwise vol35/corr35/trend35; any threshold crossing',
        'reference': 'fixed complete training-only reference; segmentation is offline training-only'}


class RecapPolicy:
    forward_cost = 1
    def __init__(self, actor, deltas, gate, metadata, artifact):
        self.actor = _freeze(actor)
        self.deltas = [{k: v.detach().cpu().float().clone() for k, v in d.items()} for d in deltas]
        self.gate = _freeze(gate)
        self.metadata = metadata; self.artifact = Path(artifact)
        self.base_parameters = {k: p.detach().clone() for k, p in actor.named_parameters()}
    def target(self, obs, market_scaled):
        x = _observation(obs)
        state = np.asarray(market_scaled, dtype=np.float32)
        if state.shape != (3,) or not np.isfinite(state).all():
            raise ValueError('Expected finite train-scaled 3-element market state')
        with torch.no_grad():
            alpha = self.gate(torch.from_numpy(state.copy()).unsqueeze(0)).softmax(dim=-1)[0]
            composed = {key: value + sum(alpha[j] * self.deltas[j][key] for j in range(len(self.deltas)))
                        for key, value in self.base_parameters.items()}
            action = functional_call(self.actor, composed, (x,), strict=True)
        return _weights(np.clip(action[0].cpu().numpy(), -4, 4))


def fit_recap(data, base, seed, budget, tag):
    if base.metadata['identity'] != _identity(data):
        raise ValueError('Base training identity mismatch')
    rows, labels, segments, cusum = _regimes(data)
    all_starts = [_starts(data, s['lo'], s['hi']) for s in segments]
    path = _directory(tag, create=True)
    actor = _actor(base.model.policy)
    deltas = []; difference_log = []; fits = []
    # Save a self-contained frozen base; never rely on a mutable external path.
    base.model.save(str(path / 'base.zip'))
    for j, starts in enumerate(all_starts):
        part = path / ('regime_%d' % j); part.mkdir()
        budget.use('fits', 1)
        env = engine.PortfolioEnv(data, starts=starts)
        try:
            model = PPO.load(str(path / 'base.zip'), env=env, device='cpu')
            model.set_random_seed(int(seed) + j)
            for p in model.policy.parameters():
                p.requires_grad_(True)
            elapsed = _fit(model, 30000, budget)
            fits.append(_save_ppo(model, part, data, starts, int(seed)+j, 30000, elapsed, 'regime_finetune'))
            tuned = _actor(model.policy)
            delta = {k: p.detach().clone() - dict(actor.named_parameters())[k].detach()
                     for k, p in tuned.named_parameters()}
            norm = float(sum(v.double().square().sum().item() for v in delta.values()) ** .5)
            if not np.isfinite(norm) or norm == 0:
                raise ValueError('Fine-tuning produced no finite nonzero actor parameter difference')
            deltas.append(delta); difference_log.append({'regime': j, 'l2': norm, 'state_sha256': _state_hash(delta)})
        finally:
            env.close()
    budget.use('fits', 1)
    begin = time.monotonic()
    try:
        with _deadline():
            torch.manual_seed(int(seed))
            gate = nn.Sequential(nn.Linear(3, 16), nn.ReLU(), nn.Linear(16, len(segments))).cpu().float()
            x = torch.as_tensor(np.asarray(data.market_scaled)[rows].copy(), dtype=torch.float32)
            y = torch.as_tensor(labels, dtype=torch.long)
            if not torch.isfinite(x).all():
                raise ValueError('Nonfinite gate training states')
            optimizer = torch.optim.Adam(gate.parameters(), lr=1e-3)
            for _ in range(1000):
                optimizer.zero_grad(set_to_none=True)
                loss = nn.functional.cross_entropy(gate(x), y)
                loss.backward(); optimizer.step()
            with torch.no_grad():
                alpha = gate(x).softmax(-1).cpu().numpy()
            alpha_span = np.ptp(alpha, axis=0)
            if len(segments) > 1 and float(alpha_span.max()) <= 1e-7:
                raise ValueError('Learned gate is not state conditional on training states')
        elapsed = time.monotonic() - begin
    finally:
        pass  # Whole child compute is pre-reserved and settled once by run_cycle supervisor.
    bundle = {'actor': actor.state_dict(), 'deltas': deltas, 'gate': gate.state_dict()}
    torch.save(bundle, path / 'composition.pt')
    meta = {'kind': VARIANT, 'paper_departure': 'Supervised chronological CUSUM-regime cross-entropy gate replaces paper RL gate; borrowed variant only.',
            'identity': _identity(data), 'seed': int(seed), 'regimes': segments, 'cusum': cusum,
            'base_checkpoint_sha256': _hash(path / 'base.zip'),
            'base_policy_state_sha256': _state_hash(base.model.policy.state_dict()),
            'actor_state_sha256': _state_hash(actor.state_dict()),
            'composition_sha256': _hash(path / 'composition.pt'), 'differences': difference_log,
            'gate_state_sha256': _state_hash(gate.state_dict()), 'regime_fits': fits,
            'gate_fit': {'steps': 1000, 'optimizer': 'Adam', 'lr': .001, 'loss': float(loss.detach()),
                         'elapsed_seconds': elapsed, 'architecture': [3, 16, len(segments)],
                         'max_train_reward_date': str(data.days[rows[-1]]),
                         'objective': 'train-only chronological regime classification',
                         'alpha_min': alpha.min(axis=0).tolist(), 'alpha_max': alpha.max(axis=0).tolist(),
                         'alpha_span': alpha_span.tolist(), 'training_rows': rows.tolist(),
                         'single_regime_degenerate_gate': len(segments) == 1},
            'composition': 'frozen actor parameters + sum softmax(gate(actual market state))[j] * actor_difference[j]',
            'frozen': True, 'holdout_selection': False}
    common.dump(path / 'metadata.json', meta)
    return RecapPolicy(actor, deltas, gate, meta, path)


def _read(data, tag):
    path = _directory(tag)
    meta = json.loads((path / 'metadata.json').read_text())
    if meta['identity'] != _identity(data):
        raise ValueError('Resume requires exact training hash, cutoff, code and dependency identity')
    return path, meta


def load_base(data, tag):
    path, meta = _read(data, tag)
    if meta['kind'] != 'basic_PPO' or _hash(path / 'ppo.zip') != meta['checkpoint_sha256']:
        raise ValueError('Base artifact mismatch')
    model = PPO.load(str(path / 'ppo.zip'), device='cpu')
    if _state_hash(model.policy.state_dict()) != meta['policy_state_sha256']:
        raise ValueError('Base state hash mismatch')
    return Policy(model, meta, path)


def load_recap(data, tag):
    path, meta = _read(data, tag)
    if meta['kind'] != VARIANT or _hash(path / 'base.zip') != meta['base_checkpoint_sha256'] or _hash(path / 'composition.pt') != meta['composition_sha256']:
        raise ValueError('ReCAP artifact mismatch')
    for j, fit in enumerate(meta['regime_fits']):
        if _hash(path / ('regime_%d' % j) / 'ppo.zip') != fit['checkpoint_sha256']:
            raise ValueError('Regime checkpoint mismatch')
    base = PPO.load(str(path / 'base.zip'), device='cpu')
    if _state_hash(base.policy.state_dict()) != meta['base_policy_state_sha256']:
        raise ValueError('Frozen base state mismatch')
    bundle = torch.load(path / 'composition.pt', map_location='cpu', weights_only=True)
    actor = _actor(base.policy)
    actor.load_state_dict(bundle['actor'], strict=True)
    gate = nn.Sequential(nn.Linear(3, 16), nn.ReLU(), nn.Linear(16, len(meta['regimes']))).float()
    gate.load_state_dict(bundle['gate'], strict=True)
    if _state_hash(actor.state_dict()) != meta['actor_state_sha256'] or _state_hash(gate.state_dict()) != meta['gate_state_sha256']:
        raise ValueError('Actor/gate state mismatch')
    if len(bundle['deltas']) != len(meta['regimes']):
        raise ValueError('Regime count mismatch')
    for delta, log in zip(bundle['deltas'], meta['differences']):
        if _state_hash(delta) != log['state_sha256']:
            raise ValueError('Parameter difference state mismatch')
    return RecapPolicy(actor, bundle['deltas'], gate, meta, path)


class Ensemble:
    forward_cost = 2
    def __init__(self, base, recap):
        self.base = base; self.recap = recap
    def target(self, obs, market_scaled):
        # Both see this ensemble account's identical cash/shares observation.
        a = self.base.target(np.array(obs, copy=True), np.array(market_scaled, copy=True))
        b = self.recap.target(np.array(obs, copy=True), np.array(market_scaled, copy=True))
        # Average implied cash as well: 1 - mean(stock sums).
        return (np.asarray(a) + np.asarray(b)) / 2
