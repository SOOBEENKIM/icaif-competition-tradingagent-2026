"""Causal research engine. Importing this module performs no data access or fitting."""
from pathlib import Path
import importlib.util
import json
import math
import csv
import sys
import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces
from common import HERE, ROOT, PROTOTYPE, sha

class PolicyHold(Exception):
    """Explicit optimizer failure holds actual shares; never substitute a cash target."""
    pass

FEE = .001
INITIAL = 1_000_000.


def weights(action):
    a = np.asarray(action, dtype=np.float64)
    if a.shape != (31,) or not np.isfinite(a).all():
        raise ValueError('Expected 31 finite logits')
    a = np.clip(a, -4, 4)
    e = np.exp(a - a.max())
    return np.minimum((e / e.sum())[1:], .30)


def _target(w):
    w = np.asarray(w, dtype=float)
    if w.shape != (30,) or not np.isfinite(w).all() or (w < 0).any() or (w > .30 + 1e-12).any() or w.sum() > 1 + 1e-12:
        raise ValueError('Invalid stock weights')
    return w


def _nav(cash, q, p):
    held = q != 0
    if not np.isfinite(p[held]).all():
        return None
    return float(cash + np.dot(q[held], p[held]))


def _rebalance(cash, q, p, w):
    before = _nav(cash, q, p)
    old = q * p
    low, high = 0., before
    for _ in range(80):
        mid = (low + high) / 2
        if mid + FEE * float(np.abs(w * mid - old).sum()) > before:
            high = mid
        else:
            low = mid
    post = (low + high) / 2
    newq = w * post / p
    delta = newq - q
    gross = float(np.abs(delta * p).sum())
    fee = FEE * gross
    newcash = float(cash - np.dot(delta, p) - fee)
    if newcash < -1e-6:
        raise ArithmeticError('Negative cash')
    newcash = max(0., newcash)
    if not math.isclose(_nav(newcash, newq, p), before - fee, rel_tol=1e-12, abs_tol=1e-6):
        raise ArithmeticError('Ledger does not conserve NAV')
    return newcash, newq, delta, gross, fee


def _past(r, i):
    cutoff = pd.Timestamp(str(r.days[i])+' 09:09').tz_localize('America/New_York') if r.rounds[i] == 1 else r.labels[i] - pd.Timedelta(minutes=1)
    k = int(r.completions.searchsorted(cutoff, side='right'))
    h = np.arange(max(0, k - 140), k)
    return h


def _build(r, daily):
    n = len(daily)
    raw = np.zeros((n, 300), dtype=np.float64)
    market = np.zeros((n, 3), dtype=np.float64)
    close = np.full((n, 30), np.nan)
    valid = np.zeros(n, dtype=bool)
    for j, i in enumerate(daily):
        h = _past(r, int(i))
        if len(h):
            # This account mark is past-only even when the feature window is invalid.
            for a in range(30):
                for t in h[-35:][::-1]:
                    p = r.values[t, a, 3]
                    if np.isfinite(p) and p > 0:
                        close[j, a] = p
                        break
        if len(h) != 140:
            continue
        v = r.values[h]
        if not np.isfinite(v).all() or (v[:, :, :4] <= 0).any() or (v[:, :, 4] < 0).any():
            continue
        denom = v[-35:, :, 4].mean(axis=0)
        if (denom <= 0).any():
            continue
        c = v[:, :, 3]
        ret = c[1:] / c[:-1] - 1
        cols = [c[-1] / c[-1-lag] - 1 for lag in (1, 3, 7, 35, 139)]
        cols += [ret[-k:].std(axis=0, ddof=1) for k in (7, 35)]
        cols += [(v[-1, :, 1] - v[-1, :, 2]) / c[-1], c[-1] / v[-1, :, 0] - 1, v[-1, :, 4] / denom]
        raw[j] = np.stack(cols, axis=1).reshape(-1)
        rr = ret[-35:]
        sd = rr.std(axis=0, ddof=1)
        centered = rr - rr.mean(axis=0)
        cov = centered.T @ centered / 34
        divisor = sd[:, None] * sd[None, :]
        corr = np.divide(cov, divisor, out=np.zeros_like(cov), where=divisor > 0)
        market[j] = [sd.mean(), corr[np.triu_indices(30, 1)].mean(), (c[-1] / c[-36] - 1).mean()]
        valid[j] = np.isfinite(raw[j]).all() and np.isfinite(market[j]).all()
    return raw, valid, close, market


class Data:
    def __init__(self, cutoff='2023-12-31'):
        contract = json.loads((HERE/'ICAIF2026_PPO_ReCAP_실험계약_v2_20261004.json').read_text())
        if sha(ROOT/contract['source_relative_path']) != contract['source_sha256']:
            raise ValueError('SOURCE_DATA_SHA256_MISMATCH')
        # The preserved loader is imported by filename; its main entry is never called.
        spec = importlib.util.spec_from_file_location('_preserved_research_replay', Path(ROOT) / 'experiments/model_comparison_v1_20261003/replay.py')
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        cfg = json.loads((Path(ROOT) / 'experiments/model_comparison_v1_20261003/config.json').read_text())
        mod.ROOT = Path(ROOT)
        self.r = mod.Replay(cfg)
        self.cutoff = str(cutoff)
        self.daily = np.flatnonzero(self.r.rounds == 1)
        self.days = np.asarray(self.r.days)[self.daily].astype(str)
        self.raw_features, self.valid, self.lastclose, self.market = _build(self.r, self.daily)
        bound = pd.Timestamp(cutoff + ' 23:59:59').tz_localize(cfg['research_timezone'])
        train = self.valid & (self.days >= '2021-01-01') & (self.days <= cutoff)
        # Scaler eligibility depends on clock only, never on future price availability.
        endpoint_days = []
        for j, i in enumerate(self.daily):
            end = self.daily[j+1] if j+1 < len(self.daily) else len(self.r.labels)
            endpoint_days.append(self.r.labels[end].strftime('%Y-%m-%d') if end < len(self.r.labels) else '9999-12-31')
        train &= np.asarray(endpoint_days) <= cutoff
        if not train.any():
            raise ValueError('No causal training scaler rows')
        self.mean = self.raw_features[train].mean(axis=0)
        self.std = self.raw_features[train].std(axis=0)
        self.std[self.std < 1e-8] = 1.
        self.market_mean = self.market[train].mean(axis=0)
        self.market_std = self.market[train].std(axis=0)
        self.market_std[self.market_std < 1e-8] = 1.
        self.features = np.clip((self.raw_features-self.mean)/self.std, -10, 10).astype(np.float32)
        self.market_scaled = np.clip((self.market-self.market_mean)/self.market_std, -10, 10).astype(np.float32)
        self.features[~self.valid] = 0
        self.market_scaled[~self.valid] = 0
        self.scale_audit = {'cutoff': cutoff, 'maxdate': str(self.days[train][-1]), 'max_endpoint_date': str(np.asarray(endpoint_days)[train][-1]), 'rows': int(train.sum()), 'clip': 10., 'future_prices_used': False, 'feature_mean': self.mean.tolist(), 'feature_std': self.std.tolist(), 'market_mean': self.market_mean.tolist(), 'market_std': self.market_std.tolist()}
        self.starts = []
        for j in range(len(self.daily)-15):
            rows = self.daily[j:j+16]
            if not self.valid[j:j+16].all() or self.days[j] < '2021-01-01' or self.r.labels[rows[-1]] > bound:
                continue
            p = self.r.values[rows, :, 0]
            if np.isfinite(p).all() and (p > 0).all():
                self.starts.append(j)
        self.starts = np.asarray(self.starts, dtype=int)

    def starts_for(self, lo, hi):
        return np.asarray([j for j in self.starts if self.days[j] >= str(lo) and self.days[j+15] <= str(hi)], dtype=int)

    def obs(self, j, cash, q):
        q = np.asarray(q, dtype=float)
        p = self.lastclose[j]
        nav = _nav(cash, q, p)
        if nav is None or nav <= 0:
            raise ValueError('No permitted past account valuation')
        values = np.where(q != 0, q * p, 0.)
        return np.concatenate([self.features[j], [cash/nav], values/nav]).astype(np.float32)


class PortfolioEnv(gym.Env):
    metadata = {'render_modes': []}
    weights = staticmethod(weights)

    def __init__(self, data, starts=None):
        super().__init__()
        self.data = data
        self.starts = np.asarray(data.starts if starts is None else starts, dtype=int)
        if not len(self.starts) or not np.isin(self.starts, data.starts).all():
            raise ValueError('Eligible training starts required')
        self.observation_space = spaces.Box(-np.inf, np.inf, (331,), dtype=np.float32)
        self.action_space = spaces.Box(-4., 4., (31,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.j = int(self.np_random.choice(self.starts))
        self.stop = self.j + 15
        self.cash, self.q = INITIAL, np.zeros(30)
        return self.data.obs(self.j, self.cash, self.q), {}

    def step(self, action):
        d = self.data
        p = d.r.values[d.daily[self.j], :, 0]
        pre = _nav(self.cash, self.q, p)
        self.cash, self.q, delta, gross, fee = _rebalance(self.cash, self.q, p, weights(action))
        self.j += 1
        end = _nav(self.cash, self.q, d.r.values[d.daily[self.j], :, 0])
        return d.obs(self.j, self.cash, self.q), 100*math.log(end/pre), self.j == self.stop, False, {'fee': fee, 'gross': gross, 'reward_endpoint': str(d.days[self.j])}


def _mark(r, i, field):
    raw = r.values[i, :, field].astype(float).copy()
    used = raw.copy()
    age = np.zeros(30, dtype=int)
    timestamp = r.labels[i] if field == 0 else r.completions[i]
    for a in range(30):
        if np.isfinite(raw[a]) and raw[a] > 0:
            continue
        used[a] = np.nan
        age[a] = -1
        for t in range(i-1, max(-1, i-36), -1):
            if field == 0 and r.completions[t] >= timestamp:
                continue
            p = r.values[t, a, 3]
            if np.isfinite(p) and p > 0:
                used[a], age[a] = p, i-t
                break
    return raw, used, age


def _clean(obj):
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, np.ndarray)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return float(obj) if np.isfinite(obj) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def _write(path, obj):
    path.write_text(json.dumps(_clean(obj), ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def _cap(record):
    if not isinstance(record, dict) or record.get('status') not in ('ok', 'OK', 'success', 'SUCCESS', 'VALID', 'valid'):
        return None
    parsed = record.get('parsed')
    if isinstance(parsed, dict):
        parsed = parsed.get('risk', parsed.get('regime', parsed.get('risk_level', parsed.get('risk_mode', parsed.get('mode')))))
    return {'normal': 1., 'cautious': .5, 'defensive': .25}.get(parsed) if isinstance(parsed, str) else None


def run_account(data, name, policy, period_days, budget, llm=None, threshold=None):
    if Path(name).name != name or name in ('', '.', '..'):
        raise ValueError('Account name must be a single path component')
    folder = Path(HERE) / 'accounts' / name
    if folder.exists():
        raise FileExistsError(folder)
    days = list(map(str, period_days))
    if not days or days != sorted(set(days)) or not set(days).issubset(set(data.days)):
        raise ValueError('Period must be ordered unique calendar days')
    indices = np.flatnonzero(np.isin(data.r.days, days))
    if not len(indices):
        raise ValueError('Empty period')
    if not name.startswith(('B0', 'B1')) and policy is None:
        raise ValueError('Policy required')
    if threshold is not None and (not np.isfinite(threshold) or not 0 <= threshold <= 1):
        raise ValueError('Threshold must be a past-account L1 turnover buffer in [0,1]')
    budget.use('accounts', 1)
    folder.mkdir(parents=True, exist_ok=False)
    cash, q, bought = INITIAL, np.zeros(30), False
    rows, points, returns, turnover, exposures, concentrations = [], [], [], [], [], []
    total_fee, incomplete, rebalances = 0., False, 0
    daily_map = {int(i): j for j, i in enumerate(data.daily)}
    r = data.r

    def point(i, field, kind):
        nonlocal incomplete
        raw, used, ages = _mark(r, i, field)
        value = _nav(cash, q, used)
        if value is None:
            incomplete = True
        points.append({'time': (r.labels[i] if field == 0 else r.completions[i]).isoformat(), 'kind': kind, 'nav': value, 'carried_count': int((ages > 0).sum()), 'carry_ages': ages.tolist(), 'prices_raw': raw.tolist(), 'prices_used': used.tolist()})
        return value, raw, used, ages

    try:
        for pos, i0 in enumerate(indices):
            i = int(i0)
            desired, record = None, None
            status = 'HOLD'
            # Generate decision using completed inputs BEFORE inspecting the execution open.
            if i in daily_map and not name.startswith('B0'):
                j = daily_map[i]
                if not data.valid[j]:
                    status = 'PAST_INPUT_INVALID'
                elif name.startswith('B1'):
                    if not bought:
                        desired = np.full(30, 1/30)
                else:
                    try:
                        obs = data.obs(j, cash, q)
                    except ValueError:
                        status = 'INCOMPLETE_VALUATION'
                        incomplete = True
                    else:
                        budget.use('forwards', policy.forward_cost)
                        policy.decision_j = j
                        try:
                            desired = _target(policy.target(obs, data.market_scaled[j])).copy()
                        except PolicyHold:
                            desired = None
                            status = 'OPTIMIZATION_FAILED_HOLD'
                        numeric_cap = 1.
                        if llm is not None:
                            payload = dict(zip(('mean_hourly_volatility', 'average_pairwise_correlation', 'mean_stock_return_last_35_bars'), map(float, data.market[j])))
                            payload.update(largest_target_stock_weight=float(desired.max()), numeric_target_total_stock_weight=float(desired.sum()), current_cash_fraction_at_last_completed_prices=float(obs[300]))
                            answer = llm.query(payload, j)
                            record = answer[0] if isinstance(answer, tuple) else answer
                            parsed_cap = _cap(record)
                            if parsed_cap is not None:
                                numeric_cap = min(numeric_cap, parsed_cap)
                        if desired is not None and desired.sum() > numeric_cap:
                            desired *= numeric_cap / desired.sum()
                        if desired is not None and threshold is not None and float(np.abs(desired-obs[301:]).sum()) < threshold:
                            desired = None
                            status = 'TURNOVER_BUFFER_HOLD'
            pre, raw, used, ages = point(i, 0, 'pre_open')
            before_cash, before_q = cash, q.copy()
            delta, gross, fee = np.zeros(30), 0., 0.
            if desired is not None:
                if not np.isfinite(raw).all() or (raw <= 0).any():
                    status = 'EXECUTION_PRICE_INVALID'
                elif pre is None:
                    status = 'INCOMPLETE_VALUATION'
                else:
                    cash, q, delta, gross, fee = _rebalance(cash, q, raw, desired)
                    total_fee += fee
                    rebalances += 1
                    bought = True
                    status = 'REBALANCED'
            final = pos == len(indices)-1
            endpoint = i if final else i+1
            end, eraw, eused, eages = point(endpoint, 3 if final else 0, 'reward_endpoint')
            ret = None if pre is None or end is None or pre <= 0 else end/pre-1
            if ret is None:
                incomplete = True
            returns.append(ret)
            turnover.append(None if pre is None else gross/pre)
            post = _nav(cash, q, used)
            actual = np.zeros(30) if post is None else np.where(q != 0, q*used, 0.)/post
            exposure = None if post is None else float(actual.sum())
            exposures.append(exposure)
            concentrations.append(None if post is None else float(actual.max()))
            rows.append({'decision_cutoff': (pd.Timestamp(str(r.days[i])+' 09:09').tz_localize('America/New_York').isoformat() if i in daily_map else None), 'past_input_valid': bool(data.valid[daily_map[i]]) if i in daily_map else None, 'execution_price_valid': bool(np.isfinite(raw).all() and (raw > 0).all()), 'valuation_price_valid': bool(np.isfinite(eused[q!=0]).all()), 'round_index': i, 'time': r.labels[i].isoformat(), 'status': status, 'cash_before': before_cash, 'shares_before': before_q, 'cash': cash, 'shares': q.copy(), 'delta': delta, 'prices_raw': raw, 'prices_used': used, 'carry_ages': ages, 'carried_count': int((ages>0).sum()), 'target_weights': desired, 'actual_weights': actual, 'gross': gross, 'fee': fee, 'pre_nav': pre, 'post_nav': post, 'end_nav': end, 'endpoint_time': points[-1]['time'], 'endpoint_prices_raw': eraw, 'endpoint_prices_used': eused, 'endpoint_carry_ages': eages, 'period_return': ret, 'exposure': exposure, 'llm': record})
            if i == len(r.days)-1 or r.days[i+1] != r.days[i]:
                point(i, 3, 'daily_close')
        # Same-time quotes have one chronological NAV; reward endpoints and opens coincide.
        by_time = {p['time']: p for p in points}
        ordered = [by_time[k] for k in sorted(by_time, key=pd.Timestamp)]
        summary = {'model': name, 'name': name, 'fees_usd': total_fee, 'rebalance_rounds': rebalances, 'actual_K': len(indices), 'status': 'INCOMPLETE_VALUATION' if incomplete else 'COMPLETE', 'net_cumulative_return': None, 'sharpe_proxy': None, 'maximum_drawdown_proxy': None, 'average_turnover_proxy': None, 'mean_exposure': None, 'max_concentration': None}
        if not incomplete:
            rr = np.asarray(returns, dtype=float)
            sd = rr.std(ddof=1) if len(rr)>1 else 0.
            navs = np.asarray([INITIAL]+[p['nav'] for p in ordered], dtype=float)
            summary.update(net_cumulative_return=float(rows[-1]['end_nav']/INITIAL-1), sharpe_proxy=float(42*rr.mean()/sd) if sd>0 else 0., maximum_drawdown_proxy=float(np.max(1-navs/np.maximum.accumulate(navs))), average_turnover_proxy=float(np.mean(turnover)), mean_exposure=float(np.mean(exposures)), max_concentration=float(np.max(concentrations)))
        _write(folder/'rounds.json', rows)
        _write(folder/'valuation_points.json', {'chronological': ordered, 'all_marks': points})
        with (folder/'rounds.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            for row in _clean(rows):
                writer.writerow({k: json.dumps(v, allow_nan=False) if isinstance(v, (list, dict)) else v for k,v in row.items()})
        _write(folder/'summary.json', summary)
        return summary
    except BaseException as exc:
        _write(folder/'failure.json', {'status': 'FAILED', 'error': repr(exc), 'rounds': rows, 'valuation_points': points})
        raise


def prepare_audit(data):
    """Explicit caller-triggered reconstruction audit; does not fit or replay accounts."""
    r = data.r
    original, oldvalid = r.values.copy(), r.valid_rows.copy()
    checks = []
    try:
        candidates = np.flatnonzero(data.valid)
        if not len(candidates):
            raise ValueError('No valid causal audit observations')
        # Fixed positions across the calendar, with every probe rebuilding from OHLCV.
        probes = np.unique(candidates[np.linspace(0, len(candidates)-1, min(5, len(candidates))).astype(int)])
        for j in probes:
            r.values[:] = original
            r.valid_rows = oldvalid.copy()
            i = int(data.daily[j])
            baseline = _build(r, data.daily[j:j+1])
            baseline_obs = data.obs(int(j), INITIAL*.5, np.full(30, INITIAL*.5/30)/data.lastclose[j])
            for mode in ('future_prices', 'current_future_close_nan', 'future_volume_nan', 'future_all_nan'):
                r.values[:] = original
                if mode == 'future_prices':
                    r.values[i:, :, :4] *= 7.
                elif mode == 'current_future_close_nan':
                    r.values[i:, :, 3] = np.nan
                elif mode == 'future_volume_nan':
                    r.values[i:, :, 4] = np.nan
                else:
                    r.values[i:] = np.nan
                r.valid_rows = np.isfinite(r.values).all(axis=(1,2)) & (r.values[:,:,:4]>0).all(axis=(1,2)) & (r.values[:,:,4]>=0).all(axis=1)
                rebuilt = _build(r, data.daily[j:j+1])
                same = [bool(np.array_equal(a, b, equal_nan=True)) for a,b in zip(baseline, rebuilt)]
                feature = np.clip((rebuilt[0][0]-data.mean)/data.std, -10, 10).astype(np.float32)
                q = np.full(30, INITIAL*.5/30)/baseline[2][0]
                nav = _nav(INITIAL*.5, q, rebuilt[2][0])
                obs = np.concatenate([feature, [INITIAL*.5/nav], q*rebuilt[2][0]/nav]).astype(np.float32)
                same_obs = bool(np.array_equal(obs, baseline_obs))
                checks.append({'daily_index': int(j), 'round_index': i, 'mutation': mode, 'raw_features_equal': same[0], 'past_valid_equal': same[1], 'lastclose_equal': same[2], 'market_equal': same[3], 'obs_equal': same_obs, 'passed': all(same) and same_obs})
    finally:
        r.values[:] = original
        r.valid_rows = oldvalid
    return {'clock': {'R1_cutoff_et': '09:09', 'history_bars': 140, 'completion_minutes': 60, 'past_only': True, 'information_availability': 'assumed, not officially verified', 'nonfinal_endpoint': 'next global core open', 'final_endpoint': 'current close'}, 'calendar': {'days': data.days.tolist(), 'daily_indices': data.daily.tolist(), 'core_labels': r.cfg['core_labels'], 'early_close_dates': r.cfg['early_close_dates'], 'eligible_starts': data.starts.tolist(), 'missing_future_days_removed': False}, 'scale': data.scale_audit, 'future_mask_tests': checks, 'passed': all(c['passed'] for c in checks)}
