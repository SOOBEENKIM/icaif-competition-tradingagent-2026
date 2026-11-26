#!/usr/bin/env python3
"""Read-only independent sealed-account checker (Python 3.11, numpy, pandas).
Run locally: python proposal/independent_verification.py --root PROJECT
Parquet reading additionally needs a pandas parquet backend (pyarrow/fastparquet).
No project code is imported. JSON goes only to stdout; exit 1 means failure.
Carry counts valuation observations in this account, matching the sealed contract:
execution open, prospective endpoint (nonmutating), daily close (mutating).
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

DEFAULT = '/Users/soobeenkim/Projects/ICAIF2026/experiments/research_diffolio_stable_v1_20261005'
ATOL, RTOL, FEE, CAP, INITIAL, MAX_AGE = 1e-7, 1e-9, .001, .3, 1e6, 35

def read(p):
    return json.loads(p.read_text())

def digest(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def vector(x):
    return np.asarray(x, dtype=float)

def value(c, q, p):
    held = q != 0
    if not np.isfinite(p[held]).all():
        raise ValueError('missing held valuation price')
    return float(c + np.dot(q[held], p[held]))

def transaction(c, q, d, raw):
    traded = d != 0
    if not (np.isfinite(raw[traded]) & (raw[traded] > 0)).all():
        raise ValueError('trade on unavailable raw price')
    buy = float(np.dot(np.maximum(d[traded], 0), raw[traded]))
    sell = float(np.dot(np.maximum(-d[traded], 0), raw[traded]))
    cost = FEE * (buy + sell)
    return c - buy + sell - cost, q + d, buy + sell, cost

def metrics(returns, points, gross, pre):
    rr = vector(returns)
    nav = vector([INITIAL] + [points[t] for t in sorted(points)])
    sd = float(rr.std(ddof=1)) if len(rr) > 1 else 0.
    return {'K': len(rr), 'CR': nav[-1] / INITIAL - 1,
            'Sharpe': float(42 * rr.mean() / sd) if sd else 0.,
            'MDD': float(np.max(1 - nav / np.maximum.accumulate(nav))),
            'turnover': float(np.mean(vector(gross) / vector(pre)))}

def arithmetic_cases():
    # Synthetic arithmetic only; no model, account or market execution.
    p = vector([100., 200.]); q = np.zeros(2)
    c, q, g, f = transaction(INITIAL, q, vector([1000., 0.]), p)
    assert c == 899900. and f == 100. and value(c, q, p) == 999900.
    w = q * p / value(c, q, p)
    assert np.isclose(w[0], 100000 / 999900)
    c2, q2, g2, f2 = transaction(c, q, np.zeros(2), p)
    assert c2 == c and np.array_equal(q2, q) and g2 == f2 == 0
    assert value(INITIAL, np.zeros(2), vector([np.nan, np.nan])) == INITIAL
    overnight = value(c2, q2, vector([110., 200.]))
    final = value(c2, q2, vector([105., 200.]))
    assert overnight == 1009900. and final == 1004900.
    m = metrics([overnight / INITIAL - 1, final / overnight - 1],
                {'2025-01-01 16:00': 999900., '2025-01-02 09:30': overnight,
                 '2025-01-02 16:00': final}, [g, 0], [INITIAL, overnight])
    assert m['K'] == 2 and np.isclose(m['MDD'], 1 - final / overnight)
    return ['all_cash', 'initial_fee', 'post_fee_weights', 'HOLD', 'overnight', 'final_close']

class Audit:
    def __init__(self):
        self.failures = []
        self.maxerrors = {}
    def require(self, ok, key):
        if not bool(ok):
            self.failures.append(key)
    def equal(self, got, expected, key):
        a, b = vector(got), vector(expected)
        if a.shape != b.shape:
            self.failures.append(key + ': shape'); return
        same_missing = np.array_equal(np.isnan(a), np.isnan(b))
        finite = np.isfinite(a) & np.isfinite(b)
        err = float(np.max(np.abs(a[finite] - b[finite]))) if finite.any() else 0.
        self.maxerrors[key] = max(err, self.maxerrors.get(key, 0.))
        self.require(same_missing and not np.isinf(a).any() and not np.isinf(b).any()
                     and np.allclose(a, b, atol=ATOL, rtol=RTOL, equal_nan=True), key)

class Prices:
    def __init__(self, root, audit, parquet):
        self.root = root
        with np.load(root / 'quotes.npz', allow_pickle=False) as z:
            self.symbols = [str(s) for s in z['symbols']]
            self.labels = [str(s) for s in z['times']]
            cached = z['quotes'].copy()
        with np.load(root / 'features.npz', allow_pickle=False) as z:
            audit.require(self.symbols == [str(s) for s in z['symbols']], 'symbol_order.features')
        contract = read(root / 'data_contract.json')
        audit.require(self.symbols == contract['symbols'], 'symbol_order.contract')
        self.parquet = parquet
        audit.require(digest(parquet) == contract['raw_sha256'], 'original_parquet.sha256')
        raw = pd.read_parquet(parquet, columns=['timestamp_et', 'ticker', 'open', 'high', 'low', 'close', 'volume'])
        ts = pd.to_datetime(raw['timestamp_et'])
        if ts.dt.tz is not None:
            ts = ts.dt.tz_convert('America/New_York').dt.tz_localize(None)
        raw = raw.assign(timestamp_et=ts)
        cfg = read(root.parents[1] / 'experiments/model_comparison_v1_20261003/config.json')
        early = set(cfg['early_close_dates'])
        raw_days = sorted(ts.dt.strftime('%Y-%m-%d').unique())
        expected_grid = [pd.Timestamp(d + ' ' + t) for d in raw_days
                         for t in cfg['core_labels'] if d not in early or t < '13:00']
        audit.require([pd.Timestamp(t) for t in self.labels] == expected_grid,
                      'quote_grid.original_calendar')
        if raw.duplicated(['timestamp_et', 'ticker']).any():
            raise ValueError('duplicate original timestamp/ticker')
        index = pd.DatetimeIndex(pd.to_datetime(self.labels))
        if index.has_duplicates or not index.is_monotonic_increasing:
            raise ValueError('quote grid must be unique and chronological')
        self.fields = {}
        for j, field in enumerate(['open', 'high', 'low', 'close', 'volume']):
            arr = raw.pivot(index='timestamp_et', columns='ticker', values=field).reindex(index=index, columns=self.symbols).to_numpy(float)
            audit.equal(cached[:, :, j], arr, 'quotes.original.' + field)
            self.fields[field] = arr
        self.positions = {pd.Timestamp(t): i for i, t in enumerate(self.labels)}
    def get(self, label, field):
        return self.fields[field][self.positions[pd.Timestamp(label)]].copy()


def check_account(folder, prices, audit):
    name = str(folder)
    seal = read(folder / 'sealed.json')
    audit.require(seal.get('status') == 'COMPLETE', name + ': seal')
    rows, marks, summary = (read(folder / f) for f in ['rounds.json', 'marks.json', 'summary.json'])
    targets = read(folder / 'target_path.json')
    if not rows:
        raise ValueError('empty sealed account')
    n = len(prices.symbols)
    c, q = INITIAL, np.zeros(n)
    last, ages = np.full(n, np.nan), np.zeros(n, dtype=int)
    points, returns, gross, pre_values, fees, exposures = {}, [], [], [], [], []
    expected_marks = []
    seen = set()
    def mark(label, field, update):
        nonlocal last, ages
        raw = prices.get(label, field)
        ok = np.isfinite(raw) & (raw > 0)
        age = np.where(ok, 0, ages + 1)
        past = np.where(ok, raw, last)
        used = np.where(ok, raw, np.where(age <= MAX_AGE, past, np.nan))
        if update:
            last, ages = past, age
        return raw, used
    def eq(a, b, key):
        audit.equal(a, b, name + ':' + key)
    times = [pd.Timestamp(r['time']) for r in rows]
    audit.require(all(a < b for a, b in zip(times, times[1:])), name + ': chronological unique rounds')
    # Require every round of each included day; no silently omitted intraday observations.
    days = {t.strftime('%Y-%m-%d') for t in times}
    windows = read(prices.root / 'evaluation_windows.json')
    audit.require(any(days == set(v) for v in windows.values()), name + ': registered_window_days')
    labels = [s for s in prices.labels if str(s)[:10] in days]
    audit.require([pd.Timestamp(r['raw_price_label']) for r in rows] == [pd.Timestamp(s) for s in labels], name + ': full included-day grid')
    for k, r in enumerate(rows):
        prefix = str(k) + '.'
        label = pd.Timestamp(r['raw_price_label'])
        day = label.strftime('%Y-%m-%d')
        daylabels = [pd.Timestamp(s) for s in prices.labels if str(s)[:10] == day]
        rid = daylabels.index(label) + 1
        eq(r['shares_before'], q, prefix + 'shares_before'); eq(r['cash_before'], c, prefix + 'cash_before')
        audit.require(r['round_id'] == f'official-{day}-r{rid}', name + ':' + prefix + 'round_id')
        audit.require(r['time'] == f'{day} {8+rid:02}:30', name + ':' + prefix + 'clock')
        audit.require(r['cutoff'] == (day + ' 09:09' if rid == 1 else None), name + ':' + prefix + 'cutoff')
        raw, used = mark(label, 'open', True)
        eq(r['prices_raw'], raw, prefix + 'raw')
        held_before = q != 0
        eq(vector(r['prices_used'])[held_before], used[held_before], prefix + 'used_held')
        pre = value(c, q, used); eq(r['pre_nav'], pre, prefix + 'pre_nav')
        d = vector(r['delta'])
        if d.shape != (n,):
            raise ValueError('delta dimension mismatch')
        executed = r['status'] == 'TARGET_EXECUTED'
        audit.require(executed or np.all(d == 0), name + ':' + prefix + 'hold_zero_delta')
        if rid != 1:
            audit.require(not executed and r['target_weights'] is None, name + ':' + prefix + 'intraday_hold')
        if executed:
            audit.require(np.isfinite(raw).all() and (raw > 0).all(), name + ':' + prefix + 'execution_all_raw')
            audit.require(r['target_weights'] is not None, name + ':' + prefix + 'execution_target_present')
        elif r['target_weights'] is not None:
            audit.require(r['status'] == 'EXECUTION_MISSING_HOLD'
                          and not (np.isfinite(raw).all() and (raw > 0).all()),
                          name + ':' + prefix + 'missing_execution_reason')
        c, q, g, f = transaction(c, q, d, raw)
        eq(r['shares'], q, prefix + 'shares'); eq(r['cash'], c, prefix + 'cash')
        eq(r['gross'], g, prefix + 'gross'); eq(r['fee'], f, prefix + 'fee')
        audit.require(c >= -ATOL and np.all(q >= -ATOL), name + ':' + prefix + 'nonnegative')
        post = value(c, q, used)
        stock = np.zeros(n); held = q != 0
        stock[held] = q[held] * used[held] / post
        exposure = float(stock.sum()); eq(r['exposure'], exposure, prefix + 'exposure')
        eq(stock.sum() + c / post, 1., prefix + 'weights_sum')
        # Cap is a target constraint; HOLD drift may legitimately exceed it.
        target = r['target_weights']
        if target is not None:
            w = vector(target)
            audit.require(w.shape == (n,) and np.isfinite(w).all() and np.all(w >= -ATOL)
                          and np.all(w <= CAP + ATOL) and w.sum() <= 1 + ATOL, name + ':' + prefix + 'target_constraints')
            eq(r['cash_target'], 1-w.sum(), prefix + 'cash_target')
            if executed:
                eq(stock, w, prefix + 'post_fee_target'); eq(c/post, 1-w.sum(), prefix + 'post_fee_cash')
        if rid == 1:
            audit.require(day in targets, name + ':' + prefix + 'target_path_day')
            if day in targets:
                audit.require((targets[day] is None) == (target is None), name + ':' + prefix + 'target_path_null')
                if target is not None and targets[day] is not None:
                    eq(targets[day], target, prefix + 'target_path')
        final = k == len(rows)-1
        dayend = final or str(rows[k+1]['time'])[:10] != day
        close_used = None
        close_nav = None
        if dayend:
            _, close_used = mark(label, 'close', True)
            close_nav = value(c, q, close_used)
        close_time = day + (' 13:00' if len(daylabels) < 7 else ' 16:00')
        ep_label = label if final else pd.Timestamp(rows[k+1]['raw_price_label'])
        ep_time = close_time if final else rows[k+1]['time']
        audit.require(r['endpoint_time'] == ep_time, name + ':' + prefix + 'endpoint_clock')
        ep_used = close_used if final else mark(ep_label, 'open', False)[1]
        eq(vector(r['endpoint_prices'])[held], ep_used[held], prefix + 'endpoint_held')
        end = value(c, q, ep_used); eq(r['end_nav'], end, prefix + 'end_nav')
        ret = end/pre-1; eq(r['return'], ret, prefix + 'return')
        expected_marks.append({'time': ep_time, 'nav': end})
        points[ep_time] = end
        if dayend:
            cn = close_nav
            expected_marks.append({'time': close_time, 'nav': cn, 'raw_close_label': r['raw_price_label']})
            points[close_time] = cn
        returns.append(ret); gross.append(g); pre_values.append(pre); fees.append(f); exposures.append(exposure)
        seen.add(day)
    audit.require(set(targets) == seen, name + ': target_path_days')
    audit.require(len(marks) == len(expected_marks), name + ': marks_count')
    for k, (a, b) in enumerate(zip(marks, expected_marks)):
        audit.require(a.get('time') == b['time'] and a.get('raw_close_label') == b.get('raw_close_label'), name + f': mark{k}.labels')
        eq(a['nav'], b['nav'], f'mark{k}.nav')
    result = metrics(returns, points, gross, pre_values)
    result.update(fees=float(sum(fees)), exposure=float(np.mean(exposures)), fee_rate=FEE)
    for field, v in result.items():
        eq(summary[field], v, 'summary.' + field)
    audit.require(summary.get('status') == 'COMPLETE', name + ': summary_status')
    return {'path': name, 'actual_K': len(rows), 'recomputed': result,
            'artifact_hashes': {p.name: digest(p) for p in sorted(folder.glob('*.json'))}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(DEFAULT))
    parser.add_argument('--parquet', type=Path, help='original local parquet override')
    parser.add_argument('--self-test-only', action='store_true')
    args = parser.parse_args()
    audit = Audit()
    report = {'tolerances': {'absolute': ATOL, 'relative': RTOL},
              'carry_max_observations': MAX_AGE, 'code_sha256': digest(Path(__file__)),
              'account_paths': [], 'accounts': [], 'arithmetic_cases': [], 'failures': audit.failures,
              'maxerrors': audit.maxerrors}
    try:
        report['arithmetic_cases'] = arithmetic_cases()
        if not args.self_test_only:
            root = args.root.resolve()
            folders = sorted(p.parent for p in (root / 'accounts').rglob('sealed.json'))
            report['account_paths'] = [str(p) for p in folders]
            audit.require(bool(folders), 'no sealed accounts found')
            parquet = args.parquet or root.parents[1] / 'data/raw/hourly_market_data_2021_2026.parquet'
            prices = Prices(root, audit, parquet)
            report['original_parquet_path'] = str(parquet)
            report['original_parquet_sha256'] = digest(parquet)
            for folder in folders:
                try:
                    report['accounts'].append(check_account(folder, prices, audit))
                except Exception as exc:
                    audit.failures.append(str(folder) + ': ' + type(exc).__name__ + ': ' + str(exc))
    except Exception as exc:
        audit.failures.append(type(exc).__name__ + ': ' + str(exc))
    report['passed'] = not audit.failures
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if report['passed'] else 1

if __name__ == '__main__':
    sys.exit(main())
