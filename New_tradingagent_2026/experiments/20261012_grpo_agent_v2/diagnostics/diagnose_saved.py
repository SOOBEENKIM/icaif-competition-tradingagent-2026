"""저장된 행동만으로 비용·회계·출력 형식·입력 범위의 원인을 구분합니다.

모델 추론·학습·정책 변경·공식 주문을 실행하지 않습니다.
"""
import collections
import datetime as dt
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(EXP))
from data_pipeline import save, sha


def independent_decode(codes, valid):
    if codes[0] == 0:
        return None
    scores = np.array(codes[2:], float) ** 2 * np.array(valid, bool)
    requested = .95 if codes[1] == 9 else codes[1] / 10
    target = min(requested, .3 * np.count_nonzero(scores))
    if target == 0:
        return np.zeros(30)
    # 고정된 물 채우기 구현과 달리, 단조 함수의 배율을 이분 탐색합니다.
    lo, hi = 0., max(1., target / scores[scores > 0].min())
    for _ in range(80):
        mid = (lo + hi) / 2
        if np.minimum(.3, mid * scores).sum() < target:
            lo = mid
        else:
            hi = mid
    return np.minimum(.3, scores * (lo + hi) / 2)


def independent_replay(rows, schedule, fee_rate):
    cash, shares = 1e6, np.zeros(30)
    points = {schedule[0]['execution_time']: cash}
    returns, turnover, fees, close_values = [], [], [], []
    reconstructed, max_error = [], 0.
    for i, (row, event) in enumerate(zip(rows, schedule)):
        px = np.array(event['prices'])
        before = cash + shares @ px
        traded = fee = 0.
        if row['weights'] is not None:
            weights = np.array(row['weights'])
            nav_after = before
            # .001 수수료에서 수축하는 고정점 식. 원본의 이분법을 호출하지 않습니다.
            for _ in range(30):
                nav_after = before - fee_rate * np.abs(weights * nav_after - shares * px).sum()
            new_shares = weights * nav_after / px
            traded = np.abs(new_shares - shares) @ px
            fee = fee_rate * traded
            cash = cash - (new_shares - shares) @ px - fee
            shares = new_shares
        endpoint = event['close_prices'] if i == len(rows) - 1 else schedule[i+1]['prices']
        endtime = event['close_time'] if i == len(rows) - 1 else schedule[i+1]['execution_time']
        endnav = float(cash + shares @ np.array(endpoint))
        points[endtime] = endnav
        returns.append(endnav / before - 1)
        turnover.append(traded / before)
        fees.append(fee)
        if i == len(rows) - 1 or schedule[i+1]['session'] != event['session']:
            close = float(cash + shares @ np.array(event['close_prices']))
            points[event['close_time']] = close
            close_values.append(close)
        reconstructed.append({'cash': float(cash), 'shares': shares.tolist(), 'fee': float(fee), 'end_nav': endnav})
        if fee_rate == .001:
            max_error = max(max_error, abs(cash - row['cash']), abs(endnav - row['nav_after_period']),
                            abs(fee - row['fee']), float(np.max(np.abs(shares - row['shares']))))
    values = np.array([v for _, v in sorted(points.items())])
    returns = np.array(returns)
    closes = np.array([1e6] + close_values)
    daily = closes[1:] / closes[:-1] - 1
    ratio = float(daily.mean() / daily.std(ddof=0)) if daily.std(ddof=0) else 0.
    metrics = {
        'cumulative_return': float(values[-1] / 1e6 - 1),
        'sharpe_ratio': float(42 * returns.mean() / returns.std(ddof=1)) if returns.std(ddof=1) else 0.,
        'maximum_drawdown': float(np.max(1 - values / np.maximum.accumulate(values))),
        'turnover': float(np.mean(turnover)),
    }
    return {
        'metrics': metrics, 'fees_usd': float(sum(fees)), 'maximum_saved_account_error': max_error,
        'daily_diagnostics': {
            'sessions': len(daily), 'annualized_return_252': float((values[-1] / 1e6) ** (252 / len(daily)) - 1),
            'sharpe_sqrt252_ddof1': float(np.sqrt(252) * daily.mean() / daily.std(ddof=1)) if daily.std(ddof=1) else 0.,
            'mean_over_population_std_unannualized': ratio,
            'sharpe_sqrt_observed_days_ddof0': float(np.sqrt(len(daily)) * ratio),
            'meaning': '동일 원장의 종가를 일별로 집계한 진단이며 논문 표의 재현 수치가 아님',
        },
        'reconstructed_path_sha256': hashlib.sha256(json.dumps(reconstructed, sort_keys=True).encode()).hexdigest(),
    }


def diagnose(folder, schedule, bundles):
    rows = json.loads((folder / 'ledger.json').read_text())
    summary = json.loads((folder / 'summary.json').read_text())
    charged = independent_replay(rows, schedule, .001)
    repeat = independent_replay(rows, schedule, .001)
    assert charged == repeat, '같은 저장 원장의 반복 재계산 결과 불일치'
    assert charged['maximum_saved_account_error'] < 1e-6
    differences = {k: v - summary[k] for k, v in charged['metrics'].items()}
    assert max(abs(v) for v in differences.values()) < 1e-9
    free = independent_replay(rows, schedule, 0.)
    codes = [x['detail']['codes'] for x in rows]
    decode_error = 0.
    for row in rows:
        decoded = independent_decode(row['detail']['codes'], bundles[row['round_id']]['valid'])
        assert (decoded is None) == (row['weights'] is None)
        if decoded is not None:
            decode_error = max(decode_error, float(np.max(np.abs(decoded - row['weights']))))
    assert decode_error < 1e-10
    availability = []
    for row in rows:
        bundle = bundles[row['round_id']]
        availability.append({
            'round_id': row['round_id'], 'news_present': bool(bundle['evidence']['news']),
            'news_selected': row['detail']['route'] in (1, 3),
            'financial_records': len(bundle['evidence']['fundamentals']),
            'invalid_price_assets': 30 - sum(bundle['valid']),
        })
    exposures = [0 if row['weights'] is None else sum(row['weights']) for row in rows]
    tails = [code[2:] for code in codes if code[0] == 1]
    return {
        'status': '계좌·지표·출력 변환의 저장 자료 재현 통과',
        'period': summary['period'], 'arm': summary['arm'], 'seed': summary.get('seed'),
        'rounds': len(rows), 'deterministic_repeat_equal': True,
        'independent_metric_differences': differences, 'independent_decode_maximum_error': decode_error,
        'charged_replay': charged, 'zero_fee_fixed_actions': free,
        'cost_effect_return_percentage_points': 100 * (free['metrics']['cumulative_return'] - charged['metrics']['cumulative_return']),
        'cost_counterfactual_limitation': '목표 비중 시퀀스를 고정한 비용 효과. 수수료가 없을 때 달라질 모델의 계좌 입력·재판단은 재실행하지 않음',
        'output_structure': {
            'hold_rounds': sum(code[0] == 0 for code in codes),
            'trade_rounds': sum(code[0] == 1 for code in codes),
            'positive_notional_rounds': sum(row['traded_notional'] > 1e-6 for row in rows),
            'zero_equity_targets': sum(row['weights'] is not None and sum(row['weights']) < 1e-12 for row in rows),
            'exposure_codes': dict(collections.Counter(str(c[1]) for c in codes if c[0] == 1)),
            'mean_post_trade_target_exposure': float(np.mean(exposures)),
            'all_30_asset_scores_identical': sum(len(set(t)) == 1 for t in tails),
            'at_least_29_identical_asset_scores': sum(max(collections.Counter(t).values()) >= 29 for t in tails),
            'most_frequent_codes': collections.Counter(''.join(map(str, c)) for c in codes).most_common(8),
            'routes': dict(collections.Counter(str(row['detail']['route']) for row in rows)),
        },
        'data_coverage': {
            'rounds_with_news': sum(x['news_present'] for x in availability),
            'news_selected_rounds': sum(x['news_selected'] for x in availability),
            'news_selected_and_present_rounds': sum(x['news_selected'] and x['news_present'] for x in availability),
            'rounds_with_financials': sum(x['financial_records'] > 0 for x in availability),
            'mean_financial_assets': float(np.mean([x['financial_records']/2 for x in availability])),
            'rounds_with_invalid_price_assets': sum(x['invalid_price_assets'] > 0 for x in availability),
            'maximum_invalid_price_assets': max(x['invalid_price_assets'] for x in availability),
            'causal_claim': '자료 유무 집계만 수행. 뉴스 누락의 성능 영향은 식별하지 못함',
        },
        'source_sha256': {p.name: sha(p) for p in [folder/'summary.json', folder/'ledger.json']},
    }


def main():
    schedules = json.loads((EXP / 'schedules.json').read_text())
    bundles = json.loads((EXP / 'tool_bundles.json').read_text())
    results = []
    for path in sorted((EXP / 'results').glob('*/*/summary.json')):
        if path.parent.name != 'untrained' and not path.parent.name.startswith('seed'):
            continue
        results.append(diagnose(path.parent, schedules[path.parent.parent.name], bundles))
    result = {'as_of_utc': dt.datetime.now(dt.timezone.utc).isoformat(), 'results': results,
              'policy_changes': 0, 'gpu_calls': 0, 'official_orders': 0,
              'reviewer': '주 agent가 별도 수식으로 검산. 독립 하위 agent를 실행한 것은 아님'}
    stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    output = HERE / f'saved_diagnosis_{stamp}.json'
    save(output, result)
    print(json.dumps({'report': str(output), 'results': results}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
