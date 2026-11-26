"""Fail-closed timestamp and information-availability checks for mock replays.

Exact timestamp alignment does not certify that a third-party price feed equals
the organizer's feed. Backend fill/fee reconciliation remains a separate check.
"""
from datetime import datetime, timezone
from math import isfinite


class ReplayContractError(ValueError):
    pass


def instant(value):
    if not isinstance(value, str):
        raise ReplayContractError('Timestamp must be an ISO string with timezone')
    try:
        dt = datetime.fromisoformat(value.replace('Z', '+00:00'))
        if dt.tzinfo is None or dt.utcoffset() is None:
            raise ValueError('naive time')
        return dt.astimezone(timezone.utc)
    except ValueError as exc:
        raise ReplayContractError('Explicit timezone required') from exc


def check_execution_quote(quote, execution_time, *, closing=False):
    """Reject aliases, stale marks, interpolation and non-minute opens."""
    required = {'price', 'event_time', 'source_event_time', 'kind', 'source', 'synthetic'}
    if not isinstance(quote, dict) or not required <= quote.keys():
        raise ReplayContractError('Price and source provenance are required')
    px = quote['price']
    if isinstance(px, bool) or not isinstance(px, (float, int)) or not isfinite(px) or px <= 0:
        raise ReplayContractError('Execution price must be positive and finite')
    expected = instant(execution_time)
    if instant(quote['event_time']) != expected or instant(quote['source_event_time']) != expected:
        raise ReplayContractError('Actual source price time does not match the scheduled event')
    if quote['synthetic'] is not False or not isinstance(quote['source'], str) or not quote['source']:
        raise ReplayContractError('Synthetic or unidentified execution price')
    if closing:
        if quote['kind'] != 'session_close':
            raise ReplayContractError('Final/daily valuation needs a session-close observation')
    elif quote['kind'] != 'minute_open' or type(quote.get('bar_seconds')) is not int or quote['bar_seconds'] != 60:
        raise ReplayContractError('Exact-rule mode requires a verified one-minute bar open')
    return float(px)


def check_snapshot(snapshot, window_open, exclusive_deadline):
    """A complete input bar and its publication must precede the decision."""
    if not isinstance(snapshot, dict) or not {'decision_time', 'features'} <= snapshot.keys():
        raise ReplayContractError('Decision time and feature availability records are required')
    decision = instant(snapshot['decision_time'])
    if not instant(window_open) <= decision < instant(exclusive_deadline):
        raise ReplayContractError('Decision is outside its inclusive-open, exclusive-deadline window')
    if not isinstance(snapshot['features'], list):
        raise ReplayContractError('Features must carry availability records')
    for feature in snapshot['features']:
        if not isinstance(feature, dict) or not {'bar_end', 'available_at', 'source'} <= feature.keys():
            raise ReplayContractError('Feature bar end, availability and source are required')
        if instant(feature['bar_end']) > decision or instant(feature['available_at']) > decision:
            raise ReplayContractError('Unfinished or unavailable future input')
        if instant(feature['available_at']) < instant(feature['bar_end']):
            raise ReplayContractError('Completed-bar input cannot be available before its bar ends')
    return decision


def check_target(weights, symbols):
    """None means HOLD quantities; a complete zero vector means liquidation."""
    if weights is None:
        return None
    if not isinstance(weights, dict) or set(weights) != set(symbols):
        raise ReplayContractError('All 30 stock keys, and no extra keys, are required')
    values = [weights[s] for s in symbols]
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not isfinite(x) or not 0 <= x <= .30 for x in values):
        raise ReplayContractError('Stock weights must be finite numbers between zero and 0.30')
    if sum(values) > 1:
        raise ReplayContractError('Stock sum exceeds one; residual cash must be nonnegative')
    return values
