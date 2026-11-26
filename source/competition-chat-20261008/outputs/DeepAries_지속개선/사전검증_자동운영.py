"""Resume the existing DeepAries policy for Validation only; no Official path.

Run with --upload to submit future TRADE decisions. Keys are entered with
getpass, kept in memory, and never logged. Existing agent files are unmodified.
"""
import argparse
import base64
import datetime as dt
import getpass
import hashlib
import json
import sys
import time
from pathlib import Path
from zoneinfo import ZoneInfo

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE / 'agent'))
import httpx
import numpy as np
import pandas as pd
import exchange_calendars as xc
from live import Feed, run_once, public_model_identity, session_redact
from policy import Agent, ROOT, SYMBOLS
from account_adapter import decode
from kit.contracts import dumps_json, timestamp
from kit.original_client import (OriginalSession, AutomationError,
                                 AmbiguousSubmission, load_profile,
                                 write_private_json)

UTC = dt.timezone.utc
KST = ZoneInfo('Asia/Seoul')
PRIVATE = ROOT / 'manual_private'
FOLDER = PRIVATE / 'validation'


class ValidationSession(OriginalSession):
    def __init__(self, *, uploads_enabled=False, **kwargs):
        self.uploads_enabled = uploads_enabled
        super().__init__(**kwargs)

    def _request(self, method, url, **kwargs):
        if method != 'GET' and not self.uploads_enabled:
            raise AutomationError('Read-only mode: upload disabled.')
        return super()._request(method, url, **kwargs)

    def _decision(self, raw, payload):
        if (payload.get('phase') != 'validation' or
                not str(payload.get('round_id', '')).startswith('validation-')):
            raise AutomationError('Only Validation decisions are permitted.')
        if getattr(self, 'expected_round', None) not in (None, payload.get('round_id')):
            raise AutomationError('Round changed during preparation; no new upload.')
        return super()._decision(raw, payload)

    def _submit(self, key, raw, filename, phase, **kwargs):
        if phase != 'validation' or filename != 'decision.json' or not key.startswith('decision:validation:'):
            raise AutomationError('Registration, Official and Final uploads are disabled.')
        return super()._submit(key, raw, filename, phase, **kwargs)


class Budget:
    """Reserve credits before source calls; failed requests are never refunded.

    The limit is for this entire continuation, not an assertion of account quota.
    Existing reservations survive restarts. Midnight resets do not enlarge it.
    """
    def __init__(self, path, limit):
        self.path, self.limit = Path(path), limit
        self.used = json.loads(self.path.read_text()).get('reserved', 0) if self.path.exists() else 0

    def reserve(self, count):
        if self.used + count > self.limit:
            raise AutomationError('Local source credit budget exhausted.')
        self.used += count
        write_private_json(self.path, dict(reserved=self.used, limit=self.limit))


class CountedFeed(Feed):
    def __init__(self, key, budget, emit, context):
        super().__init__(key, max_requests=30, progress=emit)
        self.budget = budget
        self.context_dir = context

    def snapshot(self, row, output):
        if getattr(self, 'expected_round', None) not in (None, row['id']):
            raise AutomationError('Round changed before source collection; no source request.')
        self.budget.reserve(30)
        self.requests = 0
        return super().snapshot(row, output)


def local_state():
    state = json.loads((FOLDER / 'agent_state.json').read_text())
    if state.get('phase') != 'validation' or state.get('model_identity') != public_model_identity('deeparies_hybrid'):
        raise AutomationError('Existing Validation state/model identity mismatch. Do not overwrite it.')
    if 'validation-2026-10-08-r1' not in state.get('rounds', {}):
        raise AutomationError('Original Round 1 agent state is missing.')
    return state


def restore_agent(state):
    agent = Agent('deeparies_hybrid')
    agent.peak = state['peak']
    agent.first = state['first']
    agent.next_clock = state.get('next_clock', -1)
    return agent


def current_row(schedule, now):
    return next((r for r in schedule['rounds'] if r['phase'] == 'validation'
                 and r['status'] != 'CANCELLED'
                 and timestamp(r['opens_at']) <= now < timestamp(r['deadline'])), None)


def lead_seconds(row):
    return 1800 if int(row['number']) == 1 else 900


def prior_session(day):
    cal = xc.get_calendar('XNYS', start=day[:4] + '-01-01', end=str(int(day[:4]) + 1) + '-12-31')
    return cal.previous_session(cal.date_to_session(day)).strftime('%Y-%m-%d')


def daily_ready(folder, day):
    frame = pd.read_csv(folder / 'daily_history.csv', dtype={'session_date': str})
    frame = frame[frame.session_date < day]
    if frame.empty or frame.duplicated(['symbol', 'session_date']).any():
        return False
    dates = sorted(frame.session_date.unique())
    if len(dates) < 147 or dates[-1] != prior_session(day):
        return False
    for _, group in frame.groupby('session_date'):
        if set(group.symbol) != set(SYMBOLS) or len(group) != 30:
            return False
    return bool(np.isfinite(frame[['open', 'high', 'low', 'close', 'volume']].to_numpy(float)).all())


def refresh_daily(feed, day, emit):
    """Fetch 30 complete, date-checked histories; publish only after all pass."""
    feed.budget.reserve(30)
    records, receipts = [], []
    with httpx.Client(timeout=20, follow_redirects=False) as http:
        for index, symbol in enumerate(SYMBOLS):
            time.sleep(max(0, 8.5 - (time.monotonic() - feed.last)))
            feed.last = time.monotonic()
            try:
                reply = http.get('https://api.twelvedata.com/time_series',
                    params=dict(symbol=symbol, interval='1day', outputsize=200,
                                timezone='America/New_York', adjust='none', prepost='false'),
                    headers={'Authorization': 'apikey ' + feed.key})
                data = reply.json()
            except Exception:
                raise AutomationError('Daily source request failed; original context retained.') from None
            meta = data.get('meta', {})
            if (reply.status_code != 200 or data.get('status') != 'ok' or
                    meta.get('symbol') != symbol or meta.get('currency') != 'USD' or
                    meta.get('exchange_timezone') != 'America/New_York'):
                raise AutomationError('Daily source refused or metadata invalid; original context retained.')
            seen = set()
            for bar in data.get('values', []):
                date = bar['datetime'][:10]
                dt.date.fromisoformat(date)
                if date in seen:
                    raise AutomationError('Duplicate source daily date.')
                seen.add(date)
                nums = [float(bar[k]) for k in ('open', 'high', 'low', 'close', 'volume')]
                op, hi, lo, close, volume = nums
                if (not np.isfinite(nums).all() or min(op, hi, lo, close) <= 0 or volume < 0
                        or lo > min(op, close) or hi < max(op, close)):
                    raise AutomationError('Invalid daily OHLCV.')
                if date < day:
                    records.append(dict(symbol=symbol, session_date=date,
                                        **dict(zip(('open', 'high', 'low', 'close', 'volume'), nums))))
            receipts.append(dict(symbol=symbol, received_at_utc=dt.datetime.now(UTC).isoformat()))
            emit(dict(status='REFRESHING_PRIOR_DAILY_INPUT', completed=index + 1, total=30))
    # Validate the newly returned dataset, not a merge that could conceal omissions.
    fresh = pd.DataFrame(records)
    dates = sorted(fresh.session_date.unique()) if not fresh.empty else []
    if not dates or len(dates) < 147 or dates[-1] != prior_session(day):
        raise AutomationError('Required prior-session daily source is incomplete.')
    if any(len(g) != 30 or set(g.symbol) != set(SYMBOLS) for _, g in fresh.groupby('session_date')):
        raise AutomationError('Daily input missing a symbol/date; no fallback used.')
    path = feed.context_dir / 'daily_history.csv'
    old = pd.read_csv(path, dtype={'session_date': str})
    merged = pd.concat([old, fresh]).drop_duplicates(['symbol', 'session_date'], keep='last')
    temporary = path.with_suffix('.csv.pending')
    merged.sort_values(['session_date', 'symbol']).to_csv(temporary, index=False)
    temporary.replace(path)
    write_private_json(feed.context_dir / 'daily_receipts.json', dict(before_session=day, receipts=receipts))
    emit(dict(status='PRIOR_DAILY_INPUT_READY', session=day, prior_session=dates[-1]))


def pending_validation(session):
    return [(k, op) for k, op in session.state['operations'].items()
            if k.startswith('decision:validation:') and op['state'] != 'finished']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--upload', action='store_true')
    parser.add_argument('--check-only', action='store_true', help='Server/account reads only; no source requests or uploads.')
    parser.add_argument('--offline-check', action='store_true')
    parser.add_argument('--status', action='store_true', help='Read the saved local runner status without authentication or network calls.')
    parser.add_argument('--remaining-credits', type=int, default=600)
    args = parser.parse_args()
    if args.status:
        status = PRIVATE / 'validation_watch_status.json'
        print(status.read_text() if status.exists() else '{"status":"NOT_STARTED"}')
        return
    if args.remaining_credits < 30:
        raise AutomationError('At least 30 source credits are required.')
    state = local_state()
    if args.offline_check:
        agent = restore_agent(state)
        print(dumps_json(dict(status='OFFLINE_CHECK_OK', phase='validation',
                             original_model_identity=state['model_identity'],
                             saved_rounds=list(state['rounds']), model_loaded=True,
                             daily_input_ready=daily_ready(ROOT / 'context', '2026-10-08'), uploads=0)))
        return
    token = getpass.getpass('Homepage personal API token (hidden): ').strip()
    key = ''
    secrets = [token]
    last_line = None
    def emit(value):
        nonlocal last_line
        safe = session_redact(value, secrets)
        line = dumps_json(safe)
        write_private_json(PRIVATE / 'validation_watch_status.json',
                           dict(checked_at_kst=dt.datetime.now(KST).isoformat(), **safe))
        if line != last_line:
            print(line, flush=True)
            last_line = line
    profile = load_profile(ROOT / 'profile99-production.json')
    options = dict(profile=profile, token=token,
                   checkpoint=PRIVATE / 'read_only_checkpoint.json',
                   credentials=PRIVATE / 'team_credentials.json', timeout=10, result_timeout=30)
    with ValidationSession(**options) as session:
        secrets.extend([session._team()['team_id'], session._team()['team_token']])
        session._preflight()
        schedule = session.schedule()
        portfolio = session.portfolio('validation')
        _, account = decode(portfolio, SYMBOLS, np.ones(30))
        own = session.round('validation-2026-10-08-r1')
        execution = [v.get('execution_status') for v in own.get('decisions', [])]
        if 'EXECUTED' not in execution:
            raise AutomationError('Original Round 1 execution not confirmed; preserve state and investigate.')
        now = session._now(schedule)
        upcoming = [r for r in schedule['rounds'] if r['phase'] == 'validation'
                    and r['status'] != 'CANCELLED' and timestamp(r['deadline']) > now]
        emit(dict(status='VALIDATION_SERVER_PREFLIGHT_OK', uploads_enabled=args.upload,
                  original_round_executed=True, cash=account['cash'],
                  nonzero_holdings=sum(q > 0 for q in account['shares']),
                  next_round=upcoming[0]['id'] if upcoming else None))
    if args.check_only:
        return
    if not args.upload:
        raise AutomationError('Use --check-only for read-only checks, or --upload for the authorized automatic run.')
    key = getpass.getpass('Twelve Data API key (hidden; memory only): ').strip()
    if not key:
        raise AutomationError('Empty source key.')
    secrets.append(key)
    budget = Budget(PRIVATE / 'validation_source_budget.json', args.remaining_credits)
    feed = CountedFeed(key, budget, emit, ROOT / 'context')
    agent = restore_agent(state)
    import fcntl
    lock_file = (PRIVATE / 'validation_watch.lock').open('a')
    try:
        try:
            fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise AutomationError('Another Validation runner is already active.') from None
        attempts, terminal, tracked = {}, set(), set()
        last_execution_check = 0.0
        emit(dict(status='VALIDATION_AUTOMATION_RUNNING', uploads_enabled=True,
                  phase='validation', local_credit_limit=budget.limit,
                  reserved_credits=budget.used, stop_at='live Validation final close'))
        while True:
            rid = None
            try:
                # Release the official checkpoint lock between passes so status queries remain possible.
                with ValidationSession(uploads_enabled=True, **options) as session:
                    for operation, op in pending_validation(session):
                        session._submit(operation, base64.b64decode(op['raw_b64']), 'decision.json', 'validation')
                        tracked.add(operation.split(':', 2)[2])
                        emit(dict(status='ORIGINAL_PENDING_SUBMISSION_RECOVERED', operation=operation))
                    schedule = session.schedule()
                    now = session._now(schedule)
                    if tracked and time.monotonic() - last_execution_check >= 60:
                        last_execution_check = time.monotonic()
                        for tracked_id in list(tracked):
                            execution_round = session.round(tracked_id)
                            executions = [v.get('execution_status') for v in execution_round.get('decisions', [])]
                            emit(dict(status='OFFICIAL_EXECUTION_CHECK', round_id=tracked_id,
                                      round_status=execution_round['round']['status'],
                                      execution_statuses=executions))
                            if any(v in ('EXECUTED', 'HELD', 'EXECUTION_FAILED') for v in executions):
                                tracked.discard(tracked_id)
                                account_raw = session.portfolio('validation')
                                _, marked = decode(account_raw, SYMBOLS, np.ones(30))
                                emit(dict(status='OFFICIAL_ACCOUNT_AFTER_EXECUTION', round_id=tracked_id,
                                          cash=marked['cash'], reported_nav=marked['reported_nav'],
                                          nonzero_holdings=sum(q > 0 for q in marked['shares'])))
                    rows = [r for r in schedule['rounds'] if r['phase'] == 'validation']
                    if now >= max(timestamp(r['close_time']) for r in rows):
                        emit(dict(status='VALIDATION_WINDOW_ENDED', official_started=False,
                                  note='Submission loop ended; outstanding server executions must still be checked.'))
                        return
                    row = current_row(schedule, now)
                    if row is None:
                        future = [r for r in rows if r['status'] != 'CANCELLED' and timestamp(r['deadline']) > now]
                        emit(dict(status='WAITING_FOR_VALIDATION_WINDOW', next_round=future[0]['id'] if future else None))
                    elif row['id'] in terminal:
                        emit(dict(status='ROUND_ALREADY_HANDLED', round_id=row['id']))
                    elif session._occupied(session.round(row['id'])):
                        terminal.add(row['id'])
                        emit(dict(status='EXISTING_SUBMISSION_PRESERVED', round_id=row['id']))
                    elif now < timestamp(row['deadline']) - dt.timedelta(seconds=lead_seconds(row)):
                        emit(dict(status='WAITING_FOR_INPUT_COLLECTION_TIME', round_id=row['id'],
                                  collect_at_kst=(timestamp(row['deadline']) - dt.timedelta(seconds=lead_seconds(row))).astimezone(KST).isoformat()))
                    elif (timestamp(row['deadline']) - now).total_seconds() < 420 and row['id'] not in state['rounds']:
                        terminal.add(row['id'])
                        emit(dict(status='INSUFFICIENT_COLLECTION_TIME_NO_UPLOAD', round_id=row['id']))
                    else:
                        rid = row['id']
                        session.expected_round = feed.expected_round = rid
                        day = timestamp(row['execution_time']).astimezone(ZoneInfo('America/New_York')).date().isoformat()
                        attempts[rid] = attempts.get(rid, 0) + 1
                        if not daily_ready(feed.context_dir, day):
                            refresh_daily(feed, day, emit)
                        result = run_once(session, agent, feed, state, FOLDER, True,
                                          collection_lead_seconds=lead_seconds(row))
                        emit(dict(result, reserved_credits=budget.used))
                        if result.get('status') in ('NATIVE_CLIENT_RESULT', 'HOLD_NO_UPLOAD', 'SLOT_CONSUMED', 'ALREADY_FINISHED', 'RECOVERED_ORIGINAL_OPERATION'):
                            terminal.add(rid)
                            if result.get('status') in ('NATIVE_CLIENT_RESULT', 'RECOVERED_ORIGINAL_OPERATION'):
                                tracked.add(rid)
            except AmbiguousSubmission:
                emit(dict(status='STOPPED_AMBIGUOUS_UPLOAD',
                          note='Original checkpoint retained. No replacement or blind POST retry.'))
                raise SystemExit(2)
            except AutomationError as error:
                if 'credit budget exhausted' in str(error):
                    emit(dict(status='STOPPED_SOURCE_BUDGET_EXHAUSTED', reserved_credits=budget.used))
                    raise SystemExit(2)
                emit(dict(status='VALIDATION_RETRY_OR_SKIP', error=str(error)))
                # Never issue a replacement after an uncertain upload; next pass recovers its original operation.
                if rid is not None and attempts.get(rid, 0) >= 2:
                    terminal.add(rid)
                    emit(dict(status='ROUND_INPUT_OR_RUNTIME_FAILED_NO_REPLACEMENT', round_id=rid))
            except (ValueError, KeyError, AssertionError, OSError) as error:
                emit(dict(status='STOPPED_INPUT_OR_STATE_ERROR', error_type=type(error).__name__))
                raise SystemExit(2)
            time.sleep(20)
    finally:
        feed.key = ''
        key = token = ''
        lock_file.close()


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        write_private_json(PRIVATE / 'validation_watch_status.json',
                           dict(status='STOPPED_BY_USER', checked_at_kst=dt.datetime.now(KST).isoformat()))
        print('Stopped by user. Existing submissions and recovery state retained.', flush=True)
    except AutomationError as error:
        print('Stopped: ' + str(error), flush=True)
        sys.exit(2)
    except Exception as error:
        print('Stopped: local runtime failed (' + type(error).__name__ + '). No credentials printed.', flush=True)
        sys.exit(2)
