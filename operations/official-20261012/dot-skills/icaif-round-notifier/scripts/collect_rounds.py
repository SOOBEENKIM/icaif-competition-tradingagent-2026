"""공식 GET 원장과 로컬 판단에서 알림용 허용 필드만 추출한다. 발송은 하지 않는다."""
import argparse
from decimal import Decimal, localcontext
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

OPS = Path('/home/ssd-990/soobeenkim/icaif_competition_tradingagent_2026/operations/official-20261012')
sys.path.insert(0, str(OPS))
import round_report as report


def cash_percent(cash, nav):
    if cash is None or nav is None or Decimal(str(nav)) <= 0:
        return None
    with localcontext() as ctx:
        ctx.prec = 50
        return str(Decimal(str(cash)) / Decimal(str(nav)) * 100)


def revision(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(',', ':')).encode()).hexdigest()


def build_snapshot(schedule, ledger, local, client, service, hold_reasons=None):
    base = report.build_report(schedule, ledger, local, client, service)
    history = sorted(ledger.get('nav_history', []), key=lambda h: report.timestamp(h['as_of']))
    marks = {h.get('event_key'): h for h in history if h.get('event_key')}
    previous_times = {}
    previous = None
    for mark in history:
        if mark.get('event_key'):
            previous_times[mark['event_key']] = previous
        previous = mark['as_of']
    initial = next((h['nav'] for h in history if h.get('kind') == 'INITIAL'), None)
    alerts = list(base['alerts'])
    events = []
    scheduled = {r['id']: r for r in schedule['rounds'] if r['phase'] == 'official'}
    now = report.timestamp(schedule['current_time'])
    for row in base['rounds']:
        row = dict(row)
        rid = row['round_id']
        round_info = scheduled[rid]
        cancelled = round_info['status'] == 'CANCELLED'
        missing = row['local_action'] not in ('TRADE', 'HOLD')
        if missing and not cancelled and now >= report.timestamp(round_info['deadline']):
            alerts.append(rid + ': 마감까지 로컬 판단 기록 없음')
            row['status'] = '판단 기록 없음 · 공식 평가 완료' if row['official_valuation_complete'] else '판단 기록 없음'
        if row['local_action'] == 'HOLD' and row['trades']:
            alerts.append(rid + ': 로컬 HOLD와 공식 거래 기록 불일치')
        if row['official_valuation_complete'] and row['nav'] is None:
            alerts.append(rid + ': 공식 실행 기록은 있으나 NAV 평가점 없음')
        mark = marks.get(rid, {})
        row.update(key='official:' + rid,
                   ready=cancelled or (row['official_valuation_complete'] and row['nav'] is not None),
                   valuation_at_kst=report.timestamp(mark['as_of']).astimezone(report.KST).isoformat() if mark else None,
                   previous_valuation_at_kst=report.timestamp(previous_times[rid]).astimezone(report.KST).isoformat() if previous_times.get(rid) else None,
                   cash=mark.get('cash'), cash_weight_pct=cash_percent(mark.get('cash'), mark.get('nav')),
                   hold_reason=(hold_reasons or {}).get(rid) if row['local_action'] == 'HOLD' else None)
        if cancelled:
            row['status'] = '공식 취소'
        row['revision'] = revision(row)
        events.append(row)
    latest = history[-1] if history else None
    account = None
    if latest:
        account = dict(valuation_at_kst=report.timestamp(latest['as_of']).astimezone(report.KST).isoformat(),
                       valuation_kind=latest.get('kind'), nav=latest['nav'], cash=latest.get('cash'),
                       cash_weight_pct=cash_percent(latest.get('cash'), latest['nav']),
                       cumulative_return_pct=report.percentage(latest['nav'], initial),
                       total_fees=ledger.get('totals', {}).get('total_fees'))
        account['revision'] = revision(account)
    return dict(schema_version=1, status='조회 완료', checked_at_kst=base['checked_at_kst'],
                source='공식 원장 GET 및 로컬 판단 기록', events=events, latest_account=account,
                service=service, alerts=sorted(set(alerts)), next_execution_kst=base['next_execution_kst'],
                return_definition=base['return_definition'], uploads=0, paid_api_calls=0,
                notification_sent=False, schedule_registration_performed=False)


def collect():
    cfg, reason = report.load_private_input()
    if cfg is None:
        raise RuntimeError('기존 인증 설정을 확인할 수 없습니다.')
    # 거래 실행기의 checkpoint를 세션에 넘기지 않는다. 조회 전용 잠금·상태를 사용한다.
    with report.ReadOnlySession(profile=report.load_profile(report.ROOT/'agent/profile99-production.json'),
                                token=cfg['CODABENCH_TOKEN'], credentials=report.PRIVATE/'native_team_credentials.json',
                                checkpoint=report.PRIVATE/'dot-notifier/client_checkpoint.json', timeout=15) as session:
        schedule, ledger = session.schedule(), session.ledger('official')
    result = subprocess.run(['systemctl', '--user', 'show', 'icaif-official.service',
                             '-p', 'ActiveState', '-p', 'SubState', '-p', 'UnitFileState'],
                            capture_output=True, text=True, timeout=10)
    service = dict(line.split('=', 1) for line in result.stdout.splitlines() if '=' in line) if result.returncode == 0 else {}
    folder = report.PRIVATE/'official/production'
    local = report.read_local(folder/'agent_state.json', {})
    client = report.read_local(folder/'client_checkpoint.json', {})
    reasons = {}
    for rid, decision in local.get('rounds', {}).items():
        if decision.get('action') != 'HOLD' or not re.fullmatch(r'official-\d{4}-\d{2}-\d{2}-r[1-7]', rid):
            continue
        trace = report.read_local(folder/'rounds'/rid/'trace.json', {})
        reason = trace.get('answer', {}).get('detail', {}).get('HOLD_reason')
        # 임의 문자열·계정 정보가 보고서로 전달되지 않도록 알려진 사유만 표시한다.
        reasons[rid] = '비용·위험 반영 후 예상 순이득 부족' if reason == 'no_estimated_net_gain' else '사유 미확인'
    return build_snapshot(schedule, ledger, local, client, service, reasons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--save', action='store_true', help='전용 스냅샷을 저장하고 요약만 출력')
    args = parser.parse_args()
    snapshot = collect()
    if args.save:
        target = OPS/'state/dot-notifier/snapshot.json'
        target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        report.write_private_json(target, snapshot)
        output = {k: snapshot[k] for k in ['status', 'checked_at_kst', 'latest_account', 'alerts',
                                           'notification_sent', 'schedule_registration_performed']}
        output.update(snapshot_path=str(target), event_count=len(snapshot['events']),
                      ready_count=sum(e['ready'] for e in snapshot['events']),
                      latest_event=snapshot['events'][-1] if snapshot['events'] else None)
    else:
        output = snapshot
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        print(json.dumps({'status': '조회 실패', 'error_type': type(error).__name__,
                          '내용': '이전 스냅샷은 최신 상태가 아닙니다. 인증·예외 원문은 출력하지 않습니다.'}, ensure_ascii=False))
        raise SystemExit(1)
