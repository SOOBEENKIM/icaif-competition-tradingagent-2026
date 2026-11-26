"""공식 원장 GET 조회와 로컬 판단을 연결한다. 제출·모델 추론·유료 호출은 하지 않는다."""
import datetime as dt
from decimal import Decimal, localcontext
import json
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo

from runtime_support import HERE, ROOT, PRIVATE, STATE, load_private_input
sys.path.insert(0, str(ROOT/'agent'))
from kit.original_client import OriginalSession, AutomationError, load_profile, write_private_json
from kit.contracts import timestamp

KST = ZoneInfo('Asia/Seoul')


class ReadOnlySession(OriginalSession):
    def _request(self, method, url, **kwargs):
        if method != 'GET':
            raise AutomationError('라운드 보고서는 GET 조회만 허용합니다.')
        return super()._request(method, url, **kwargs)

    def save_credentials(self, *args, **kwargs):
        raise AutomationError('라운드 보고서는 인증을 변경하지 않습니다.')


def read_local(path, default):
    return json.loads(path.read_text()) if path.exists() else default


def percentage(current, previous):
    if previous is None or Decimal(str(previous)) <= 0:
        return None
    with localcontext() as ctx:
        ctx.prec = 50
        return str((Decimal(str(current))/Decimal(str(previous))-1)*100)


def build_report(schedule, ledger, local, client, service):
    now = timestamp(schedule['current_time'])
    history = sorted(ledger.get('nav_history', []), key=lambda x: timestamp(x['as_of']))
    initial = next((h['nav'] for h in history if h['kind']=='INITIAL'), None)
    marks = {}
    previous = None
    for h in history:
        if h.get('event_key'):
            marks[h['event_key']] = dict(nav=h['nav'], previous_nav=previous,
                return_pct=percentage(h['nav'], previous), cumulative_return_pct=percentage(h['nav'], initial))
        previous = h['nav']
    executions = {x['round_id']:x for x in ledger.get('rounds', [])}
    rows, alerts = [], []
    official = sorted((x for x in schedule['rounds'] if x['phase']=='official'),
                      key=lambda x: timestamp(x['execution_time']))
    for row in official:
        rid = row['id']; decision = local.get('rounds', {}).get(rid, {})
        done = executions.get(rid); action = decision.get('action')
        if not done and not decision and timestamp(row['deadline']) > now:
            continue
        trades = [{k:t.get(k) for k in ('symbol','side','shares_delta','price','notional','fee')}
                  for t in ledger.get('transactions', []) if t['round_id']==rid]
        op = client.get('operations', {}).get('decision:official:'+rid, {})
        native = op.get('result', {})
        if done:
            status = '거래 체결 완료' if trades else 'HOLD 평가 완료' if action=='HOLD' else '거래 없는 공식 평가 완료'
        elif row['status']=='CANCELLED':
            status = '공식 취소'
        elif action=='HOLD':
            status = 'HOLD 판단 완료 · 공식 평가 대기'
        elif action=='TRADE':
            status = 'TRADE 판단 완료 · 공식 체결 대기'
        else:
            status = '마감까지 로컬 판단 기록 없음'
            alerts.append(rid+': '+status)
        if not done and row['status']!='CANCELLED' and now > timestamp(row['execution_time'])+dt.timedelta(minutes=20):
            alerts.append(rid+': 공식 체결·평가 원장이 20분 이상 지연됨')
        if action=='TRADE' and done and done.get('decision_status')!='VALID':
            alerts.append(rid+': TRADE 판단과 공식 실행 결과를 확인해야 함')
        mark = marks.get(rid, {})
        rows.append(dict(round_id=rid, number=row['number'], status=status, local_action=action,
            decided_at_kst=timestamp(decision['as_of']).astimezone(KST).isoformat() if decision.get('as_of') else None,
            deadline_kst=timestamp(row['deadline']).astimezone(KST).isoformat(),
            execution_time_kst=timestamp(row['execution_time']).astimezone(KST).isoformat(),
            official_valuation_complete=done is not None, native_submission_id=op.get('submission_id'),
            validation_status=native.get('validation_status'), official_decision_status=done.get('decision_status') if done else None,
            trades=trades, fee=done.get('fee') if done else None,
            nav=mark.get('nav'), previous_nav=mark.get('previous_nav'),
            return_pct=mark.get('return_pct'), cumulative_return_pct=mark.get('cumulative_return_pct')))
    if service.get('ActiveState') != 'active':
        alerts.append('자동 제출 서비스가 실행 상태가 아니거나 서비스 상태 조회에 실패함')
    upcoming = next((r for r in official if timestamp(r['execution_time']) > now and r['status']!='CANCELLED'), None)
    return dict(checked_at_kst=now.astimezone(KST).isoformat(), service=service, rounds=rows, alerts=alerts,
        next_execution_kst=timestamp(upcoming['execution_time']).astimezone(KST).isoformat() if upcoming else None,
        return_definition='직전 공식 NAV 평가점 대비 현재 라운드 NAV 변화율. 수수료 포함. 실시간 시세 수익률이 아님.',
        no_trade_definition='로컬 HOLD 판단과 공식 거래 없는 평가는 구분한다. 판단 기록 없는 누락을 HOLD로 표시하지 않는다.',
        notifications_enabled=False, notification_note='보고서 준비만 완료. dot 예약 등록·발송은 별도이며 현재 미등록.',
        paid_api_calls=0, uploads=0)


def render(report):
    lines=['공식 라운드 보고서 — '+report['checked_at_kst'], report['return_definition'], '']
    for row in report['rounds']:
        lines.append(row['round_id']+' | '+row['status'])
        for t in row['trades']:
            lines.append(f"  {t['symbol']} {t['side']} {Decimal(t['shares_delta']):,.6f}주, 가격 ${Decimal(t['price']):,.4f}")
        if row['return_pct'] is not None:
            lines.append(f"  라운드 {Decimal(row['return_pct']):+.6f}% / 누적 {Decimal(row['cumulative_return_pct']):+.6f}% / NAV ${Decimal(row['nav']):,.2f} / 수수료 ${Decimal(row['fee']):,.2f}")
        else:
            lines.append('  라운드 수익률: 공식 평가 미완료')
    lines.extend('확인 필요: '+a for a in report['alerts'])
    lines.append('dot 예약: 미등록. 이 파일 생성은 알림 발송을 뜻하지 않음.')
    return '\n'.join(lines)+'\n'


def main():
    cfg, reason = load_private_input()
    if cfg is None:
        raise AutomationError(reason)
    with ReadOnlySession(profile=load_profile(ROOT/'agent/profile99-production.json'),
            token=cfg['CODABENCH_TOKEN'], credentials=PRIVATE/'native_team_credentials.json',
            checkpoint=PRIVATE/'round-report/client_checkpoint.json', timeout=15) as session:
        schedule, ledger = session.schedule(), session.ledger('official')
    try:
        result = subprocess.run(['systemctl','--user','show','icaif-official.service',
            '-p','ActiveState','-p','SubState','-p','UnitFileState'], capture_output=True,text=True,timeout=10)
        service = dict(line.split('=',1) for line in result.stdout.splitlines() if '=' in line)
    except (OSError, subprocess.TimeoutExpired):
        service = {'ActiveState':'조회 실패'}
    folder = PRIVATE/'official/production'
    report = build_report(schedule,ledger,read_local(folder/'agent_state.json',{}),
                          read_local(folder/'client_checkpoint.json',{}),service)
    write_private_json(STATE/'round-report.json', report)
    text = render(report)
    tmp = STATE/'ROUND_REPORT_KO.txt.pending'; tmp.write_text(text); tmp.chmod(0o600)
    tmp.replace(STATE/'ROUND_REPORT_KO.txt')
    print(text)


if __name__=='__main__':
    try:
        main()
    except Exception as error:
        # 네트워크 예외 객체에는 인증값이 있을 수 있어 원문을 출력하지 않는다.
        print(json.dumps({'status':'공식 라운드 보고 조회 실패','error_type':type(error).__name__,
                          '내용':'이전 보고서는 과거 기록이며 최신 상태로 해석하지 마세요.'},ensure_ascii=False))
        raise SystemExit(1)
