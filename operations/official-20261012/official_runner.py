"""0원·CPU 실행 경로. 기본 모드는 업로드 없는 점검이며 원본을 수정하지 않는다."""
import argparse
import base64
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

from runtime_support import (HERE, ROOT, PRIVATE, STATE, CANDIDATE, IDENTITY,
                             import_preserved, load_private_input, verify_preservation)

preserved = import_preserved()
np, pd, UTC = preserved.np, preserved.pd, preserved.UTC
OriginalSession, AutomationError, AmbiguousSubmission = preserved.OriginalSession, preserved.AutomationError, preserved.AmbiguousSubmission
OfficialSession, Budget = preserved.OfficialSession, preserved.Budget
current_row, lead_seconds = preserved.current_row, preserved.lead_seconds
final_close_confirmed, probe_folder = preserved.final_close_confirmed, preserved.probe_folder
timestamp, run_once = preserved.timestamp, preserved.run_once
write_private_json, SYMBOLS = preserved.write_private_json, preserved.SYMBOLS
load_profile, decode = preserved.load_profile, preserved.decode


def verify_free_data_plan(config, budget, expected_requests=60):
    budget.reserve()
    try:
        with preserved.httpx.Client(timeout=20, follow_redirects=False) as client:
            response = client.get('https://api.twelvedata.com/api_usage',
                headers={'Authorization': 'apikey ' + config['TWELVEDATA_API_KEY']})
            usage = response.json()
        if response.status_code != 200 or usage.get('plan_category') != 'basic':
            raise AutomationError('무료 Basic 데이터 계정 확인 실패: 수집 중지')
        used = usage.get('daily_usage')
        if not isinstance(used, int) or used + expected_requests > 750:
            raise AutomationError('계정의 무료 일일 잔여 한도 부족: 수집 중지')
        write_private_json(STATE/'data-quota-check.json', dict(
            status='무료 Basic 확인', checked_at_utc=dt.datetime.now(UTC).isoformat(),
            daily_usage=used, safety_ceiling=750, planned_requests=expected_requests))
    except AutomationError:
        raise
    except Exception:
        raise AutomationError('데이터 무료 한도 조회 실패: 수집 중지') from None


class RuntimeAgent:
    """유료 호출과 LLM 캐시를 읽지 않고 기존 동치 fallback만 주입한다."""
    def __init__(self, agent, config, folder, **unused):
        self.agent = agent
        self.agent.source_folder = folder / 'source'
        self.agent.context_folder = folder / 'context'

    def __getattr__(self, name):
        return getattr(self.agent, name)

    def decide(self, observation):
        return self.agent.decide(dict(observation, llm_signal={
            'status': 'fallback', 'reason': 'zero_cost_deterministic_policy'}))


def emit(status, **details):
    # 호출자는 공개 가능한 숫자·상태만 전달한다. 인증·원시 서버 응답을 받지 않는다.
    value = dict(status=status, checked_at_utc=dt.datetime.now(UTC).isoformat(),
                 paid_llm_requests=0, **details)
    write_private_json(STATE / 'status.json', value)
    print(json.dumps(value, ensure_ascii=False), flush=True)


def deployment_identity():
    names = ['official_runner.py', 'runtime_support.py']
    return hashlib.sha256(json.dumps({n: hashlib.sha256((HERE/n).read_bytes()).hexdigest()
                                    for n in names}, sort_keys=True).encode()).hexdigest()


def check_release():
    release = json.loads((HERE / 'readiness.json').read_text())
    required = ('offline_verified', 'authenticated_preflight_verified',
                'live_input_and_dry_run_verified', 'external_data_eligibility_verified')
    if release.get('candidate_identity') != IDENTITY or release.get('deployment_identity') != deployment_identity():
        raise AutomationError('운영 코드 또는 후보의 준비 검증이 일치하지 않습니다.')
    if not all(release.get(k) is True for k in required):
        raise AutomationError('제출 준비 검사 미완료: 업로드를 차단했습니다.')


def prepare_session(config, folder, upload=False):
    native_credentials = PRIVATE / 'native_team_credentials.json'
    options = dict(profile=load_profile(ROOT/'agent/profile99-production.json'),
                   token=config['CODABENCH_TOKEN'], credentials=native_credentials,
                   checkpoint=folder/'client_checkpoint.json', timeout=15, result_timeout=30,
                   uploads_enabled=upload)
    # 등록을 새로 하거나 팀 토큰을 바꾸지 않는다. 사용자가 입력한 기존 팀만 연결한다.
    with OfficialSession(**options) as session:
        if not session.creds:
            session.save_credentials(config['team_id'], config['team_token'])
        elif any(session.creds[k] != config[k] for k in ('team_id', 'team_token')):
            raise AutomationError('입력 팀과 기존 운영 팀이 다릅니다. 원본 상태를 보존했습니다.')
    return options


def run(config, mode, check_only=False, once=False, prepare_now=False):
    upload = mode == 'production'
    if prepare_now and upload:
        raise AutomationError('조기 준비는 업로드 없는 점검 전용입니다.')
    verify_preservation()
    if upload:
        check_release()
        preserved.promotion_gate(CANDIDATE, True)
    folder = PRIVATE / 'official' / mode
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    options = prepare_session(config, folder, upload=upload)
    with OfficialSession(**options) as session:
        session._preflight()
        schedule = session.schedule()
        account = session.portfolio('official')
        _, decoded = decode(account, SYMBOLS, np.ones(30))
        if not schedule.get('universe_confirmed'):
            raise AutomationError('공식 종목 확인 실패')
        write_private_json(STATE / 'authenticated-preflight.json', dict(
            status='통과', checked_at_utc=dt.datetime.now(UTC).isoformat(),
            official_schedule_rounds=sum(r['phase']=='official' for r in schedule['rounds']),
            existing_holdings=any(q > 0 for q in decoded['shares']),
            real_uploads=0))
        emit('인증 및 공식 계좌 읽기 점검 통과', mode=mode, uploads_enabled=upload)
        if check_only:
            return

    context = folder / 'context'
    if not context.exists():
        shutil.copytree(ROOT/'agent/context', context)
    agent = preserved.LiveAgent(CANDIDATE)
    identity = agent.policy.artifact_identity()
    if identity != IDENTITY:
        raise AutomationError('후보 identity 불일치')
    preserved.live_module.RUNTIME_IDENTITY_PROVIDER = agent.policy.artifact_identity
    sp = folder / 'agent_state.json'
    code_identity = deployment_identity()
    state = json.loads(sp.read_text()) if sp.exists() else dict(
        policy='deeparies_hybrid', model_identity=identity, phase='official', run_mode=mode,
        rounds={}, peak=1e6, first=True, selected_candidate=CANDIDATE,
        deployment_identity=code_identity)
    if any(state.get(k) != v for k, v in dict(model_identity=identity, phase='official',
            run_mode=mode, selected_candidate=CANDIDATE, deployment_identity=code_identity).items()):
        raise AutomationError('계좌 상태와 코드가 다릅니다. 새 계좌를 만들지 않고 중지합니다.')
    if state.get('policy_checkpoint'):
        agent.restore_state(state['policy_checkpoint'])
    elif state['rounds'] or any(q > 0 for q in decoded['shares']):
        raise AutomationError('기존 보유 계좌의 모델 checkpoint 복구가 필요합니다.')
    runtime = RuntimeAgent(agent, {}, folder)
    budget = Budget(PRIVATE/'source_budget.json', limit=600)
    feed = preserved.RuntimeFeed(config['TWELVEDATA_API_KEY'], budget,
                                 lambda v: emit('입력 수집 중', completed=v.get('completed'), total=v.get('total')), context)
    completed, tracked = set(), set()
    last_check = 0.
    last_wait = None
    while True:
        if deployment_identity() != code_identity:
            raise AutomationError('운영 중 코드 변경을 감지했습니다. 자동 제출을 중지합니다.')
        with OfficialSession(**options) as session:
            if upload:
                check_release()
                for key, operation in list(session.state['operations'].items()):
                    if key.startswith('decision:official:'):
                        rid = key.split(':', 2)[2]
                        if rid not in completed:
                            tracked.add(rid)
                        if operation['state'] != 'finished':
                            session._submit(key, base64.b64decode(operation['raw_b64']), 'decision.json', 'official')
            schedule = session.schedule()
            now = session._now(schedule)
            rows = [r for r in schedule['rounds'] if r['phase'] == 'official']
            if len(rows) != 105:
                raise AutomationError('공식 일정이 검증된 105라운드 계약과 다릅니다.')
            if time.monotonic() - last_check >= 60:
                for rid in list(tracked):
                    detail = session.round(rid)
                    write_private_json(folder/'execution'/f'{rid}.json', detail)
                    statuses = [d.get('execution_status') for d in detail.get('decisions', [])]
                    if detail['round']['status'] in ('COMPLETED', 'CANCELLED') or any(
                            s in ('EXECUTED', 'HELD', 'EXECUTION_FAILED') for s in statuses):
                        agent.observe_execution(detail)
                        state['policy_checkpoint'] = agent.export_state()
                        write_private_json(sp, state)
                        tracked.discard(rid)
                        completed.add(rid)
                        emit('체결 확인 및 모델 상태 저장', round_id=rid, mode=mode)
                last_check = time.monotonic()
            end = max(timestamp(r['close_time']) for r in rows)
            if now >= end:
                if tracked:
                    wait = '최종 체결 확인 대기'
                elif not final_close_confirmed(session.ledger('official'), end):
                    wait = '공식 최종 종가 평가 대기'
                else:
                    write_private_json(folder/'final_ledger.json', session.ledger('official'))
                    emit('공식 거래 종료 확인', mode=mode)
                    return
            else:
                row = current_row(schedule, now)
                wait = '다음 공식 라운드 대기'
                if row is not None:
                    if any(timestamp(next(r for r in rows if r['id']==rid)['execution_time']) <
                           timestamp(row['execution_time']) for rid in tracked):
                        wait = '이전 라운드 체결 확인 대기'
                    elif row['id'] in state['rounds']:
                        # 저장 TRADE도 run_once로 보내 원래 bytes/계좌로 복구한다.
                        result = run_once(session, runtime, feed, state, folder, upload, lead_seconds(row))
                        wait = '현재 라운드 처리 완료'
                        if upload and result['status'] in ('NATIVE_CLIENT_RESULT','ALREADY_FINISHED','RECOVERED_ORIGINAL_OPERATION','SLOT_CONSUMED'):
                            tracked.add(row['id'])
                    elif not prepare_now and now < timestamp(row['deadline']) - dt.timedelta(seconds=lead_seconds(row)):
                        wait = '실시간 입력 수집 시각 대기'
                    else:
                        day = timestamp(row['execution_time']).astimezone(preserved.ZoneInfo('America/New_York')).date().isoformat()
                        ready = preserved.daily_ready(context, day)
                        if (timestamp(row['deadline'])-now).total_seconds() < (420 if ready else 840):
                            wait = '수집 시간 부족으로 이번 라운드 제출 없음'
                        else:
                            session.expected_round = feed.expected_round = row['id']
                            verify_free_data_plan(config, budget, 30 if ready else 60)
                            if not ready:
                                preserved.refresh_daily(feed, day, lambda v: emit('일봉 갱신 중', completed=v.get('completed')), timestamp(row['deadline']))
                            lead = (timestamp(row['deadline'])-now).total_seconds()+1 if prepare_now else lead_seconds(row)
                            result = run_once(session, runtime, feed, state, folder, upload, lead)
                            emit('라운드 판단 완료', mode=mode, round_id=row['id'], result_status=result['status'])
                            if not upload and result['status'] in ('DRY_RUN_TARGET_VALIDATED', 'HOLD_NO_UPLOAD'):
                                write_private_json(STATE/'live-dry-run.json', dict(status='통과',
                                    checked_at_utc=dt.datetime.now(UTC).isoformat(), round_id=row['id'],
                                    candidate_identity=identity, deployment_identity=code_identity, real_uploads=0))
                            if upload and result['status'] in ('NATIVE_CLIENT_RESULT','ALREADY_FINISHED','RECOVERED_ORIGINAL_OPERATION','SLOT_CONSUMED'):
                                tracked.add(row['id'])
                            wait = '현재 라운드 처리 완료'
            if wait != last_wait:
                emit(wait, mode=mode, uploads_enabled=upload)
                last_wait = wait
            if once:
                return
        time.sleep(20)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=('dry_run', 'production'), default='dry_run')
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--once', action='store_true')
    parser.add_argument('--prepare-now', action='store_true')
    args = parser.parse_args()
    os.umask(0o077)
    PRIVATE.mkdir(exist_ok=True, mode=0o700)
    STATE.mkdir(exist_ok=True, mode=0o700)
    with (PRIVATE/'runner.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            emit('다른 공식 운영 프로세스가 이미 실행 중')
            return 78
        last_reason = None
        while True:
            config, reason = load_private_input()
            if config is not None:
                break
            if reason != last_reason:
                emit(reason, mode=args.mode, uploads_enabled=False)
                last_reason = reason
            if args.once or args.check_only:
                return 78
            time.sleep(30)
        try:
            run(config, args.mode, args.check_only, args.once, args.prepare_now)
        except AmbiguousSubmission:
            emit('제출 결과 불명확: 원본 checkpoint 보존, 수동 복구 확인 필요')
            return 78
        except AutomationError as error:
            # AutomationError는 원본 클라이언트의 비밀 제외 고정 오류 문구만 사용한다.
            emit('운영 확인 필요', reason=str(error), uploads_enabled=False)
            return 78
        except Exception as error:
            emit('로컬 오류로 중지', error_type=type(error).__name__, uploads_enabled=False)
            return 78
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
