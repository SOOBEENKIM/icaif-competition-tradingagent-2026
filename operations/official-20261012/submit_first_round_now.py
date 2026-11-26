"""사용자가 명시적으로 요청한 첫 라운드 즉시 제출. 기존 공식 검증·checkpoint를 사용한다."""
import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import official_runner as r

ROUND_ID = 'official-2026-10-12-r1'


def submit():
    r.check_release()
    r.verify_preservation()
    subprocess.run([sys.executable, '-B', str(r.HERE/'verify_environment.py')], check=True)
    r.preserved.promotion_gate(r.CANDIDATE, True)
    config, reason = r.load_private_input()
    if config is None:
        raise r.AutomationError(reason)
    folder = r.PRIVATE/'official/production'
    options = r.prepare_session(config, folder, upload=True)
    with r.OfficialSession(**options) as session:
        session._preflight()
        schedule = session.schedule()
        row = r.current_row(schedule, session._now(schedule))
        if row is None or row['id'] != ROUND_ID:
            raise r.AutomationError('요청한 첫 라운드의 공식 접수 창이 아닙니다.')
        session.expected_round = ROUND_ID
        context = folder/'context'
        if not context.exists():
            shutil.copytree(r.ROOT/'agent/context', context)
        agent = r.preserved.LiveAgent(r.CANDIDATE)
        identity = agent.policy.artifact_identity()
        if identity != r.IDENTITY:
            raise r.AutomationError('후보 identity 불일치')
        r.preserved.live_module.RUNTIME_IDENTITY_PROVIDER = agent.policy.artifact_identity
        sp = folder/'agent_state.json'
        expected = dict(policy='deeparies_hybrid', model_identity=identity, phase='official',
                        run_mode='production', selected_candidate=r.CANDIDATE,
                        deployment_identity=r.deployment_identity())
        state = json.loads(sp.read_text()) if sp.exists() else dict(expected, rounds={}, peak=1e6, first=True)
        if any(state.get(k) != v for k, v in expected.items()):
            raise r.AutomationError('기존 제출 서비스와 모델 상태가 다릅니다.')
        _, account = r.decode(session.portfolio('official'), r.SYMBOLS, r.np.ones(30))
        if state.get('policy_checkpoint'):
            agent.restore_state(state['policy_checkpoint'])
        elif state['rounds'] or any(q > 0 for q in account['shares']):
            raise r.AutomationError('기존 계좌의 모델 checkpoint가 없습니다.')
        runtime = r.RuntimeAgent(agent, {}, folder)
        budget = r.Budget(r.PRIVATE/'source_budget.json', limit=600)
        feed = r.preserved.RuntimeFeed(config['TWELVEDATA_API_KEY'], budget,
            lambda v: r.emit('첫 라운드 즉시 제출 입력 수집 중', completed=v.get('completed'),
                             total=v.get('total'), mode='production', uploads_enabled=True), context)
        feed.expected_round = ROUND_ID
        day = r.timestamp(row['execution_time']).astimezone(r.preserved.ZoneInfo('America/New_York')).date().isoformat()
        ready = r.preserved.daily_ready(context, day)
        key = 'decision:official:'+ROUND_ID
        if ROUND_ID not in state['rounds'] and key not in session.state['operations']:
            if session._occupied(session.round(ROUND_ID)):
                raise r.AutomationError('이미 접수된 첫 라운드입니다. 새 파일을 만들지 않습니다.')
            r.verify_free_data_plan(config, budget, 30 if ready else 60)
            if not ready:
                r.preserved.refresh_daily(feed, day,
                    lambda v: r.emit('첫 라운드 일봉 갱신 중', completed=v.get('completed')),
                    r.timestamp(row['deadline']))
        # 입력 수집 선호 시각만 당긴다. 공식 창·마감·계좌·중복 검사는 원래 run_once가 수행한다.
        lead = (r.timestamp(row['deadline'])-r.timestamp(row['opens_at'])).total_seconds()
        result = r.run_once(session, runtime, feed, state, folder, True, lead)
        op = session.state['operations'].get(key, {})
        detail = session.round(ROUND_ID)
        report = dict(status='첫 라운드 즉시 처리 결과', checked_at_utc=dt.datetime.now(r.UTC).isoformat(),
                      round_id=ROUND_ID, result_status=result['status'],
                      native_submission_id=op.get('submission_id'), native_operation_state=op.get('state'),
                      official_round_status=detail['round']['status'],
                      decision_statuses=[{k:d.get(k) for k in ('selection_status','execution_status','validation_status')}
                                         for d in detail.get('decisions',[])],
                      paid_llm_requests=0, runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        r.write_private_json(r.STATE/'first-round-submission.json', report)
        print(json.dumps(report, ensure_ascii=False), flush=True)
        r.emit('첫 라운드 즉시 처리 완료', mode='production', uploads_enabled=True,
               round_id=ROUND_ID, result_status=result['status'])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--upload', action='store_true', required=True)
    parser.parse_args()
    os.umask(0o077)
    with (r.PRIVATE/'runner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            submit()
        except r.AutomationError as error:
            r.emit('첫 라운드 즉시 제출 확인 필요', reason=str(error), uploads_enabled=False)
            return 78
        except Exception as error:
            r.emit('첫 라운드 로컬 오류', error_type=type(error).__name__, uploads_enabled=False)
            return 78
    return 0


if __name__=='__main__':
    raise SystemExit(main())
