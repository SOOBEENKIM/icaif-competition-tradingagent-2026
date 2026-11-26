"""Read-only server preflight and private JSON export. No submission endpoint calls."""
import argparse, datetime as dt, getpass, json, os, time
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
from live import Feed, run_once, account_identity, public_model_identity
from policy import Agent, SYMBOLS, ROOT
from account_adapter import decode
from kit.original_client import OriginalSession, load_profile, AutomationError, write_private_json
from kit.contracts import dumps_json, timestamp

class ReadOnlySession(OriginalSession):
    def _request(self, method, url, **kwargs):
        if method != 'GET':
            raise AutomationError('Manual preparation permits GET only; upload is disabled.')
        return super()._request(method, url, **kwargs)

def collection_lead_seconds(row, start_now=False):
    # R1 is before the regular session starts. With prepost=false the available
    # minute bars belong to the preceding session. Leave a larger upload margin.
    if start_now:
        return (timestamp(row['deadline'])-timestamp(row['opens_at'])).total_seconds()
    return 1800 if int(row['number']) == 1 else 720

def export_decision(session, state, round_id, folder):
    saved = state['rounds'][round_id]
    if saved['action'] == 'HOLD':
        return dict(status='HOLD_NO_UPLOAD', round_id=round_id)
    schedule = session.schedule(); now = session._now(schedule)
    row = next((r for r in schedule['rounds'] if r['id'] == round_id), None)
    if row is None or row['phase'] != state['phase'] or row['status'] == 'CANCELLED' or not timestamp(row['opens_at']) <= now < timestamp(row['deadline']):
        raise AutomationError('Requested round is closed or cancelled; do not upload.')
    if session._occupied(session.round(round_id)):
        raise AutomationError('This round already has an attributable submission; do not upload again.')
    if account_identity(session.portfolio(state['phase'])) != saved['account_identity']:
        raise AutomationError('Holdings changed after inference; prepared file is not usable.')
    creds = session._team()
    payload = dict(submission_type='decision', team_id=creds['team_id'], team_token=creds['team_token'], phase=state['phase'], round_id=round_id, weights=saved['weights'])
    session._validated(dumps_json(payload).encode(), payload, 'decision.json', schedule)
    path = folder / 'rounds' / round_id / 'decision.json'
    if path.exists() and json.loads(path.read_text()) != payload:
        raise AutomationError('Existing round file differs; refusing to replace a prepared decision.')
    write_private_json(path, payload)
    return dict(status='READY_FOR_MANUAL_UPLOAD', round_id=round_id, file=str(path.resolve()),
                deadline_kst=timestamp(row['deadline']).astimezone(ZoneInfo('Asia/Seoul')).isoformat(),
                execution_kst=timestamp(row['execution_time']).astimezone(ZoneInfo('Asia/Seoul')).isoformat(),
                stock_weight=sum(saved['weights'].values()), cash_weight=1-sum(saved['weights'].values()),
                uploads=0, contains_private_team_token=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=['validation','official'], default='validation')
    parser.add_argument('--round-id', default='validation-2026-10-08-r1')
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--start-now', action='store_true', help='Collect immediately inside the requested open round window.')
    parser.add_argument('--credentials', type=Path)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--private-dir', type=Path, default=ROOT/'manual_private')
    parser.add_argument('--context-dir', type=Path, default=ROOT/'context')
    parser.add_argument('--remaining-credits', type=int, default=30)
    args = parser.parse_args()
    if args.remaining_credits < 30 and not args.check_only:
        raise AutomationError('At least 30 available Twelve Data credits are required.')
    token = os.environ.get('CODABENCH_TOKEN') or getpass.getpass('Homepage personal API token (hidden): ').strip()
    private = args.private_dir.resolve(); private.mkdir(parents=True,exist_ok=True,mode=0o700)
    credentials = args.credentials or private/'team_credentials.json'
    checkpoint = args.checkpoint or private/'read_only_checkpoint.json'
    with ReadOnlySession(profile=load_profile(ROOT/'profile99-production.json'), token=token,
                         checkpoint=checkpoint, credentials=credentials) as session:
        if not session.creds:
            team_id = getpass.getpass('Registered TEAM_ID (hidden): ').strip()
            team_token = getpass.getpass('Original TEAM_TOKEN (hidden): ').strip()
            session.save_credentials(team_id,team_token)
        session._preflight()
        schedule = session.schedule(); now = session._now(schedule)
        row = next((r for r in schedule['rounds'] if r['id']==args.round_id and r['phase']==args.phase),None)
        if row is None or row['status']=='CANCELLED' or not timestamp(row['opens_at'])<=now<timestamp(row['deadline']):
            raise AutomationError('Requested round is not currently open; no data requests or uploads.')
        if session._occupied(session.round(args.round_id)):
            raise AutomationError('Round slot is already consumed; do not submit another file.')
        portfolio=session.portfolio(args.phase)
        _, account=decode(portfolio,SYMBOLS,np.ones(30))
        report=dict(status='SERVER_CONNECTION_OK',phase=args.phase,round_id=args.round_id,
                    checked_at=schedule.get('current_time'),
                    deadline_kst=timestamp(row['deadline']).astimezone(ZoneInfo('Asia/Seoul')).isoformat(),
                    execution_kst=timestamp(row['execution_time']).astimezone(ZoneInfo('Asia/Seoul')).isoformat(),
                    cash=account['cash'],nonzero_holdings=sum(q>0 for q in account['shares']),
                    approved_participant=True,universe_confirmed=True,slot_empty=True,uploads=0)
        write_private_json(private/'connection_check.json',report)
        print(dumps_json(report),flush=True)
        if args.check_only:return
        key=getpass.getpass('Twelve Data API key (hidden; memory only): ').strip()
        print('30 Twelve Data GET requests; keys are never printed. No automatic upload. Team token is saved only in private local credentials/decision files.',flush=True)
        if input('Type PREPARE to collect and generate the submission file: ').strip()!='PREPARE':
            print('Cancelled; uploads=0.');return
        agent=Agent(); identity=public_model_identity('deeparies_hybrid')
        folder=private/args.phase; state_path=folder/'agent_state.json'
        state=json.loads(state_path.read_text()) if state_path.exists() else dict(policy='deeparies_hybrid',model_identity=identity,phase=args.phase,rounds={},peak=1e6,first=True)
        if state['model_identity']!=identity or state['phase']!=args.phase:
            raise AutomationError('Model or phase changed; preserve state and use a different private directory.')
        agent.peak=state['peak'];agent.first=state['first'];agent.next_clock=state.get('next_clock',-1)
        feed=Feed(key,max_requests=30,progress=lambda item:print(dumps_json(item),flush=True));feed.context_dir=args.context_dir
        announced=False
        try:
            while True:
                latest=session.schedule();clock=session._now(latest)
                current=next((r for r in latest['rounds'] if r['id']==args.round_id),None)
                if current is None or current['status']=='CANCELLED' or not timestamp(current['opens_at'])<=clock<timestamp(current['deadline']):
                    raise AutomationError('Requested window expired or changed; no upload.')
                # Leave time for the user's manual upload after the 30 source reads.
                lead_seconds=collection_lead_seconds(current,args.start_now)
                ready=timestamp(current['deadline'])-dt.timedelta(seconds=lead_seconds)
                if clock<ready:
                    if not announced:
                        print('Waiting for collection start: '+ready.astimezone(ZoneInfo('Asia/Seoul')).isoformat(),flush=True);announced=True
                    time.sleep(min(30,max(1,(ready-clock).total_seconds())));continue
                result=run_once(session,agent,feed,state,folder,False,collection_lead_seconds=lead_seconds)
                if result.get('round_id')!=args.round_id:
                    raise AutomationError('Unexpected active round; no file prepared.')
                if result['status'] in ('DRY_RUN_TARGET_VALIDATED','DRY_RUN_ALREADY_PREPARED'):
                    result=export_decision(session,state,args.round_id,folder)
                print(dumps_json(result),flush=True)
                break
        finally:feed.key='';key=''

if __name__=='__main__':
    try:main()
    except (AutomationError,KeyboardInterrupt) as error:
        print('Stopped:',str(error) or 'Cancelled','; uploads=0.');raise SystemExit(2)
    except Exception:
        print('Stopped: connection/input/model check failed. Do not upload. No credentials printed; uploads=0.');raise SystemExit(2)
