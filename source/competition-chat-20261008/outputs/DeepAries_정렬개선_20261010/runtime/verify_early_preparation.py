"""Read-only real APIs well before first execution. Never simulate server time."""
from pathlib import Path
import datetime as dt,json,fcntl,shutil
import official_runner as r
from live import public_model_identity
from account_adapter import decode
from kit.contracts import dumps_json
from kit.original_client import write_private_json,load_profile

def main():
    root=r.ROOT;folder=root/'private/official/early_read_only';folder.mkdir(parents=True,exist_ok=True);folder.chmod(0o700)
    shared=root.parents[1]/'DeepAries_추가개선_20261010/runtime/private/official'
    locks=[]
    for path in [root/'private/official/runner.lock',shared/'runner.lock']:
        path.parent.mkdir(parents=True,exist_ok=True);lock=path.open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(lock)
    cfg=json.loads((root/'private/runtime_secrets.json').read_text())
    context=folder/'context'
    if not context.exists():shutil.copytree(root/'agent/context',context)
    def emit(v):print(dumps_json(v),flush=True)
    budget=r.Budget(shared/'source_budget.json',600)
    feed=r.RuntimeFeed(cfg['TWELVEDATA_API_KEY'],budget,emit,context)
    agent=r.Agent();wrapped=r.RuntimeAgent(agent,cfg,folder,llm_requests_enabled=False)
    wrapped.context_folder=context;agent.context_folder=context
    identity=public_model_identity('deeparies_hybrid')
    with r.OfficialSession(uploads_enabled=False,profile=load_profile(root/'agent/profile99-production.json'),token=cfg['CODABENCH_TOKEN'],credentials=r.CREDENTIALS,checkpoint=folder/'client_checkpoint.json',timeout=15,result_timeout=30) as session:
        session._preflight();schedule=session.schedule();row=next(x for x in schedule['rounds'] if x['phase']=='official');day=r.timestamp(row['execution_time']).astimezone(r.ZoneInfo('America/New_York')).date().isoformat()
        if not r.daily_ready(context,day):raise r.AutomationError('Required completed daily context missing; no extra automatic requests.')
        account=session.portfolio('official');emit(dict(status='OFFICIAL_READ_ONLY_PREFLIGHT_OK',round_id=row['id'],before_window=r.timestamp(schedule['current_time'])<r.timestamp(row['opens_at']),mutations=session.mutations))
        o=feed.snapshot(row,folder);_,decoded=decode(account,r.SYMBOLS,r.np.asarray(o['known_prices']));o.update(cash=decoded['cash'],shares=decoded['shares'],decision_clock=0);answer=wrapped.decide(o)
        if answer['action']=='TRADE':
            credentials=session._team();payload=dict(submission_type='decision',team_id=credentials['team_id'],team_token=credentials['team_token'],phase='official',round_id=row['id'],weights=answer['weights']);session._validated(dumps_json(payload).encode(),payload,'decision.json',schedule)
        if session.mutations or session.state.get('operations'):raise r.AutomationError('Read-only invariant failed')
        write_private_json(folder/'trace.json',dict(observation=o,answer=answer))
        record=dict(status='EARLY_READ_ONLY_PREPARATION_PASS',checked_at_utc=dt.datetime.now(r.UTC).isoformat(),round_id=row['id'],actual_server_time=schedule['current_time'],before_official_window=r.timestamp(schedule['current_time'])<r.timestamp(row['opens_at']),official_window_open=r.timestamp(row['opens_at'])<=r.timestamp(schedule['current_time'])<r.timestamp(row['deadline']),first_deadline_utc=row['deadline'],early_relative_to_planned_collection=True,official_cash=decoded['cash'],nonzero_holdings=sum(q>0 for q in decoded['shares']),action=answer['action'],stock_weight=sum(answer['weights'].values()) if answer['weights'] else None,aligned_status=answer['detail'].get('aligned_status'),aligned_reason=answer['detail'].get('aligned_reason'),actual_live_source_receipts=True,formal_window_submission_test=False,first_official_weights_finalized=False,official_uploads=0,non_GET_requests=session.mutations,LLM_calls=0,LLM_mode='deterministic fallback; external requests disabled',source_requests_this_probe=feed.requests,local_reserved_today=budget.used,model_identity=identity,model_identity_still_matches=identity==public_model_identity('deeparies_hybrid'))
        write_private_json(root.parent/'official_early_read_only_verification.json',record);emit(record)
if __name__=='__main__':
    try:main()
    except Exception as exc:print(dumps_json(dict(status='EARLY_READ_ONLY_FAILED',error_type=type(exc).__name__,uploads=0)));raise SystemExit(2)
