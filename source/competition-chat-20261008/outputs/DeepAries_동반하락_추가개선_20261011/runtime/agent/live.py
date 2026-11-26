"""Native scheduled uploads. Default is dry-run; --upload explicitly enables it.

An upload never substitutes for HOLD. Credentials and API keys are never printed.
The policy is the private DeepAries/statistical hybrid research extension.
"""
from pathlib import Path
import argparse,base64,datetime as dt,getpass,hashlib,json,os,time
import numpy as np,httpx
from policy import Agent,SYMBOLS,ROOT
from kit.original_client import OriginalSession,load_profile,AutomationError,write_private_json
from kit.contracts import dumps_json,timestamp
from kit.config import load_environment
from account_adapter import decode
from context import enrich,update_hourly
UTC=dt.timezone.utc

def digest(x):return hashlib.sha256(dumps_json(x).encode()).hexdigest()
def account_identity(portfolio):
    _,account=decode(portfolio,SYMBOLS,np.ones(30))
    return digest(dict(cash=account['cash'],shares=account['shares']))

RUNTIME_IDENTITY_PROVIDER=None
def public_model_identity(name):
    if RUNTIME_IDENTITY_PROVIDER is not None:return RUNTIME_IDENTITY_PROVIDER()
    assets={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(ROOT.glob('intraday_head_h*.json'))}
    runner=ROOT.parent/'official_runner.py'
    return digest(dict(policy=name,runtime_python_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(ROOT.rglob('*.py'))},official_runner_sha256=hashlib.sha256(runner.read_bytes()).hexdigest() if runner.exists() else None,model_sha256=hashlib.sha256((ROOT/'model.pt').read_bytes()).hexdigest(),forecast_assets=assets,config=json.loads((ROOT/'model_config.json').read_text())))

def verify_running_identity(state):
    if state.get('model_identity') and public_model_identity(state.get('policy','deeparies_hybrid'))!=state['model_identity']:
        raise AutomationError('Runtime files changed; restart with a reviewed version and separate state before any new upload.')

class Feed:
    def __init__(self,key,max_requests=240,progress=None):self.key=key;self.last=0.;self.requests=0;self.max_requests=max_requests;self.progress=progress
    def snapshot(self,row,output):
        parsed={}
        # Source-bar prices and actual received timestamps, no future fills.
        deadline=timestamp(row['deadline']);prices=[];ends=[];received=[]
        with httpx.Client(timeout=20,follow_redirects=False) as http:
            for s in SYMBOLS:
                cache=output/'source'/f"{row['id']}_{s}.json"
                if cache.exists():
                    saved=json.loads(cache.read_text());now=dt.datetime.now(UTC)
                    age=(now-timestamp(saved['received_at_utc'])).total_seconds()
                    if saved.get('symbol')==s and 0<=age<=300 and timestamp(saved['bar_end_utc'])<=now and timestamp(saved['bar_end_utc'])<deadline and saved.get('bars'):
                        prices.append(saved['known_close']);ends.append(saved['bar_end_utc']);received.append(saved['received_at_utc']);parsed[s]=saved['bars'];continue
                delay=max(0,8.5-(time.monotonic()-self.last))
                if dt.datetime.now(UTC)+dt.timedelta(seconds=delay+22)>=deadline:raise AutomationError('Insufficient time to finish input collection; no upload.')
                if self.requests>=self.max_requests:raise AutomationError('Local source request budget exhausted; no upload.')
                time.sleep(delay)
                if getattr(self,'before_request',None):self.before_request(deadline)
                self.last=time.monotonic();self.requests+=1
                try:
                    r=http.get('https://api.twelvedata.com/time_series',params=dict(symbol=s,interval='1min',outputsize=120,timezone='America/New_York',adjust='none',prepost='false'),headers={'Authorization':'apikey '+self.key,'Accept':'application/json'})
                    now=dt.datetime.now(UTC);data=r.json()
                except Exception:raise AutomationError('Market data request failed; no upload.') from None
                if r.status_code!=200 or data.get('status')!='ok':raise AutomationError('Market data service refused a request; no upload.')
                meta=data.get('meta',{})
                if meta.get('symbol')!=s or meta.get('exchange_timezone')!='America/New_York' or meta.get('currency')!='USD':raise AutomationError('Market data symbol/timezone/currency mismatch; no upload.')
                eligible=[];seen=set();parsed[s]=[]
                for bar in data.get('values',[]):
                    start=__import__('pandas').Timestamp(bar['datetime']).tz_localize('America/New_York').to_pydatetime();end=start+dt.timedelta(minutes=1)
                    if start in seen:raise AutomationError('Duplicate market data bar; no upload.')
                    seen.add(start);numbers=[float(bar[k]) for k in ['open','high','low','close','volume']];op,hi,lo,cl,vol=numbers
                    if not np.isfinite(numbers).all() or min(op,hi,lo,cl)<=0 or vol<0 or lo>min(op,cl) or hi<max(op,cl):raise AutomationError('Invalid market OHLCV; no upload.')
                    if end<=now and end<deadline and (start.hour,start.minute)>=(9,30) and (start.hour,start.minute)<(16,0):eligible.append((end,cl));parsed[s].append(dict(bar_start_utc=start.astimezone(UTC).isoformat(),open=op,high=hi,low=lo,close=cl,volume=vol))
                if not eligible:raise AutomationError('No completed regular-session source bar; no upload.')
                end,price=max(eligible);prices.append(price);ends.append(end.astimezone(UTC).isoformat());received.append(now.isoformat())
                # Store only parsed numeric source information, never headers or source error strings.
                write_private_json(output/'source'/f"{row['id']}_{s}.json",dict(symbol=s,known_close=price,bar_end_utc=end.astimezone(UTC).isoformat(),received_at_utc=now.isoformat(),adjust_requested='none',organizer_feed_verified=False,bars=parsed[s]))
                if self.progress:self.progress(dict(status='COLLECTING_INPUT',completed=len(prices),total=len(SYMBOLS),symbol=s))
        update_hourly(self.context_dir,parsed)
        asof=dt.datetime.now(UTC)
        return enrich(dict(session_date=timestamp(row['execution_time']).astimezone(__import__('zoneinfo').ZoneInfo('America/New_York')).date().isoformat(),
            round_id=row['id'],round_number=int(row['number']),known_prices=prices,known_bar_ends_utc=ends,as_of=asof.isoformat(),decision_cutoff_utc_exclusive=row['deadline'],actual_received_at_utc=received,
            historical_available_at_verified=False,actual_received_before_decision_verified=True,availability_meaning='These observations were actually received in this live run; no historical availability certification',organizer_feed_verified=False),self.context_dir)

def run_once(session,agent,feed,state,folder,upload=False,collection_lead_seconds=360):
    verify_running_identity(state)
    if state.get('run_mode') != ('production' if upload else 'dry_run'):
        raise AutomationError('Dry-run and production must use separate state and checkpoints.')
    phase=state['phase'];schedule=session.schedule();now=session._now(schedule)
    rows=[r for r in schedule['rounds'] if r['phase']==phase and r['status']!='CANCELLED']
    row=next((r for r in rows if timestamp(r['opens_at'])<=now<timestamp(r['deadline'])),None)
    if row is None:return dict(status='WAITING_FOR_ROUND')
    if now<timestamp(row['deadline'])-dt.timedelta(seconds=collection_lead_seconds):return dict(status='WAITING_FOR_INPUT_COLLECTION_TIME',round_id=row['id'])
    rid=row['id'];key='decision:'+phase+':'+rid
    # Recover the original upload operation before computing another decision.
    op=session.state['operations'].get(key)
    if op:
        if op['state']=='finished':return dict(status='ALREADY_FINISHED',round_id=rid)
        if not upload:return dict(status='PENDING_ORIGINAL_OPERATION_REQUIRES_RECOVERY',round_id=rid)
        result=session._submit(key,base64.b64decode(op['raw_b64']),'decision.json',phase)
        return dict(status='RECOVERED_ORIGINAL_OPERATION',round_id=rid,result=result)
    if session._occupied(session.round(rid)):return dict(status='SLOT_CONSUMED',round_id=rid)
    # One immutable agent decision per round; deliberate HOLD stays HOLD on restart.
    if rid in state['rounds']:
        saved=state['rounds'][rid]
        if saved['action']=='HOLD':return dict(status='HOLD_NO_UPLOAD',round_id=rid,reused=True)
        if not upload:return dict(status='DRY_RUN_ALREADY_PREPARED',round_id=rid,reused=True)
        if account_identity(session.portfolio(phase))!=saved['account_identity']:raise AutomationError('Account differs from the prepared decision; no upload.')
        creds=session._team();payload=dict(submission_type='decision',team_id=creds['team_id'],team_token=creds['team_token'],phase=phase,round_id=rid,weights=saved['weights'])
        verify_running_identity(state)
        result=session._decision(dumps_json(payload).encode(),payload)
        return dict(status='NATIVE_CLIENT_RESULT',round_id=rid,result=result,reused=True)
    obs=feed.snapshot(row,folder)
    ordered=sorted(rows,key=lambda r:timestamp(r['execution_time']))
    obs['decision_clock']=next(i for i,r in enumerate(ordered) if r['id']==rid)
    # Fetch the actual current holdings after collection, not an old local portfolio.
    portfolio=session.portfolio(phase);identity=account_identity(portfolio);_,account=decode(portfolio,SYMBOLS,np.asarray(obs['known_prices']))
    obs.update(cash=account['cash'],shares=account['shares']);answer=agent.decide(obs)
    current=session.schedule();now=session._now(current)
    freshrow=next((r for r in current['rounds'] if r['id']==rid),None)
    if freshrow is None or freshrow['status']=='CANCELLED' or not timestamp(freshrow['opens_at'])<=now<timestamp(freshrow['deadline']):raise AutomationError('Window changed/expired during inference; no upload.')
    if timestamp(obs['as_of'])>now+dt.timedelta(seconds=10):raise AutomationError('Source receipt/server clock mismatch; no upload.')
    if account_identity(session.portfolio(phase))!=identity:raise AutomationError('Account changed during inference; no upload.')
    if any(timestamp(t)>timestamp(obs['as_of']) for t in obs['actual_received_at_utc']):raise AutomationError('Input receipt occurs after decision; no upload.')
    write_private_json(folder/'rounds'/rid/'trace.json',dict(observation=obs,answer=answer))
    state['rounds'][rid]=dict(action=answer['action'],as_of=obs['as_of'],weights=answer['weights'],account_identity=identity);state['peak']=agent.peak;state['first']=agent.first;state['next_clock']=agent.next_clock;state['startup_policy_state']=agent.startup_state
    if hasattr(agent,'export_state'):state['policy_checkpoint']=agent.export_state()
    write_private_json(folder/'agent_state.json',state)
    if answer['action']=='HOLD':return dict(status='HOLD_NO_UPLOAD',round_id=rid)
    creds=session._team();payload=dict(submission_type='decision',team_id=creds['team_id'],team_token=creds['team_token'],phase=phase,round_id=rid,weights=answer['weights'])
    raw=dumps_json(payload).encode();session._validated(raw,payload,'decision.json',current)
    if not upload:
        # Dry-run records weights, not organizer credentials or uploadable secret files.
        return dict(status='DRY_RUN_TARGET_VALIDATED',round_id=rid,weights=answer['weights'],cash_weight=answer['cash_weight'])
    # The official client rechecks the clock/slot and durably recovers uncertain POSTs.
    verify_running_identity(state)
    result=session._decision(raw,payload)
    return dict(status='NATIVE_CLIENT_RESULT',round_id=rid,result=result)

def main():
    p=argparse.ArgumentParser();p.add_argument('--policy',default='deeparies_hybrid',choices=['deeparies_hybrid']);p.add_argument('--phase',choices=['validation','official'],default='validation');p.add_argument('--profile',type=Path,default=ROOT/'profile99-production.json');p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--credentials',type=Path,required=True);p.add_argument('--state-dir',type=Path,required=True);p.add_argument('--env',type=Path);p.add_argument('--upload',action='store_true');p.add_argument('--once',action='store_true');p.add_argument('--max-wait-seconds',type=float,default=3600);p.add_argument('--source-request-budget',type=int,default=240);p.add_argument('--context-dir',type=Path,default=ROOT/'context');args=p.parse_args()
    load_environment(args.env);token=os.environ.get('CODABENCH_TOKEN')
    if not token:raise AutomationError('Set CODABENCH_TOKEN locally; do not paste it into chat.')
    key=getpass.getpass('Twelve Data API key (hidden; memory only): ');feed=Feed(key,args.source_request_budget);feed.context_dir=args.context_dir;agent=Agent(args.policy)
    args.state_dir.mkdir(parents=True,exist_ok=True);sp=args.state_dir/'agent_state.json';identity=public_model_identity(args.policy)
    state=json.loads(sp.read_text()) if sp.exists() else dict(policy=args.policy,model_identity=identity,phase=args.phase,run_mode='production' if args.upload else 'dry_run',rounds={},peak=1e6,first=True)
    if state['model_identity']!=identity or state['phase']!=args.phase:raise AutomationError('Agent/phase changed. Preserve the original state and use a separate directory.')
    agent.peak=state['peak'];agent.first=state['first'];agent.next_clock=state.get('next_clock',-1);agent.startup_state=state.get('startup_policy_state');start=time.monotonic()
    try:
        with OriginalSession(profile=load_profile(args.profile),token=token,checkpoint=args.checkpoint,credentials=args.credentials) as session:
            while True:
                result=run_once(session,agent,feed,state,args.state_dir,args.upload)
                # No token, API key, source error or credential-bearing payload is printed.
                print(dumps_json(session_redact(result,[token,key,session.creds.get('team_id',''),session.creds.get('team_token','')])),flush=True)
                if args.once or time.monotonic()-start>=args.max_wait_seconds:break
                time.sleep(30)
    finally:feed.key='';key=''

def session_redact(v,secrets=()):
    from kit.original_client import redact
    return redact(v,secrets)
if __name__=='__main__':
    try:main()
    except AutomationError as e:print('Error:',str(e));raise SystemExit(2)
    except Exception:print('Error: local runtime failed; inspect private trace. No credentials printed.');raise SystemExit(2)
