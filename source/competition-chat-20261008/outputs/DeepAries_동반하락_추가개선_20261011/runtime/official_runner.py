"""Official account only. Read-only dry-run is the default; --upload is explicit."""
from pathlib import Path
import argparse,base64,datetime as dt,fcntl,json,os,shutil,sys,time,re
from zoneinfo import ZoneInfo
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'agent'))
sys.path.insert(0,str(ROOT.parent))
from live_adapter import LiveAgent,promotion_gate
import live as live_module
import httpx,numpy as np,pandas as pd
from live import Feed,run_once,public_model_identity,session_redact
from policy import Agent,SYMBOLS
from kit.original_client import OriginalSession,AutomationError,AmbiguousSubmission,load_profile,write_private_json
from kit.contracts import timestamp,dumps_json
from account_adapter import decode
UTC=dt.timezone.utc
PRIVATE=ROOT/'private'
CREDENTIALS=ROOT.parents[1]/'DeepAries_지속개선/agent/manual_private/team_credentials.json'
class OfficialSession(OriginalSession):
    def __init__(self,*,uploads_enabled=False,**kwargs):
        self.uploads_enabled=uploads_enabled;self.mutations=0
        super().__init__(**kwargs)
    def _request(self,method,url,**kwargs):
        if method!='GET':
            if not self.uploads_enabled:raise AutomationError('Dry-run forbids every mutation.')
            self.mutations+=1
        return super()._request(method,url,**kwargs)
    def _decision(self,raw,payload):
        if payload.get('phase')!='official' or not payload.get('round_id','').startswith('official-'):
            raise AutomationError('Only Official decisions are permitted.')
        if getattr(self,'expected_round',payload['round_id'])!=payload['round_id']:
            raise AutomationError('Round changed; no new upload.')
        return super()._decision(raw,payload)
    def _submit(self,key,raw,filename,phase,**kwargs):
        if phase!='official' or filename!='decision.json' or not key.startswith('decision:official:'):
            raise AutomationError('Registration, Validation and Final uploads are forbidden.')
        return super()._submit(key,raw,filename,phase,**kwargs)
class Budget:
    """Reserve each request durably. Shared dry/production ledger, UTC daily reset.

    Local ceiling leaves space for unrelated usage; it is not account quota.
    Eight-and-a-half second spacing also persists across restarts.
    """
    def __init__(self,path,limit=600,clock=None,sleep=time.sleep):
        self.path=Path(path);self.limit=limit;self.clock=clock or (lambda:dt.datetime.now(UTC));self.sleep=sleep
        self.used=0
    def reserve(self,deadline=None):
        state=json.loads(self.path.read_text()) if self.path.exists() else {'days':{},'last_request':None}
        now=self.clock();last=timestamp(state['last_request']) if state['last_request'] else None
        delay=max(0.,8.5-(now-last).total_seconds()) if last else 0.
        if deadline and now+dt.timedelta(seconds=delay+22)>=deadline:raise AutomationError('Insufficient source request time; no upload.')
        self.sleep(delay);now=self.clock();day=now.date().isoformat();used=state['days'].get(day,0)
        if used>=self.limit:raise AutomationError('Local UTC source credit budget exhausted.')
        state['days'][day]=used+1;state['last_request']=now.isoformat();state['daily_limit']=self.limit
        write_private_json(self.path,state);self.used=used+1
class RuntimeFeed(Feed):
    def __init__(self,key,budget,emit,context):
        super().__init__(key,max_requests=30,progress=emit)
        self.context_dir=context;self.budget=budget;self.before_request=budget.reserve
    def snapshot(self,row,output):
        if getattr(self,'expected_round',row['id'])!=row['id']:raise AutomationError('Unexpected source round.')
        self.requests=0
        return super().snapshot(row,output)
def prior_session(day):
    import exchange_calendars as xc
    c=xc.get_calendar('XNYS',start=day[:4]+'-01-01',end=str(int(day[:4])+1)+'-12-31')
    return c.previous_session(c.date_to_session(day)).strftime('%Y-%m-%d')
def daily_ready(folder,day):
    f=pd.read_csv(folder/'daily_history.csv',dtype={'session_date':str});f=f[f.session_date<day]
    dates=sorted(f.session_date.unique())
    return bool(dates and len(dates)>=147 and dates[-1]==prior_session(day) and not f.duplicated(['symbol','session_date']).any() and np.isfinite(f[['open','high','low','close','volume']].to_numpy(float)).all() and all(len(g)==30 and set(g.symbol)==set(SYMBOLS) for _,g in f.groupby('session_date')))
def refresh_daily(feed,day,emit,deadline):
    records=[];receipts=[];cache=feed.context_dir/'daily_cache'/day
    with httpx.Client(timeout=20,follow_redirects=False) as h:
        for i,s in enumerate(SYMBOLS):
            path=cache/(s+'.json')
            if path.exists():
                saved=json.loads(path.read_text());rows=saved['rows'];received=saved['received_at_utc']
            else:
                feed.budget.reserve(deadline)
                try:
                    r=h.get('https://api.twelvedata.com/time_series',params=dict(symbol=s,interval='1day',outputsize=200,timezone='America/New_York',adjust='none',prepost='false'),headers={'Authorization':'apikey '+feed.key});d=r.json()
                except Exception:raise AutomationError('Daily source network failed; original context retained.') from None
                m=d.get('meta',{})
                if r.status_code!=200 or d.get('status')!='ok' or m.get('symbol')!=s or m.get('currency')!='USD' or m.get('exchange_timezone')!='America/New_York':raise AutomationError('Invalid daily source metadata; original context retained.')
                rows=[];seen=set();received=dt.datetime.now(UTC).isoformat()
                for b in d.get('values',[]):
                    date=b['datetime'][:10];dt.date.fromisoformat(date)
                    if date in seen:raise AutomationError('Duplicate daily source date.')
                    seen.add(date);nums=[float(b[k]) for k in ('open','high','low','close','volume')];op,hi,lo,cl,vol=nums
                    if not np.isfinite(nums).all() or min(op,hi,lo,cl)<=0 or vol<0 or lo>min(op,cl) or hi<max(op,cl):raise AutomationError('Invalid daily OHLCV.')
                    if date<day:rows.append(dict(symbol=s,session_date=date,**dict(zip(('open','high','low','close','volume'),nums))))
                if len(rows)<147 or max(x['session_date'] for x in rows)!=prior_session(day):raise AutomationError('Daily response misses required prior session.')
                write_private_json(path,dict(rows=rows,received_at_utc=received))
            records.extend(rows);receipts.append(dict(symbol=s,received_at_utc=received));emit(dict(status='REFRESHING_PRIOR_DAILY_INPUT',completed=i+1,total=30))
    fresh=pd.DataFrame(records)
    if any(len(g)!=30 or set(g.symbol)!=set(SYMBOLS) for _,g in fresh.groupby('session_date')):raise AutomationError('Daily histories have incompatible dates.')
    path=feed.context_dir/'daily_history.csv';old=pd.read_csv(path,dtype={'session_date':str});merged=pd.concat([old,fresh]).drop_duplicates(['symbol','session_date'],keep='last')
    pending=path.with_suffix('.csv.pending');merged.sort_values(['session_date','symbol']).to_csv(pending,index=False);pending.replace(path)
    write_private_json(feed.context_dir/'daily_receipts.json',dict(before_session=day,receipts=receipts))
    if not daily_ready(feed.context_dir,day):raise AutomationError('Daily readiness verification failed.')
    emit(dict(status='PRIOR_DAILY_INPUT_READY',session=day,prior_session=prior_session(day)))
class RuntimeAgent:
    def __init__(self,agent,config,folder,llm_requests_enabled=True,shared_llm_ledger=None):
        self.agent=agent;self.config=config;self.folder=folder;self.llm_requests_enabled=llm_requests_enabled;self.shared_llm_ledger=shared_llm_ledger
        self.agent.source_folder=folder/'source';self.agent.context_folder=folder/'context'
    def __getattr__(self,name):return getattr(self.agent,name)
    def decide(self,o):
        if self.agent.config.get('llm_enabled'):
            from llm_signal import classify
            path=self.folder/'llm_cache'/(o['session_date']+'.json')
            if path.exists():
                signal=json.loads(path.read_text())
                if timestamp(signal['source_as_of'])>timestamp(o['as_of']):raise AutomationError('LLM cache is future relative to input.')
            elif not self.llm_requests_enabled:
                signal=dict(status='fallback',reason='read_only_LLM_request_disabled')
            elif (timestamp(o['decision_cutoff_utc_exclusive'])-dt.datetime.now(UTC)).total_seconds()>90:
                ledger_path=self.shared_llm_ledger or self.folder.parent/'llm_daily_calls.json'
                ledger=json.loads(ledger_path.read_text()) if ledger_path.exists() else {'days':{},'maximum_daily_calls':15}
                day=o['session_date']
                if not '2026-10-12'<=day<='2026-10-30':raise AutomationError('LLM session is outside the approved Official period.')
                if day in ledger['days'] or len(ledger['days'])>=15:
                    signal=dict(status='fallback',reason='daily_LLM_call_already_reserved')
                else:
                    if self.config['LLM_BASE_URL']!='https://api.camel-hub.com/v1' or self.config['LLM_MODEL']!='gemini-2.5-flash':raise AutomationError('LLM provider/model differs from the approved scope.')
                    # Reserve before the external request; uncertain replies never retry.
                    ledger['days'][day]={'reserved_at_utc':dt.datetime.now(UTC).isoformat()};write_private_json(ledger_path,ledger)
                    signal=classify(o,self.config['OPENAI_API_KEY'],timeout=30,base_url=self.config['LLM_BASE_URL'],model=self.config['LLM_MODEL'])
                signal['source_as_of']=o['as_of'];signal['session_date']=o['session_date'];write_private_json(path,signal)
            else:signal=dict(status='fallback',reason='deadline_guard')
            o['llm_signal']=signal
        return self.agent.decide(o)
def lead_seconds(row):return 1800 if int(row['number'])==1 else 900
def current_row(schedule,now):return next((r for r in schedule['rounds'] if r['phase']=='official' and r['status']!='CANCELLED' and timestamp(r['opens_at'])<=now<timestamp(r['deadline'])),None)
def final_close_confirmed(ledger,end):
    return ledger.get('phase')=='official' and any(p.get('kind')=='CLOSE' and timestamp(p['as_of'])==end for p in ledger.get('nav_history',[]))
def probe_folder(private,mode,probe_id):
    base=Path(private)/'official'/mode
    if probe_id is None:return base
    if mode!='dry_run' or not re.fullmatch(r'[A-Za-z0-9_-]{1,64}',probe_id):raise AutomationError('Probe ID is a safe local name for dry-run only.')
    return base/'probes'/probe_id
def main():
    p=argparse.ArgumentParser();p.add_argument('--upload',action='store_true');p.add_argument('--check-only',action='store_true');p.add_argument('--once',action='store_true');p.add_argument('--prepare-now',action='store_true');p.add_argument('--status',action='store_true');p.add_argument('--no-llm-request',action='store_true');p.add_argument('--remaining-credits',type=int,default=600);p.add_argument('--candidate',default='runtime_partial_add50_conviction_reserve2');p.add_argument('--probe-id');args=p.parse_args()
    promotion_gate(args.candidate,args.upload)
    if args.no_llm_request and args.upload:raise AutomationError('Explicit LLM-free probe is dry-run only.')
    if args.prepare_now and args.upload:raise AutomationError('Early preparation is dry-run only.')
    mode='production' if args.upload else 'dry_run';folder=probe_folder(PRIVATE,mode,args.probe_id);folder.mkdir(parents=True,exist_ok=True);folder.chmod(0o700)
    statusfile=folder/'status.json'
    if args.status:
        print(statusfile.read_text() if statusfile.exists() else dumps_json(dict(status='NOT_STARTED',phase='official',mode=mode)));return
    cfg=json.loads((ROOT.parents[1]/'DeepAries_본대회준비_20261010/private/runtime_secrets.json').read_text());secrets=[cfg[k] for k in ['CODABENCH_TOKEN','TWELVEDATA_API_KEY','OPENAI_API_KEY'] if cfg.get(k)]
    last=None
    def emit(v):
        nonlocal last
        safe=session_redact(v,secrets);value=dict(checked_at_utc=dt.datetime.now(UTC).isoformat(),mode=mode,phase='official',**safe);write_private_json(statusfile,value);line=dumps_json(safe)
        if line!=last:print(line,flush=True);last=line
    lock=(PRIVATE/'official/runner.lock').open('a')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except OSError:raise AutomationError('Another Official dry-run/production runner is active.') from None
    # Every preserved runtime on this team shares one lock and approved quota.
    shared=ROOT.parents[1]/'DeepAries_추가개선_20261010/runtime/private/official';shared.mkdir(parents=True,exist_ok=True)
    previous_lock=(shared/'runner.lock').open('a')
    try:fcntl.flock(previous_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except OSError:raise AutomationError('The preserved Official runtime is active; stop it before switching versions.') from None
    context=folder/'context'
    if not context.exists():shutil.copytree(ROOT/'agent/context',context)
    agent=LiveAgent(args.candidate);identity=agent.policy.artifact_identity();live_module.RUNTIME_IDENTITY_PROVIDER=agent.policy.artifact_identity;sp=folder/'agent_state.json'
    state=json.loads(sp.read_text()) if sp.exists() else dict(policy='deeparies_hybrid',model_identity=identity,phase='official',run_mode=mode,rounds={},peak=1e6,first=True,selected_candidate=args.candidate)
    if state.get('selected_candidate')!=args.candidate or state.get('model_identity')!=identity or state.get('phase')!='official' or state.get('run_mode')!=mode:raise AutomationError('Immutable model/phase/mode mismatch; preserve state and choose a new run directory.')
    if state.get('policy_checkpoint'):agent.restore_state(state['policy_checkpoint'])
    elif state.get('rounds'):raise AutomationError('Missing complete candidate checkpoint; do not invent state')
    runtime=RuntimeAgent(agent,cfg,folder,llm_requests_enabled=not args.no_llm_request,shared_llm_ledger=shared/'llm_daily_calls.json');budget=Budget(shared/'source_budget.json',args.remaining_credits);feed=RuntimeFeed(cfg['TWELVEDATA_API_KEY'],budget,emit,context)
    options=dict(profile=load_profile(ROOT/'agent/profile99-production.json'),token=cfg['CODABENCH_TOKEN'],credentials=CREDENTIALS,checkpoint=folder/'client_checkpoint.json',timeout=15,result_timeout=30,uploads_enabled=args.upload and not args.check_only)
    tracked=set();completed=set();last_check=0.;preflight=False
    while True:
        try:
            with OfficialSession(**options) as s:
                if not preflight:
                    s._preflight();secrets.extend([s._team()['team_id'],s._team()['team_token']]);a=s.portfolio('official');_,ac=decode(a,SYMBOLS,np.ones(30));emit(dict(status='OFFICIAL_PREFLIGHT_OK',cash=ac['cash'],reported_nav=ac['reported_nav'],nonzero_holdings=sum(q>0 for q in ac['shares']),uploads_enabled=s.uploads_enabled,check_only=args.check_only));preflight=True
                    if args.check_only:return
                # Pending uploads always recover their original bytes; no replacement.
                if args.upload:
                    for k,op in list(s.state['operations'].items()):
                        if k.startswith('decision:official:'):
                            rid=k.split(':',2)[2]
                            if rid not in completed:tracked.add(rid)
                            if op['state']!='finished':s._submit(k,base64.b64decode(op['raw_b64']),'decision.json','official')
                schedule=s.schedule();now=s._now(schedule);rows=[r for r in schedule['rounds'] if r['phase']=='official']
                if len(rows)!=105:raise AutomationError('Official schedule differs from verified 105-round contract.')
                if time.monotonic()-last_check>=60:
                    for rid in list(tracked):
                        d=s.round(rid);status=d['round']['status'];execution=[v.get('execution_status') for v in d.get('decisions',[])];write_private_json(folder/'execution'/f'{rid}.json',d);emit(dict(status='OFFICIAL_EXECUTION_CHECK',round_id=rid,round_status=status,execution_statuses=execution))
                        if status in ('COMPLETED','CANCELLED') or any(x in ['EXECUTED','HELD','EXECUTION_FAILED'] for x in execution):
                            agent.observe_execution(d);state['policy_checkpoint']=agent.export_state();write_private_json(sp,state);tracked.discard(rid);completed.add(rid)
                    if tracked or state['rounds']:write_private_json(folder/'current_account.json',s.portfolio('official'))
                    last_check=time.monotonic()
                end=max(timestamp(r['close_time']) for r in rows)
                if now>=end:
                    if tracked:
                        emit(dict(status='WAITING_FOR_FINAL_EXECUTIONS',outstanding_rounds=sorted(tracked)));time.sleep(20);continue
                    ledger=s.ledger('official')
                    if not final_close_confirmed(ledger,end):
                        emit(dict(status='WAITING_FOR_OFFICIAL_FINAL_CLOSE_VALUATION'));time.sleep(20);continue
                    write_private_json(folder/'final_ledger.json',ledger);write_private_json(folder/'final_account.json',s.portfolio('official'));emit(dict(status='OFFICIAL_FINISHED_EXECUTIONS_AND_CLOSE_CONFIRMED',outstanding_rounds=[],requires_execution_followup=False));return
                row=current_row(schedule,now)
                if row is None:emit(dict(status='WAITING_FOR_OFFICIAL_WINDOW',next_round=next((r['id'] for r in rows if timestamp(r['deadline'])>now and r['status']!='CANCELLED'),None)))
                elif any(timestamp(next(r for r in rows if r['id']==rid)['execution_time'])<timestamp(row['execution_time']) for rid in tracked):emit(dict(status='WAITING_FOR_PREVIOUS_EXECUTION_RECEIPT',round_id=row['id']))
                elif row['id'] in state['rounds'] and state['rounds'][row['id']]['action']=='HOLD':emit(dict(status='HOLD_NO_UPLOAD',round_id=row['id'],reused=True))
                elif not args.prepare_now and now<timestamp(row['deadline'])-dt.timedelta(seconds=lead_seconds(row)):
                    emit(dict(status='WAITING_FOR_INPUT_COLLECTION_TIME',round_id=row['id'],collect_at_kst=(timestamp(row['deadline'])-dt.timedelta(seconds=lead_seconds(row))).astimezone(ZoneInfo('Asia/Seoul')).isoformat()))
                else:
                    day=timestamp(row['execution_time']).astimezone(ZoneInfo('America/New_York')).date().isoformat();required_seconds=840 if not daily_ready(context,day) else 420
                    if (timestamp(row['deadline'])-now).total_seconds()<required_seconds and row['id'] not in state['rounds']:emit(dict(status='INSUFFICIENT_COLLECTION_TIME_NO_UPLOAD',round_id=row['id']))
                    else:
                        s.expected_round=feed.expected_round=row['id']
                        if not daily_ready(context,day):refresh_daily(feed,day,emit,timestamp(row['deadline']))
                        lead=(timestamp(row['deadline'])-now).total_seconds()+1 if args.prepare_now else lead_seconds(row)
                        result=run_once(s,runtime,feed,state,folder,args.upload,collection_lead_seconds=lead)
                        emit(dict(result,local_reserved_today=budget.used,real_uploads=0 if not args.upload else None))
                        if args.upload and result.get('status') in ['NATIVE_CLIENT_RESULT','ALREADY_FINISHED','RECOVERED_ORIGINAL_OPERATION','SLOT_CONSUMED']:tracked.add(row['id'])
                if args.once:return
        except AmbiguousSubmission:
            emit(dict(status='STOPPED_AMBIGUOUS_UPLOAD',original_checkpoint_retained=True));raise
        except AutomationError as e:
            emit(dict(status='OFFICIAL_RETRY_OR_SKIP',error=str(e)))
            if args.once or args.check_only:raise
        time.sleep(20)
if __name__=='__main__':
    try:main()
    except KeyboardInterrupt:print(dumps_json(dict(status='STOPPED_BY_USER',original_state_preserved=True)))
    except AutomationError as e:print(dumps_json(dict(status='STOPPED',error=str(e))));sys.exit(2)
    except Exception as e:print(dumps_json(dict(status='STOPPED_LOCAL_ERROR',error_type=type(e).__name__)));sys.exit(2)
