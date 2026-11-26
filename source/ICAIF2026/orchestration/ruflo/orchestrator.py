"""Optional Ruflo sidecar beneath dot. Durable jobs; real Codex; no live cycle edits."""
import argparse
import fcntl
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import time
import traceback
from policy import plan, validate, within
from ruflo_client import Ruflo, RufloUnavailable
from worker import execute, digest

ROOT=Path(__file__).resolve().parent
DEFAULT_PROJECT=Path('/Users/soobeenkim/Projects/ICAIF2026')

def write(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.partial');temp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n');temp.replace(path)

class Store:
    def __init__(self, folder, spec):
        self.folder=Path(folder);self.folder.mkdir(parents=True,exist_ok=True)
        self.path=self.folder/'jobs.sqlite'
        with self.connect() as con:
            con.execute('CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)')
            con.execute('CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, role TEXT NOT NULL, status TEXT NOT NULL, attempts INTEGER NOT NULL DEFAULT 0, result TEXT, error TEXT, started REAL, ended REAL)')
            fp=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()
            old=con.execute("SELECT value FROM meta WHERE key='spec_digest'").fetchone()
            if old and old[0]!=fp:raise ValueError('bundle ID already has a different immutable specification')
            con.execute("INSERT OR IGNORE INTO meta VALUES ('spec_digest',?)",(fp,))
            for task in spec['tasks']:
                con.execute('INSERT OR IGNORE INTO jobs (id,role,status) VALUES (?,?,?)',(task['id'],task['role'],'PENDING'))
    def connect(self):
        con=sqlite3.connect(self.path,timeout=10);con.row_factory=sqlite3.Row;return con
    def rows(self):
        with self.connect() as con:return {r['id']:dict(r) for r in con.execute('SELECT * FROM jobs')}
    def claim(self, identifier, cap=12):
        with self.connect() as con:
            con.execute('BEGIN IMMEDIATE')
            row=con.execute('SELECT * FROM jobs WHERE id=?',(identifier,)).fetchone()
            if row['status']!='PENDING':raise ValueError('task is already claimed or completed; no blind replay')
            count=con.execute('SELECT SUM(attempts) AS n FROM jobs').fetchone()['n'] or 0
            if count>=cap:raise ValueError('bundle agent/executor attempt budget exhausted')
            con.execute('UPDATE jobs SET status=?,attempts=attempts+1,started=? WHERE id=?',('RUNNING',time.time(),identifier))
    def finish(self,identifier,status,result=None,error=None):
        with self.connect() as con:
            con.execute('UPDATE jobs SET status=?,result=?,error=?,ended=? WHERE id=?',(status,json.dumps(result) if result else None,error,time.time(),identifier))

def approval(proposal_digest, reviewer_row, author_id):
    if reviewer_row['id']==author_id or reviewer_row['role']!='reviewer' or reviewer_row['status']!='COMPLETED':
        return False
    evidence=json.loads(reviewer_row['result'])
    # This binding is written by the host, separate from model-supplied text.
    return (evidence.get('review_target_digest')==proposal_digest and
            evidence['result'].get('decision')=='approve' and evidence['result'].get('status')=='completed' and
            evidence['result'].get('reviewed_artifact_digest')==evidence.get('input_digest'))

def _run(spec, project=DEFAULT_PROJECT, root=ROOT, memory_gib=None, legacy_busy=False,
        worker=execute, force_fallback=False):
    validate(spec);root=Path(root).resolve();project=Path(project).resolve()
    folder=root/'runs'/spec['id'];store=Store(folder,spec)
    terminal=store.rows()
    if all(r['status']!='PENDING' and r['status']!='RUNNING' for r in terminal.values()):
        if (folder/'handoff.json').exists():
            cached=json.loads((folder/'handoff.json').read_text());cached['cached_no_replay']=True
            return cached
    # A interrupted RUNNING job may have spent quota or still have a child process.
    # Do not rerun it automatically. Export the situation to the director.
    if any(r['status']=='RUNNING' for r in store.rows().values()):
        write(folder/'handoff.json',{'status':'RECONCILIATION_REQUIRED','reason':'Interrupted job must be reconciled; not replayed','jobs':store.rows()})
        return json.loads((folder/'handoff.json').read_text())
    strategy=plan(spec,memory_gib,legacy_busy)
    write(folder/'spec.json',spec);write(folder/'plan.json',strategy)
    backend=None;mapping={};backend_failures=[]
    if strategy['use_ruflo'] and not force_fallback:
        try:
            backend=Ruflo(root,folder/'coordination')
            swarm=backend.call('swarm_init',{'topology':'hierarchical','maxAgents':strategy['max_workers'],
                'strategy':'specialized','config':{'autoScaling':False,'scientificDirector':'dot'}})
            for task in spec['tasks']:
                if store.rows()[task['id']]['status']!='PENDING':continue
                a=backend.call('agent_spawn',{'agentType':task['role'],'agentId':spec['id']+'_'+task['id'],
                    'swarmId':swarm['swarmId'],'model':'inherit','config':{'executor':'codex-cli' if task['role']!='experiment' else 'registered-driver','role':task['role']}})
                t=backend.call('task_create',{'type':'research','description':task['description'][:2000],
                                            'assignTo':[a['agentId']],'tags':['icaif',spec['id'],task['role']]})
                mapping[task['id']]=t['taskId']
        except (RufloUnavailable,OSError,ValueError) as error:
            backend_failures.append(str(error));strategy['max_workers']=1
            if backend:backend.close()
            backend=None
    elif force_fallback:
        strategy['max_workers']=1;backend_failures.append('injected Ruflo outage: serial executor fallback')
    write(folder/'plan.json',{**strategy,'ruflo_connected':backend is not None,'backend_failures':backend_failures})
    tasks={t['id']:t for t in spec['tasks']};started=time.monotonic();futures={};worker_slots=strategy['max_workers']

    def degrade(error):
        nonlocal backend,worker_slots
        backend_failures.append(str(error));worker_slots=1
        if backend:backend.close()
        backend=None

    def dispatch(task):
        rows=store.rows();deps={}
        for identifier in task.get('depends_on',[]):
            exported=folder/'workers'/identifier/'export'
            if exported.exists():deps[identifier]=exported
        dependency_digests={identifier:digest(path) for identifier,path in deps.items()}
        if task['role']=='experiment':
            from experiment_executor import execute_registered
            evidence=execute_registered(task,project,root,folder,rows)
        else:
            evidence=worker(task,project,folder/'workers'/task['id'],deps)
        if task['role']=='reviewer' and len(task.get('depends_on',[]))==1:
            dependency=task['depends_on'][0]
            if digest(deps[dependency])!=dependency_digests[dependency]:
                raise ValueError('review target changed while review was executing')
            evidence['review_target_digest']=dependency_digests[dependency]
        exported=folder/'workers'/task['id']/'export';exported.mkdir(parents=True,exist_ok=True)
        prop=folder/'workers'/task['id']/'proposal'
        if prop.exists():shutil.copytree(prop,exported/'proposal',dirs_exist_ok=True)
        write(exported/'execution.json',evidence)
        return evidence

    try:
        with ThreadPoolExecutor(max_workers=worker_slots) as pool:
            while True:
                rows=store.rows()
                if time.monotonic()-started>min(spec.get('max_elapsed_seconds',10800),10800):
                    for identifier,row in rows.items():
                        if row['status']=='PENDING':store.finish(identifier,'BLOCKED',error='bundle elapsed budget exhausted')
                running={ident for ident in futures.values()}
                for identifier,task in tasks.items():
                    row=store.rows()[identifier]
                    if row['status']!='PENDING' or identifier in running:continue
                    deps=[store.rows()[d] for d in task.get('depends_on',[])]
                    if any(d['status'] in ['FAILED','BLOCKED'] for d in deps):
                        store.finish(identifier,'BLOCKED',error='dependency did not complete');continue
                    if not all(d['status']=='COMPLETED' for d in deps):continue
                    if len(futures)>=worker_slots:break
                    store.claim(identifier)
                    if backend:
                        try:backend.call('task_update',{'taskId':mapping[identifier],'status':'in_progress'})
                        except (RufloUnavailable,OSError) as e:degrade(e)
                    remaining=max(1,int(min(spec.get('max_elapsed_seconds',10800),10800)-(time.monotonic()-started)))
                    bounded={**task,'timeout_seconds':min(task.get('timeout_seconds',600),remaining)}
                    futures[pool.submit(dispatch,bounded)]=identifier
                if not futures:
                    if not any(r['status']=='PENDING' for r in store.rows().values()):break
                    raise RuntimeError('no runnable tasks; dependency/gate issue')
                completed,_=wait(futures,timeout=1,return_when=FIRST_COMPLETED)
                for future in completed:
                    identifier=futures.pop(future)
                    try:
                        evidence=future.result()
                        status='COMPLETED' if evidence['result']['status']=='completed' else 'BLOCKED'
                        store.finish(identifier,status,evidence)
                    except Exception as error:
                        status='FAILED';store.finish(identifier,status,error=str(error))
                        write(folder/'workers'/identifier/'failure.json',{'error':str(error),'traceback':traceback.format_exc(),'no_blind_replay':True})
                    if backend:
                        try:backend.call('task_update',{'taskId':mapping[identifier],'status':'completed' if status=='COMPLETED' else 'failed',
                            'progress':100,'result':{'actual_executor_status':status,'local_evidence':str(folder/'workers'/identifier)}})
                        except (RufloUnavailable,OSError) as e:degrade(e)
        rows=store.rows()
        report={'status':'BUNDLE_COMPLETED' if all(r['status']=='COMPLETED' for r in rows.values()) else 'BUNDLE_NEEDS_DIRECTOR',
            'jobs':rows,'elapsed_seconds':time.monotonic()-started,'actual_executor_attempts':sum(r['attempts'] for r in rows.values()),
            'ruflo_connected':backend is not None,'backend_failures':backend_failures,
            'research_cycle_state_modified':False,'candidate_promoted':False,
            'next_owner':'dot: interpret findings, preserve preregistration, review and choose the next autonomous cycle'}
        write(folder/'handoff.json',report);return report
    finally:
        if backend:backend.close()

def run(spec,project=DEFAULT_PROJECT,root=ROOT,memory_gib=None,legacy_busy=False,
        worker=execute,force_fallback=False,activity_report=None):
    validate(spec);root=Path(root).resolve()
    folder=root/'runs'/spec['id'];folder.mkdir(parents=True,exist_ok=True)
    from experiment_executor import activity
    observed=activity_report if activity_report is not None else activity(project)
    write(folder/'legacy_activity.json',observed)
    with (folder/'director.lock').open('a+') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('bundle already has an active director; no duplicate workers')
        try:return _run(spec,project,root,memory_gib,legacy_busy or not observed['known'] or observed['busy'],worker,force_fallback)
        finally:fcntl.flock(lock,fcntl.LOCK_UN)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action',choices=['plan','run'])
    ap.add_argument('--spec',type=Path,required=True)
    ap.add_argument('--project',type=Path,default=DEFAULT_PROJECT)
    ap.add_argument('--memory-gib',type=float)
    ap.add_argument('--legacy-busy',action='store_true')
    args=ap.parse_args();spec=json.loads(args.spec.read_text())
    if args.action=='plan':print(json.dumps(plan(spec,args.memory_gib,args.legacy_busy),ensure_ascii=False,indent=2))
    else:
        result=run(spec,args.project,memory_gib=args.memory_gib,legacy_busy=args.legacy_busy)
        print(json.dumps({k:v for k,v in result.items() if k!='jobs'},ensure_ascii=False,indent=2))
        if result['status']!='BUNDLE_COMPLETED':raise SystemExit(2)

if __name__=='__main__':main()
