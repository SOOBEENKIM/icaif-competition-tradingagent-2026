"""Single resource lease and explicit director handoff; no autonomous GPU launch."""
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time
from policy import within
from worker import digest

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def activity(project):
    """A stale current_model_jobs=0 is never evidence of an idle device."""
    try:
        p=subprocess.run(['/bin/ps','-axo','pid=,ppid=,comm=,args='],capture_output=True,text=True,timeout=5)
        if p.returncode: return {'known':False,'busy':True,'reason':'process inventory unavailable'}
        own=os.getpid(); matches=[]
        for line in p.stdout.splitlines():
            fields=line.strip().split(None,3)
            if len(fields)<4:continue
            pid,parent=int(fields[0]),int(fields[1]); args=fields[3]
            if pid==own or parent==own:continue
            # Old drivers often use relative paths, so match their experiment prefix too.
            if ('python' in fields[2].lower() and
                (str(Path(project).resolve()) in args or 'experiments/continuous_research_' in args)):
                matches.append({'pid':pid,'command':args[:800]})
        return {'known':True,'busy':bool(matches),'processes':matches}
    except (OSError,ValueError,subprocess.TimeoutExpired):
        return {'known':False,'busy':True,'reason':'process inventory failed'}

@contextmanager
def lease(root):
    path=Path(root)/'locks/compute.lock';path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a+') as stream:
        try:fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('compute lease already held; defer, do not launch')
        try:yield
        finally:fcntl.flock(stream,fcntl.LOCK_UN)

def blocked(reason):
    return {'executor':'registered-driver','driver_launched':False,'portfolio_accounts':'not executed',
        'result':{'status':'blocked','summary':reason,'findings':[],'sources':[],
                  'decision':'not_applicable','reviewed_artifact_digest':''}}

def prepare_request(task,project,root,folder,rows):
    """Fail closed: reviewed bytes, bounded request, new output directory, existing guard."""
    from orchestrator import approval
    request_path=within(Path(project)/task.get('registration_file',''),project)
    if not request_path.is_file():raise ValueError('director registration file is required')
    req=json.loads(request_path.read_text())
    if req.get('director')!='dot' or req.get('compute_handoff')!='exclusive_sidecar_compute':
        raise ValueError('dot must hand off compute at an idle cycle boundary')
    author=req['author_job']; reviewer=req['reviewer_job']
    author_export=Path(folder)/'workers'/author/'export'
    exact=digest(author_export)
    if not approval(exact,rows[reviewer],author):raise ValueError('independent exact-artifact review did not approve')
    reviewed=within(author_export/'proposal'/req['reviewed_request_name'],author_export/'proposal')
    if reviewed.read_bytes()!=request_path.read_bytes():raise ValueError('request changed after review')
    cycle=within(Path(project)/req['cycle_directory'],Path(project)/'experiments/ruflo_candidates')
    if not cycle.is_dir():raise ValueError('new candidate cycle directory must already exist')
    if req.get('existing_budget_guard') is not True:raise ValueError('existing scientific budget guard is required')
    limits=req['limits']
    for key,cap in [('account_attempts',36),('fits',2),('fit_seconds',3600),('elapsed_seconds',10800)]:
        n=limits.get(key)
        if not isinstance(n,int) or not 0<=n<=cap:raise ValueError('registered limit outside authorized cycle bounds')
    if limits['elapsed_seconds']<1:raise ValueError('elapsed budget must be positive')
    prereg=within(Path(project)/req['preregistration_file'],cycle)
    if sha(prereg)!=req['preregistration_sha256']:raise ValueError('scientific preregistration changed')
    p=json.loads(prereg.read_text())
    # The deterministic driver must implement this explicit contract. Legacy drivers
    # with different ledgers remain on their current path until dot makes a bridge.
    if p.get('sidecar_budget_contract')!='existing_guard_v1' or p.get('limits')!=limits:
        raise ValueError('unrecognized scientific budget contract; do not guess legacy ledger semantics')
    driver=within(Path(project)/req['driver_file'],cycle)
    reviewed_driver=within(author_export/'proposal'/req['reviewed_driver_name'],author_export/'proposal')
    if sha(driver)!=req['driver_sha256'] or sha(reviewed_driver)!=req['driver_sha256']:
        raise ValueError('driver differs from independently reviewed source')
    argv=req.get('arguments',[])
    if not isinstance(argv,list) or any(not isinstance(x,str) or len(x)>1000 for x in argv):
        raise ValueError('arguments must be a bounded argv list')
    if len(argv)>30:raise ValueError('too many arguments')
    python=Path(os.path.abspath(Path(project).resolve()/req['python']))
    if not python.is_relative_to(Path(project).resolve()):raise ValueError('Python entry must belong to the project environment')
    if python.name not in ['python','python3'] or '/bin/' not in str(python):
        raise ValueError('use an existing project Python environment')
    if not python.is_file():raise ValueError('project Python does not exist')
    if req.get('resource') not in ['mps','cuda','cpu']:raise ValueError('unknown compute resource')
    if req['resource']=='cuda' and os.uname().sysname=='Darwin':
        raise ValueError('this Mac has no CUDA executor; remote provisioning is outside this adapter')
    if (cycle/'sidecar_launch.json').exists():raise ValueError('driver already reserved; reconcile, never blind replay')
    return req,cycle,python,driver,prereg

def execute_registered(task,project,root,folder,rows):
    before=activity(project)
    if not before['known'] or before['busy']:return blocked('기존 실험이 실행 중이거나 상태 확인이 불가능하여 연산 작업을 보류했습니다.')
    try:
        with lease(root):
            again=activity(project)
            if not again['known'] or again['busy']:return blocked('연산 잠금 후 기존 실험이 감지되어 보류했습니다.')
            req,cycle,python,driver,prereg=prepare_request(task,project,root,folder,rows)
            ledger=within(cycle/'sidecar_scientific_ledger.json',cycle)
            if ledger.exists():raise ValueError('scientific ledger already exists; reconcile before any new invocation')
            # Launch reservation is persisted before spawning and cannot be silently reset.
            reservation=cycle/'sidecar_launch.json'
            with reservation.open('x') as f:json.dump({'status':'RESERVED','request_sha256':sha(Path(project)/task['registration_file']),
                'driver_sha256':sha(driver),'preregistration_sha256':sha(prereg),'reserved_at':time.time()},f)
            start=time.monotonic();env=dict(os.environ);env['PYTHONDONTWRITEBYTECODE']='1'
            for k in list(env):
                if k.endswith(('API_KEY','ACCESS_TOKEN','SECRET_KEY')):env.pop(k,None)
            with (cycle/'sidecar.stdout.log').open('x') as out,(cycle/'sidecar.stderr.log').open('x') as err:
                proc=subprocess.Popen([str(python),str(driver),*req['arguments']],cwd=project,
                    env=env,stdout=out,stderr=err,start_new_session=True)
                try:proc.wait(timeout=min(task.get('timeout_seconds',1800),req['limits']['elapsed_seconds']))
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid,signal.SIGTERM)
                    try:proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
                    raise RuntimeError('registered driver timed out; reserved invocation is not replayed')
            if proc.returncode:raise RuntimeError('registered driver failed; inspect isolated logs; no automatic retry')
            completion=json.loads((cycle/'sidecar_completion.json').read_text())
            if completion.get('status')!='COMPLETED_VALIDATED' or completion.get('limits')!=req['limits']:
                raise ValueError('deterministic driver must export its validated scientific budget evidence')
            for key in ['account_attempts','fits']:
                count=completion.get('actual_'+key)
                if not isinstance(count,int) or not 0<=count<=req['limits'][key]:raise ValueError('actual count exceeded registered limit')
            logged=json.loads(ledger.read_text())
            calls=logged.get('calls')
            if not isinstance(calls,list) or len({c['key'] for c in calls})!=len(calls):
                raise ValueError('scientific reservation ledger is missing or contains duplicate keys')
            for kind,key in [('account','account_attempts'),('fit','fits')]:
                if sum(c.get('kind')==kind for c in calls)!=completion['actual_'+key]:
                    raise ValueError('completion counts disagree with scientific reservation ledger')
            if any(c.get('status') not in ['COMPLETED_VALIDATED','FAILED'] for c in calls):
                raise ValueError('scientific reservations remain unresolved')
            if sha(driver)!=req['driver_sha256'] or sha(prereg)!=req['preregistration_sha256']:
                raise ValueError('immutable experiment sources changed')
            return {'executor':'registered-driver','driver_launched':True,'pid':proc.pid,
                'elapsed_seconds':time.monotonic()-start,'completion':completion,
                'result':{'status':'completed','summary':'사전등록된 드라이버 실행 및 예산 증거 확인을 완료했습니다.',
                    'findings':['성과 해석과 후보 채택은 dot이 담당합니다.'],'sources':[str(cycle)],
                    'decision':'not_applicable','reviewed_artifact_digest':''}}
    except RuntimeError as error:
        if 'lease already held' in str(error):return blocked(str(error))
        raise
