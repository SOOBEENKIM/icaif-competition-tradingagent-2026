"""근거 대기 중 제한된 실제 agent 탐색과 감독기 전용 게시를 수행한다."""
import datetime,hashlib,json,math,os,signal,subprocess,time,uuid
from pathlib import Path
from telemetry import Telemetry
from discovery_contract import validate_discovery

def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(p,default=None):
    try:return json.loads(p.read_text())
    except (OSError,ValueError):return default

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.'+str(os.getpid())+'.tmp')
    with tmp.open('w') as f:json.dump(v,f,ensure_ascii=False,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)

class Discovery:
    def __init__(self,root,clock=time.time):
        self.root=Path(root);self.lab=self.root/'lab/trading-lab';self.service=self.lab/'service';self.clock=clock
        self.path=self.service/'discovery-state.json';self.control_path=self.service/'discovery-control.json'
        self.saved={}
        if self.path.exists():
            try:
                self.saved=json.loads(self.path.read_text())
                if not isinstance(self.saved,dict) or self.saved.get('schema_version')!=1:raise ValueError('schema')
                if not isinstance(self.saved.get('attempt_times'),list) or any(type(v) not in (int,float) or not math.isfinite(v) or v<0 for v in self.saved['attempt_times']):raise ValueError('attempt_times')
                if type(self.saved.get('next_attempt_epoch')) not in (int,float) or not math.isfinite(self.saved['next_attempt_epoch']):raise ValueError('next_attempt_epoch')
                if not isinstance(self.saved.get('semantic_identities',[]),list) or any(not isinstance(v,str) for v in self.saved.get('semantic_identities',[])):raise ValueError('identities')
                if type(self.saved.get('consecutive_no_evidence',0)) is not int or self.saved.get('consecutive_no_evidence',0)<0:raise ValueError('backoff')
            except (OSError,ValueError,TypeError) as e:raise RuntimeError('근거 탐색 상태 파일 손상 · 자동 실행 차단') from e
    def config(self):
        c=read(self.control_path,{})
        if not c or not c.get('enabled',False):return None
        if c.get('paid_api_krw')!=0 or c.get('gpu_training') is not False:raise RuntimeError('탐색 API 0원·GPU 학습 금지 계약 불일치')
        for name,lo,hi in [('max_seconds',60,900),('min_interval_seconds',3600,86400),('max_daily_attempts',1,6),('max_backoff_seconds',3600,21600)]:
            if type(c.get(name)) is not int or not lo<=c[name]<=hi:raise RuntimeError('탐색 예산 범위 오류: '+name)
        return c
    def update(self,**fields):
        self.saved.update(fields,updated_at=now(),schema_version=1);write(self.path,self.saved)
    def due(self):
        c=self.config()
        if not c or self.saved.get('blocked_error'):return False
        t=self.clock();attempts=[v for v in self.saved.get('attempt_times',[]) if t-86400<float(v)<=t+60]
        if len(attempts)>=c['max_daily_attempts']:return False
        return t>=float(self.saved.get('next_attempt_epoch',0))
    def reserve(self,c):
        t=self.clock();cid=datetime.datetime.fromtimestamp(t,datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-d-'+uuid.uuid4().hex[:8]
        attempts=[v for v in self.saved.get('attempt_times',[]) if t-86400<float(v)<=t+60]+[t]
        # 재시작해도 시도 한도와 최소 간격을 다시 소비할 수 없도록 먼저 저장한다.
        self.update(status='새 근거 탐색 준비',discovery_id=cid,last_started_at=now(),attempt_times=attempts,next_attempt_epoch=t+c['min_interval_seconds'],next_attempt_at=datetime.datetime.fromtimestamp(t+c['min_interval_seconds'],datetime.timezone.utc).isoformat(),caps={k:c[k] for k in ('max_seconds','min_interval_seconds','max_daily_attempts')},active_codex_pid=None,agent_capture=None,max_backoff_seconds=c['max_backoff_seconds'])
        folder=self.service/'discovery'/'attempts'/cid;folder.mkdir(parents=True);(folder/'artifacts').mkdir()
        return folder
    def protected_snapshot(self):
        files=[self.service/n for n in ('control.json','evidence-gate.json','results.jsonl','discovery-control.json')]
        for directory in (self.lab/'research-evidence',self.lab/'research-inputs',self.lab/'remote-service',self.lab/'.codex',self.lab/'remote-setup'):
            if directory.exists():files.extend(p for p in directory.rglob('*') if p.is_file() or p.is_symlink())
        return {str(p.relative_to(self.root)):(('symlink:'+os.readlink(p)) if p.is_symlink() else sha(p)) for p in files if p.exists() or p.is_symlink()}
    def known(self):
        known=set(self.saved.get('semantic_identities',[]))
        # 기존 채택 문헌도 새 문헌으로 다시 포장하지 않는다.
        known.update(('doi:10.1287/mnsc.2025.00721','arxiv:2607.00475'))
        return sorted(known)
    def publish(self,folder,audit):
        if audit['status']!='PASS':return None
        from evidence_gate import EvidenceGate
        base=self.lab/'research-evidence'; artifacts=base/'artifacts';requests=base/'requests'
        artifacts.mkdir(parents=True,exist_ok=True);requests.mkdir(parents=True,exist_ok=True)
        proposal=audit['proposal'];refs=[]
        for source in proposal['sources']:
            candidates=[source]+([source['analysis_proof']] if source.get('analysis_proof') else [])
            if source.get('analysis_proof'):
                proof=read(self.root/source['analysis_proof']['path'],{})
                candidates.append(proof['independent_check']['report'])
            for ref in candidates:
                p=(self.root/ref['path']).resolve();p.relative_to((folder/'artifacts').resolve())
                data=p.read_bytes()
                if hashlib.sha256(data).hexdigest()!=ref['sha256'] or len(data)>1024*1024:raise RuntimeError('게시 전 근거 해시 또는 크기 오류')
                target=artifacts/(ref['sha256']+p.suffix)
                if target.exists() and target.read_bytes()!=data:raise RuntimeError('기존 게시 근거 내용 불일치')
                if not target.exists():
                    with target.open('xb') as f:f.write(data);f.flush();os.fsync(f.fileno())
                refs.append({'path':str(target.relative_to(self.root)),'sha256':ref['sha256'],'kind':source['kind']})
        reason=(proposal['reason']+'\n다음 가설: '+proposal['hypothesis'])[:4000]
        request={'schema_version':1,'evidence_id':folder.name,'reason':reason,'scope':'training_only_or_public_research','paid_api_krw':0,'closed_test_periods':['2025'],'artifacts':refs}
        path=requests/(folder.name+'.json');temporary=path.with_suffix('.pending');write(temporary,request)
        try:EvidenceGate(self.root,now).parse_request(temporary)
        except Exception:
            temporary.unlink();raise
        # 게시 직후 장애가 나도 같은 논문/분석을 새 내용으로 재포장하지 못하게 먼저 예약한다.
        self.update(semantic_identities=sorted(set(self.known()+audit.get('semantic_identities',[]))))
        os.replace(temporary,path)
        return str(path.relative_to(self.root))
    def finish(self,folder,audit,published=None,**extra):
        passed=audit['status']=='PASS' and bool(published)
        failures=0 if passed else self.saved.get('consecutive_no_evidence',0)+1;c=self.saved['caps'] | {'max_backoff_seconds':self.saved.get('max_backoff_seconds',21600)}
        cooldown=min(c['max_backoff_seconds'],c['min_interval_seconds']*2**min(max(0,failures-1),4))
        t=self.clock();attempts=self.saved.get('attempt_times',[])
        if len([v for v in attempts if t-86400<float(v)<=t+60])>=c['max_daily_attempts']:
            cooldown=max(cooldown,max(0,min(v for v in attempts if t-86400<float(v)<=t+60)+86400-t))
        result={'timestamp':now(),'status':audit['status'],'reason':(audit.get('proposal') or {}).get('reason','실제 새 근거 검증에 실패했습니다.'),'hypothesis':(audit.get('proposal') or {}).get('hypothesis'),'sources':(audit.get('proposal') or {}).get('sources',[]),'published_request':published,'semantic_identities':audit.get('semantic_identities',[]),'errors':audit.get('errors',[]),'contract_audit':audit,**extra}
        write(folder/'supervisor-result.json',result)
        identities=self.known()+audit.get('semantic_identities',[]) if passed else self.known()
        self.update(status='보호 경계 오류 · 실행 차단' if self.saved.get('blocked_error') else '새 근거 게시 완료 · 실험 재개 대기' if passed else '유효한 새 근거 없음 · 다음 탐색 예약',active_codex_pid=None,last_result=result,semantic_identities=sorted(set(identities)),consecutive_no_evidence=failures,next_attempt_epoch=t+cooldown,next_attempt_at=datetime.datetime.fromtimestamp(t+cooldown,datetime.timezone.utc).isoformat())
        return result
    def run(self,guard,remaining_gpu,state,set_active,cleanup,enabled):
        c=self.config()
        if not c or not self.due():return None
        guard()
        if remaining_gpu():raise RuntimeError('잔여 GPU 작업 때문에 근거 탐색을 차단합니다.')
        old=self.saved.get('active_codex_pid')
        if old:
            proc=Path('/proc')/str(old)
            try:
                if proc.stat().st_uid==os.getuid() and b'codex' in (proc/'cmdline').read_bytes() and (proc/'cwd').resolve()==self.lab:raise RuntimeError('이전 근거 탐색 Codex 프로세스가 남아 있습니다.')
            except FileNotFoundError:pass
        folder=self.reserve(c);cid=folder.name;before=self.protected_snapshot();before_controls={n:read(self.service/n) for n in ('control.json','discovery-control.json')}
        registry=self.lab/'remote-service/discovery-analysis-registry.json'
        launch={'started_at':now(),'cycle_id':cid,'discovery_id':cid,'paid_api_krw':0,'max_seconds':c['max_seconds'],'known_identities':self.known(),'analysis_registry':{'path':str(registry.relative_to(self.root)),'sha256':sha(registry)}}
        write(folder/'launch.json',launch);launch_sha=sha(folder/'launch.json')
        prompt=(self.lab/'remote-setup/DISCOVERY_PROMPT_KO.txt').read_text()+'\n\n프로젝트 root: '+str(self.root)+'\n탐색 ID: '+cid+'\n이번 staging 폴더: '+str(folder)+'\n최대 시간: '+str(c['max_seconds'])+'초\n기존 identity: '+json.dumps(self.known(),ensure_ascii=False)+'\n고정 registry: '+str(registry)+'\n이전 탐색 결과: '+json.dumps(self.saved.get('last_result',{}),ensure_ascii=False)[:12000]
        cmd=['/usr/bin/codex','exec','--json','--skip-git-repo-check','-c','model_provider="openai"','--approve-for-me','--cd',str(self.lab),'-']
        env={k:v for k,v in os.environ.items() if not any(x in k.upper() for x in ('API_KEY','ACCESS_TOKEN','REFRESH_TOKEN','CAMELHUB','GEMINI_KEY'))};env.update(PYTHONDONTWRITEBYTECODE='1',TRADING_PROJECT_ROOT=str(self.root),CUDA_VISIBLE_DEVICES='')
        telemetry=None;capture={};timed_out=False;user_stopped=False
        def collect():
            nonlocal telemetry,capture
            for line in (folder/'codex-events.jsonl').read_text().splitlines():
                try:
                    e=json.loads(line)
                    if e.get('type')=='thread.started' and telemetry is None:telemetry=Telemetry(folder,self.root,e['thread_id'],launch['started_at'])
                except (ValueError,KeyError):pass
            if telemetry:
                capture=telemetry.capture();self.update(agent_capture=capture);state(discovery_id=cid,discovery_agent_capture=capture)
        state(status='근거 부족 대기 · 하위 agent 새 근거 탐색 중',discovery_id=cid,next_cycle_at=None,error=None)
        with (folder/'codex-events.jsonl').open('w') as log,(folder/'stderr.log').open('w') as err:
            p=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=log,stderr=err,cwd=self.lab,env=env,start_new_session=True,text=True);set_active(p)
            self.update(status='최신 문헌·훈련 실패 원인 탐색 중',active_codex_pid=p.pid);state(active_codex_pid=p.pid)
            try:
                p.stdin.write(prompt);p.stdin.close();end=time.monotonic()+c['max_seconds']
                while p.poll() is None and time.monotonic()<end:
                    time.sleep(5);collect()
                    if not enabled() or not self.config():user_stopped=True;break
                timed_out=p.poll() is None and not user_stopped
            finally:cleanup()
        collect();set_active(None);state(active_codex_pid=None)
        preserved=True;error=None
        try:
            guard()
            if remaining_gpu():raise RuntimeError('탐색 중 GPU 학습 작업을 생성했습니다.')
            after=self.protected_snapshot()
            # 제어의 enabled=false만 바뀐 중지 요청은 종료하고 게시하지 않는다.
            if user_stopped:
                for name,original in before_controls.items():
                    current=read(self.service/name)
                    if current=={**original,'enabled':False}:
                        key=str((self.service/name).relative_to(self.root));after[key]=before[key]
            if before!=after or sha(folder/'launch.json')!=launch_sha:raise RuntimeError('탐색 중 게시함·제어·보호된 코드/입력이 변경되었습니다.')
        except Exception as e:preserved=False;error=str(e)
        audit=validate_discovery(folder,self.root,self.known())
        if p.returncode!=0 or timed_out or user_stopped or not preserved:
            audit={**audit,'status':'INVALID','errors':audit.get('errors',[])+[error or '탐색이 정상 완료되지 않았습니다.']}
        published=None
        if audit['status']=='PASS':
            try:published=self.publish(folder,audit)
            except Exception as e:audit={**audit,'status':'INVALID','errors':audit.get('errors',[])+['게시 실패: '+str(e)]}
        if not preserved:self.update(blocked_error=error)
        result=self.finish(folder,audit,published,exit_code=p.returncode,timed_out=timed_out,user_stopped=user_stopped,preservation_passed=preserved,preservation_error=error)
        if not preserved:raise RuntimeError(error)
        return result
