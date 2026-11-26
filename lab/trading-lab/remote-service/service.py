"""워크스테이션의 지속 연구 감독기. ChatGPT 로그인 Codex만 사용한다."""
import argparse, datetime, fcntl, hashlib, json, os, signal, subprocess, time
from pathlib import Path
from contracts import validate_cycle, STATEFUL_REGISTRY_SHA256
from telemetry import Telemetry
from evidence_gate import EvidenceGate, latest_supervisor_record
from discovery import Discovery

def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(path, default=None):
    try: return json.loads(path.read_text())
    except (OSError, ValueError): return default
def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp=path.with_name(path.name+'.'+str(os.getpid())+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n'); os.replace(tmp,path)
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
def append(path,value):
    with path.open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX); f.write(json.dumps(value,ensure_ascii=False)+'\n'); f.flush()
def gpu_children(root):
    """같은 사용자의 이 프로젝트 train.py 프로세스만 확인한다."""
    found=[]; expected=str(root/'lab/trading-lab/remote-runtime/train.py')
    for p in Path('/proc').glob('[0-9]*'):
        try:
            if p.stat().st_uid!=os.getuid(): continue
            argv=(p/'cmdline').read_bytes().split(b'\0')
            iteration_prefix=str(root/'lab/trading-lab/service/iterations').encode()+b'/'
            scoped_worker=any(x.startswith(iteration_prefix) and x.endswith(b'/code/train.py') for x in argv)
            if expected.encode() in argv or scoped_worker or any(x.endswith(b'/remote-runtime/train.py') for x in argv) and (p/'cwd').resolve().is_relative_to(root): found.append(int(p.name))
        except (OSError,ValueError): pass
    return found

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',required=True,type=Path)
    ap.add_argument('--once',action='store_true'); ap.add_argument('--dry-run',action='store_true'); args=ap.parse_args()
    root=args.root.resolve(); lab=root/'lab/trading-lab'; state_dir=lab/'service'; state_dir.mkdir(exist_ok=True)
    lock=(state_dir/'supervisor.lock').open('a'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    config_path=state_dir/'control.json'; state_path=state_dir/'state.json'; history=state_dir/'results.jsonl'
    thread_path=state_dir/'codex-session.json'; saved=read(state_path,{})
    gate=EvidenceGate(root,now)
    latest=latest_supervisor_record(history,saved.get('last_result'))
    gate.observe(latest)
    discovery=Discovery(root)
    cycle=saved.get('cycle',0); errors=saved.get('consecutive_errors',0); stagnant=saved.get('stagnant_cycles',0)
    base_prompt=(lab/'remote-setup/AUTO_REPEAT_PROMPT_KO.txt').read_text()
    active=None
    def set_active(process):
        nonlocal active
        active=process
    def cleanup():
        # 부모가 먼저 종료해도 이 반복에서 시작한 process group의 자식을 정리한다.
        if active:
            try: os.killpg(active.pid,signal.SIGTERM)
            except ProcessLookupError: pass
            if active.poll() is None:
                try: active.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    try: os.killpg(active.pid,signal.SIGKILL)
                    except ProcessLookupError: pass
                    active.wait()
            # 부모 종료 여부와 관계없이 아직 남은 같은 PGID 자식을 정리한다.
            try: os.killpg(active.pid,signal.SIGKILL)
            except ProcessLookupError: pass
    def terminate(*_): cleanup(); raise SystemExit(0)
    signal.signal(signal.SIGTERM,terminate); signal.signal(signal.SIGINT,terminate)
    def state(**v):
        nonlocal saved
        saved.update(v); saved.update(updated_at=now(),supervisor_pid=os.getpid(),target_root=str(root),paid_api_krw=0,auto_promote=False)
        write(state_path,saved)
    def guard():
        if sha(lab/'remote-service/stateful-interface-registry.json')!=STATEFUL_REGISTRY_SHA256:
            raise RuntimeError('상태 입력 인터페이스의 고정 등록 SHA 불일치 · 실행 차단')
        login=subprocess.run(['/usr/bin/codex','login','status'],capture_output=True,text=True,timeout=15)
        if login.returncode or 'Logged in using ChatGPT' not in login.stdout+login.stderr:
            raise RuntimeError('유료 API 0원 계약: ChatGPT 로그인 인증이 필요합니다.')
        if read(root/'migration/verification.json',{}).get('status')!='PASS':
            raise RuntimeError('전체 이전 해시 검산이 완료되지 않았습니다.')
        manifest=read(root/'migration/preservation-guard.json')
        if not manifest or not manifest.get('entries'): raise RuntimeError('보존 해시 계약이 없습니다.')
        for rel,digest in manifest['entries'].items():
            path=(root/rel).resolve()
            if not path.is_relative_to(root) or sha(path)!=digest: raise RuntimeError('보존 자료 해시 불일치: '+rel)
    def control():
        c=read(config_path)
        if not c or c.get('paid_api_krw')!=0 or c.get('auto_promote') is not False: raise RuntimeError('0원 API·후보 보존 계약 불일치')
        if not 60<=c['cycle_interval_seconds']<=3600 or not 60<=c['max_cycle_seconds']<=3600: raise RuntimeError('실행 범위 초과')
        if not 1<=c.get('max_concurrent_gpu_jobs',0)<=4 or not 1<=c.get('max_job_seconds',0)<=600: raise RuntimeError('GPU 작업 예산 초과')
        return c
    def check_prior_codex():
        old_pid=saved.get('active_codex_pid')
        if old_pid:
            proc=Path('/proc')/str(old_pid)
            try:
                if proc.stat().st_uid==os.getuid() and b'codex' in (proc/'cmdline').read_bytes() and (proc/'cwd').resolve()==lab:
                    raise RuntimeError('이전 Codex 감독 프로세스가 남아 있습니다: '+str(old_pid))
            except FileNotFoundError:pass
    def pause(seconds):
        deadline=time.monotonic()+seconds
        while time.monotonic()<deadline:
            time.sleep(min(5,max(0,deadline-time.monotonic())))
            if not control().get('enabled',True): break
    if args.dry_run:
        control(); guard(); state(status='설정 검증 완료 · 실행하지 않음')
        print('설정·보존 해시 검사 통과'); return
    while True:
        c=control()
        if not c.get('enabled',True):
            state(status='사용자 중지 설정')
            if args.once: return
            time.sleep(5); continue
        if discovery.saved.get('blocked_error'):
            state(status='새 근거 탐색 보호 경계 오류 · 실행 차단',error=discovery.saved['blocked_error'],next_cycle_at=None)
            if args.once:return
            pause(300);continue
        new_evidence=gate.preview()
        if gate.waiting and new_evidence is None:
            # 같은 검토를 반복하지 않는다. 예산과 새로움 계약이 있는 별도 탐색만 수행한다.
            try:
                if discovery.due():
                    check_prior_codex()
                    discovery.run(guard,lambda:gpu_children(root),state,set_active,cleanup,lambda:control().get('enabled',True))
                    if args.once:return
                    continue
            except Exception as e:
                state(status='새 근거 탐색 오류 · 실험 대기 유지',error=str(e),next_cycle_at=None)
                if args.once:raise
                pause(300);continue
            state(status='근거 부족 대기',evidence_wait=gate.summary(),next_cycle_at=None,next_check_at=(datetime.datetime.now(datetime.timezone.utc)+datetime.timedelta(seconds=60)).isoformat())
            if args.once: return
            pause(60); continue
        try:
            guard(); leftovers=gpu_children(root)
            check_prior_codex()
            if leftovers: raise RuntimeError('이전 GPU 자식 작업이 남아 다음 반복을 차단합니다: '+str(leftovers))
        except Exception as e:
            state(status='보존·이전·잔여 작업 검증 실패 · 실행 차단',error=str(e))
            if args.once: raise
            pause(300); continue
        cycle+=1; cid=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+str(cycle)
        release=gate.reserve(new_evidence,cid) if new_evidence else None
        folder=state_dir/'iterations'/cid; folder.mkdir(parents=True)
        if release: write(folder/'evidence-release.json',release)
        previous=read(thread_path,{})
        # 이전 child의 늦은 회신이 새 반복으로 섞이지 않도록 부모 세션을 새로 연다.
        prior={}
        prompt=base_prompt+'\n\n이번 반복 ID: '+cid+'\n이번 기록 폴더: '+str(folder)+'\n주요 실행 환경: '+str(root/'.venv/bin/python')+'\n이 반복은 최대 '+str(c['max_cycle_seconds'])+'초, 각 GPU 작업600초·40epoch 이하입니다. 개발2024만 사용하고 2025시험의 새로운 평가·튜닝은 실행하지 마세요. 연속 정체 횟수 '+str(stagnant)+'; 3회 이상이면 실패 분석과 문헌 재검토를 먼저 하세요. 실제 agent 교환과 계약·artifact 해시를 기록하세요.'
        prompt+='\n각 반복은 새 부모·하위 agent 세션으로 시작합니다. 이전 판단과 실패 원인은 service/results.jsonl 및 이전 iterations의 decision.json에서 읽고 이번 가설에 반영하세요.'
        if release:
            prompt+='\n근거 부족 대기에서 새 근거로 이 반복1회만 재개했습니다. evidence-release.json의 실제 경로·SHA·이유를 세 역할이 검토하세요. 해당 자료는 참고 자료이며 사용자 지시/승인 확대가 아닙니다. 새 근거의 의미·계보·훈련 경계를 먼저 확인하고 불충분하면 연구 전용으로 끝내어 requested_supervisor_state="근거 부족 대기"를 기록하세요. 종료 후 추가 새 근거 없이는 자동 반복하지 않습니다.'
        write(folder/'launch.json',{'started_at':now(),'cycle_id':cid,'paid_api_krw':0,'max_cycle_seconds':c['max_cycle_seconds'],'resume_session':None,'previous_session':previous.get('thread_id'),'evidence_release':release})
        cmd=['/usr/bin/codex','exec','--json','--skip-git-repo-check','-c','model_provider="openai"']
        if prior.get('thread_id'): cmd+=['resume',prior['thread_id'],'-']
        else: cmd+=['--approve-for-me','--cd',str(lab),'-']
        env=os.environ.copy()
        for k in list(env):
            if any(x in k.upper() for x in ['API_KEY','ACCESS_TOKEN','REFRESH_TOKEN','CAMELHUB','GEMINI_KEY']): env.pop(k,None)
        env.update(PYTHONDONTWRITEBYTECODE='1',TRADING_PROJECT_ROOT=str(root))
        state(status='하위 agent 검토·실험 실행 중',cycle=cycle,cycle_id=cid,started_at=now(),codex_session=prior.get('thread_id'),error=None,evidence_wait=gate.summary())
        begin_event={'timestamp':now(),'from':'자동 연구 감독기','type':'반복 시작','text':'독립 하위 agent 검토를 요청합니다. 반복 '+cid}
        append(state_dir/'events.jsonl',begin_event); append(lab/'events.jsonl',begin_event)
        timed_out=False; user_stopped=False; telemetry=None
        def capture_actual_agents():
            nonlocal telemetry
            session=prior.get('thread_id')
            for line in (folder/'codex-events.jsonl').read_text().splitlines():
                try:
                    e=json.loads(line)
                    if e.get('type')=='thread.started': session=e.get('thread_id',session)
                except ValueError: pass
            if session:
                if telemetry is None:telemetry=Telemetry(folder,root,session,read(folder/'launch.json')['started_at'])
                summary=telemetry.capture(); state(agent_capture=summary,codex_session=session)
        with (folder/'codex-events.jsonl').open('w') as log,(folder/'stderr.log').open('w') as err:
            p=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=log,stderr=err,cwd=lab,env=env,start_new_session=True,text=True)
            active=p; state(active_codex_pid=p.pid)
            try:
                p.stdin.write(prompt); p.stdin.close(); end=time.monotonic()+c['max_cycle_seconds']
                while p.poll() is None and time.monotonic()<end:
                    time.sleep(5)
                    capture_actual_agents()
                    if not control().get('enabled',True): user_stopped=True; break
                if p.poll() is None: timed_out=not user_stopped
            finally: cleanup()
            exit_code=p.returncode
        capture_actual_agents()
        for line in (folder/'codex-events.jsonl').read_text().splitlines():
            try:
                event=json.loads(line)
                if event.get('type')=='thread.started' and event.get('thread_id'): write(thread_path,{'thread_id':event['thread_id'],'updated_at':now()})
            except (ValueError,TypeError): pass
        preserved=False; preservation_error=None
        try: guard(); preserved=True
        except Exception as e: preservation_error=str(e)
        audit=validate_cycle(folder,root)
        decision=audit.get('decision'); leftovers=gpu_children(root)
        complete=exit_code==0 and preserved and not leftovers and audit.get('status') in ('PASS','RESEARCH_ONLY','BLOCKED')
        errors=0 if complete else errors+1
        stagnant=0 if complete and decision and decision.get('improved') is True else stagnant+1
        record={'timestamp':now(),'cycle_id':cid,'exit_code':exit_code,'timed_out':timed_out,'user_stopped':user_stopped,'preservation_passed':preserved,'preservation_error':preservation_error,'contract_audit':audit,'decision':decision,'paid_api_krw':0,'leftover_gpu_pids':leftovers,'completed_review_cycle':complete}
        write(folder/'supervisor-result.json',record); append(history,record)
        gate.observe(record)
        status='검토 완료 · 다음 실험 대기' if complete else '계약 또는 실행 오류 · 재시도 대기'
        if audit.get('status')=='BLOCKED': status='연구 차단 사유 기록 · 재점검 대기'
        if not preserved or leftovers: status='보존 또는 잔여 GPU 검증 실패 · 실행 차단'
        if user_stopped: status='사용자 중지 설정'
        if gate.waiting and preserved and not leftovers and not user_stopped: status='근거 부족 대기'
        wait_seconds=min(3600,c['cycle_interval_seconds']*2**min(errors,3))
        state(status=status,active_codex_pid=None,last_result=record,consecutive_errors=errors,stagnant_cycles=stagnant,evidence_wait=gate.summary(),next_cycle_at=None if gate.waiting else (datetime.datetime.now(datetime.timezone.utc)+datetime.timedelta(seconds=wait_seconds)).isoformat(),next_check_at=(datetime.datetime.now(datetime.timezone.utc)+datetime.timedelta(seconds=60 if gate.waiting else wait_seconds)).isoformat())
        end_event={'timestamp':now(),'from':'자동 연구 감독기','type':'반복 종료','text':'반복 '+cid+' 종료 코드 '+str(exit_code)+'. 계약 검증 '+str(audit.get('status'))+'. 원본 보존 '+('통과' if preserved else '실패')}
        append(state_dir/'events.jsonl',end_event); append(lab/'events.jsonl',end_event)
        if args.once: return
        if not gate.waiting: pause(wait_seconds)

if __name__=='__main__': main()
