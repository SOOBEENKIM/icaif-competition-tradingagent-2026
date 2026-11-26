"""원격 운영 코드의 경계·감독 단위 검사. 실제 Codex/CUDA/학습을 실행하지 않는다."""
from pathlib import Path
import sys, tempfile, json, hashlib, types, subprocess, signal, io, fcntl
from unittest.mock import patch

ROOT=Path('/Users/soobeenkim/Documents/Codex/2026-10-11/clau')
RUNTIME=ROOT/'outputs/trading-lab/remote-runtime';SERVICE=ROOT/'outputs/trading-lab/remote-service'
sys.path[:0]=[str(SERVICE),str(RUNTIME)]
import service,launch_job,runtime_config
CHECKS=[]
def write(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,ensure_ascii=False))
def fixture(root,enabled=True,oldpid=None):
    lab=root/'lab/trading-lab';control=lab/'service/control.json'
    write(control,{'enabled':enabled,'cycle_interval_seconds':60,'max_cycle_seconds':60,'max_job_seconds':600,'max_concurrent_gpu_jobs':4,'paid_api_krw':0,'auto_promote':False})
    (lab/'remote-setup').mkdir(parents=True);(lab/'remote-setup/AUTO_REPEAT_PROMPT_KO.txt').write_text('단위 검사에서는 실제 실행하지 않는다.')
    protected=root/'source/raw.txt';protected.parent.mkdir();protected.write_text('읽기 전용 모의 자료')
    write(root/'migration/verification.json',{'status':'PASS'})
    write(root/'migration/preservation-guard.json',{'entries':{'source/raw.txt':hashlib.sha256(protected.read_bytes()).hexdigest()}})
    if oldpid is not None:write(lab/'service/state.json',{'active_codex_pid':oldpid,'cycle':9})
    return lab
def service_call(root,options,**patches):
    with patch.object(sys,'argv',['service.py','--root',str(root)]+options),patch.object(service.signal,'signal',lambda *a:None),patch.object(service.subprocess,'Popen',side_effect=RuntimeError('실제 자식 실행 금지')):
        return service.main()
def record(name,detail):CHECKS.append({'name':name,'status':'PASS','detail':detail})
class Child:
    def __init__(self,timeout=False):self.pid=424242;self.returncode=None;self.stdin=io.StringIO();self.first=True;self.timeout=timeout
    def poll(self):return self.returncode
    def wait(self,timeout=None):
        if self.timeout and self.first:self.first=False;raise subprocess.TimeoutExpired(['모의 자식'],timeout)
        self.returncode=-15;return self.returncode

def main():
    with tempfile.TemporaryDirectory(prefix='remote-service-independent-',dir='/private/tmp') as d:
        base=Path(d)
        root=base/'positive';lab=fixture(root);service_call(root,['--dry-run'])
        assert json.loads((lab/'service/state.json').read_text())['status'].startswith('설정 검증 완료')
        record('서비스 dry-run 정상 계약','실제 Codex/CUDA 자식 없이 guard·설정 검증만 통과')
        root=base/'negative';lab=fixture(root);(root/'source/raw.txt').write_text('변경된 원본')
        try:service_call(root,['--dry-run']);raise AssertionError('보존 불일치 허용')
        except RuntimeError as e:assert '보존 자료 해시 불일치' in str(e)
        record('보존 SHA 불일치 차단','실행·상태 성공 표시 이전에 예외 발생')
        root=base/'duplicate';lab=fixture(root)
        with (lab/'service/supervisor.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            try:service_call(root,['--dry-run']);raise AssertionError('감독기 중복 허용')
            except BlockingIOError:pass
        record('중복 supervisor OS flock','이미 잡힌 잠금에서 두 번째 서비스 거부')
        root=base/'leftover';lab=fixture(root,oldpid=424243)
        with patch.object(service,'gpu_children',return_value=[424244]):
            try:service_call(root,['--once']);raise AssertionError('잔여 자식 허용')
            except RuntimeError as e:assert '남아' in str(e)
        assert json.loads((lab/'service/state.json').read_text())['active_codex_pid']==424243
        record('잔여 GPU 차단시 이전 Codex PID 보존','GPU/프로세스 조회는 모의, 실제 자식은 생성하지 않음')
        for mode in ('--once','--dry-run'):
            root=base/('stopped-'+mode.strip('-'));lab=fixture(root,enabled=False,oldpid=424245)
            service_call(root,[mode]);assert json.loads((lab/'service/state.json').read_text())['active_codex_pid']==424245
        record('중지 설정·dry-run 이전 PID 보존','종료 확인 없는 고아 추적값 삭제를 금지')
        # poll에서 control 오류가 나도 finally가 자신의 모의 자식을 종료한다.
        root=base/'cleanup';lab=fixture(root);child=Child();signals=[]
        def spawn(*a,**k):
            bad=json.loads((lab/'service/control.json').read_text());bad['paid_api_krw']=1;write(lab/'service/control.json',bad);return child
        with patch.object(sys,'argv',['service.py','--root',str(root),'--once']),patch.object(service.signal,'signal',lambda *a:None),patch.object(service,'gpu_children',return_value=[]),patch.object(service.subprocess,'Popen',side_effect=spawn),patch.object(service.time,'sleep',lambda *a:None),patch.object(service.os,'killpg',side_effect=lambda pid,sig:signals.append((pid,sig))):
            try:service.main();raise AssertionError('오류가 묵살됨')
            except RuntimeError as e:assert '0원 API' in str(e)
        assert signals==[(child.pid,signal.SIGTERM)] and child.returncode==-15
        record('poll 설정 오류시 process-group cleanup','모의 process에 SIGTERM·wait 확인, 실제 종료 호출 없음')
        # wrapper 예산 소진시 자신의 worker process-group을 정리한다.
        root=base/'job-timeout';child=Child(timeout=True);signals=[]
        args=['launch_job.py','--run-id','review','--job-id','job','--seed','20261010','--penalty','.001','--gpu','0','--max-seconds','1']
        with patch.dict(__import__('os').environ,{'TRADING_PROJECT_ROOT':str(root)},clear=False),patch.object(sys,'argv',args),patch.object(launch_job.signal,'signal',lambda *a:None),patch.object(launch_job.subprocess,'Popen',return_value=child),patch.object(launch_job.os,'killpg',side_effect=lambda pid,sig:signals.append((pid,sig))):
            try:launch_job.main();raise AssertionError('wrapper가 timeout을 종료하지 않음')
            except SystemExit as e:assert e.code==124
        state=json.loads((root/'runs/remote/review/launches/job/state.json').read_text());assert state['status']=='TIMEOUT' and child.returncode==-15 and signals==[(child.pid,signal.SIGTERM)]
        record('GPU wrapper 전체 job timeout·정리','subprocess wait timeout을 모의하여 exit124·TIMEOUT원장·SIGTERM/wait 확인')
    report={'status':'PASS','classification':'stdlib_synthetic_control_checks_not_gpu_training','checked_at':runtime_config.now(),'checks':CHECKS,'source_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for folder in (RUNTIME,SERVICE) for p in folder.glob('*.py')},'limitations':['실제 CUDA 학습·Codex 위임·원격 서비스 운영은 root가 별도로 확인한다.','모의 자식 PID·GPU 상태는 실제 실행 증거로 사용하지 않는다.']}
    (ROOT/'work/migration/remote-service-independent-review.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print(json.dumps({'status':'PASS','checks':len(CHECKS)},ensure_ascii=False))
if __name__=='__main__':main()
