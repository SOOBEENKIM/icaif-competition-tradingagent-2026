"""CUDA 작업의 전체 시간 상한을 강제한다. 계정 외 프로세스는 종료하지 않는다."""
import argparse,os,signal,subprocess,time
from pathlib import Path
from runtime_config import Settings,RUNTIME,ENGINE_SHA256,atomic_json,identifier,now,sha256

def main():
    p=argparse.ArgumentParser();p.add_argument('--run-id',required=True);p.add_argument('--job-id',required=True)
    p.add_argument('--seed',type=int,required=True);p.add_argument('--penalty',type=float,choices=[0.,.001],required=True)
    p.add_argument('--gpu',type=int,choices=range(4),required=True);p.add_argument('--mode',choices=['fit','smoke'],default='fit')
    p.add_argument('--max-epochs',type=int,default=40);p.add_argument('--max-seconds',type=int,default=600)
    p.add_argument('--code-dir',type=Path)
    a=p.parse_args();identifier(a.run_id);identifier(a.job_id)
    if not 1<=a.max_epochs<=40 or not 1<=a.max_seconds<=600:raise ValueError('40epoch·600초 상한을 지켜야 합니다.')
    c=Settings();c.job(a.run_id,a.job_id);worker_dir=RUNTIME
    if a.code_dir:
        worker_dir=a.code_dir.resolve();base=c.lab/'service/iterations'
        try:parts=worker_dir.relative_to(base.resolve()).parts
        except ValueError:raise ValueError('코드 복사본은 이 프로젝트의 반복 폴더 안에 있어야 합니다.')
        if len(parts)!=2 or parts[1]!='code':raise ValueError('반복 ID/code 경로만 허용합니다.')
        identifier(parts[0])
        for source in worker_dir.rglob('*'):
            if source.is_symlink() or not source.resolve().is_relative_to(worker_dir):raise ValueError('코드 복사본의 symlink 또는 외부 파일 참조는 허용하지 않습니다.')
        for name in ('train.py','model_core.py','runtime_config.py','common_daily_replay.py','origin-snapshot.json','audit.py'):
            if not (worker_dir/name).is_file():raise ValueError('코드 복사본 필수 파일 누락: '+name)
        for name in ('runtime_config.py','common_daily_replay.py','origin-snapshot.json','audit.py'):
            if sha256(worker_dir/name)!=sha256(RUNTIME/name):raise ValueError('고정 경로·회계·보존·감사 파일 변경 불가: '+name)
        if sha256(worker_dir/'common_daily_replay.py')!=ENGINE_SHA256:raise ValueError('고정 계좌 엔진 불일치')
    journal=(c.runs/a.run_id/'launches'/a.job_id).resolve()
    if not journal.is_relative_to(c.runs.resolve()):raise ValueError('작업 기록이 runs 밖으로 나갑니다.')
    journal.mkdir(parents=True,exist_ok=False)
    env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=str(a.gpu);env['PYTHONDONTWRITEBYTECODE']='1'
    for key in list(env):
        if any(x in key.upper() for x in ('API_KEY','ACCESS_TOKEN','REFRESH_TOKEN','GEMINI_KEY')):env.pop(key,None)
    cmd=[str(c.project/'.venv/bin/python'),str(worker_dir/'train.py'),'--run-id',a.run_id,'--job-id',a.job_id,'--seed',str(a.seed),'--penalty',str(a.penalty),'--evaluation-split','validation','--device','cuda:0','--mode',a.mode,'--max-epochs',str(a.max_epochs),'--max-seconds',str(a.max_seconds)]
    child=None;start=time.monotonic();timed=False
    def stop(*_):
        if child and child.poll() is None:
            os.killpg(child.pid,signal.SIGTERM)
            try:child.wait(timeout=5)
            except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
    def terminate(*_):stop();raise SystemExit(143)
    signal.signal(signal.SIGTERM,terminate);signal.signal(signal.SIGINT,terminate)
    try:
        with (journal/'stdout.log').open('w') as log,(journal/'stderr.log').open('w') as err:
            child=subprocess.Popen(cmd,stdout=log,stderr=err,env=env,start_new_session=True)
            atomic_json(journal/'state.json',{'status':'RUNNING','updated_at':now(),'launcher_pid':os.getpid(),'worker_pid':child.pid,'physical_gpu':a.gpu,'max_seconds':a.max_seconds,'code_dir':str(worker_dir),'paid_api_krw':0})
            try:child.wait(timeout=max(1,a.max_seconds-(time.monotonic()-start)))
            except subprocess.TimeoutExpired:timed=True;stop()
    finally:
        stop();atomic_json(journal/'state.json',{'status':'TIMEOUT' if timed else 'COMPLETED' if child and child.returncode==0 else 'FAILED','updated_at':now(),'launcher_pid':os.getpid(),'worker_pid':child.pid if child else None,'physical_gpu':a.gpu,'elapsed_seconds':time.monotonic()-start,'exit_code':child.returncode if child else None,'paid_api_krw':0})
    raise SystemExit(124 if timed else child.returncode)

if __name__=='__main__':main()
