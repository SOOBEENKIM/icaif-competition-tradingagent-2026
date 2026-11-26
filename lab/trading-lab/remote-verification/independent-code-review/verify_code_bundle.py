"""실험 bundle 실행 선택·고정 파일·경로 경계를 무학습 mock으로 독립 확인한다."""
from pathlib import Path
import tempfile,sys,os,json,hashlib,shutil,types
from unittest.mock import patch
ROOT=Path('/Users/soobeenkim/Documents/Codex/2026-10-11/clau')
RUNTIME=ROOT/'outputs/trading-lab/remote-runtime'
sys.path.insert(0,str(RUNTIME));import launch_job
FIXED=('runtime_config.py','common_daily_replay.py','origin-snapshot.json','audit.py')
def main():
    checks=[];issues=[];calls=[]
    class Child:
        pid=424242;returncode=0
        def poll(self):return self.returncode
        def wait(self,timeout=None):return self.returncode
    def spawn(argv,**kw):calls.append(argv);return Child()
    with tempfile.TemporaryDirectory(prefix='bundle-independent-',dir='/private/tmp') as d:
        project=Path(d);lab=project/'lab/trading-lab';code=lab/'service/iterations/review/code';code.mkdir(parents=True)
        for name in FIXED+('train.py','model_core.py'):shutil.copy2(RUNTIME/name,code/name)
        (code/'model_core.py').write_text((code/'model_core.py').read_text()+'\n# 독립 mock 검사에서만 사용하는 미실행 가설 표시\n')
        def invoke(job,directory=None):
            argv=['launch_job.py','--run-id','review','--job-id',job,'--seed','20261010','--penalty','.001','--gpu','0','--max-seconds','1']
            if directory is not None:argv+=['--code-dir',str(directory)]
            with patch.dict(os.environ,{'TRADING_PROJECT_ROOT':str(project)},clear=False),patch.object(sys,'argv',argv),patch.object(launch_job.signal,'signal',lambda *a:None),patch.object(launch_job.subprocess,'Popen',side_effect=spawn):
                try:launch_job.main()
                except SystemExit as e:
                    if e.code!=0:raise
        invoke('default');assert calls[-1][1]==str(RUNTIME/'train.py');checks.append({'name':'기본 worker argv 선택','status':'PASS'})
        invoke('iteration',code);assert calls[-1][1]==str(code/'train.py');assert calls[-1][calls[-1].index('--evaluation-split')+1]=='validation';checks.append({'name':'가설 복사본 worker argv 선택·validation 고정','status':'PASS'})
        for i,name in enumerate(FIXED):
            p=code/name;original=p.read_bytes();p.write_bytes(original+b'\n ');n=len(calls)
            try:invoke('fixed_'+str(i),code);raise AssertionError('고정 파일 변경 허용: '+name)
            except ValueError as e:assert name in str(e)
            finally:p.write_bytes(original)
            assert len(calls)==n;checks.append({'name':'고정 파일 변경 GPU실행 전 차단: '+name,'status':'PASS'})
        for label,bad in [('outside',project/'work/code'),('nested',code/'nested'),('wrong_leaf',code.parent/'other')]:
            n=len(calls)
            try:invoke(label,bad);raise AssertionError('탈출 경로 허용')
            except ValueError:pass
            assert len(calls)==n;checks.append({'name':'bundle 경로 차단: '+label,'status':'PASS'})
        outside=project/'outside';outside.mkdir();realcode=code.parent/'linked';realcode.symlink_to(outside,target_is_directory=True);n=len(calls)
        try:invoke('directory_symlink',realcode);raise AssertionError('directory symlink 허용')
        except ValueError:pass
        assert len(calls)==n;checks.append({'name':'bundle directory symlink 탈출 차단','status':'PASS'})
        # Per-file symlinks can alter import __file__/RUNTIME identity even
        # if bytes of protected modules match. They must be rejected too.
        for name in ('train.py','runtime_config.py'):
            target=outside/name;shutil.copy2(RUNTIME/name,target);p=code/name;p.unlink();p.symlink_to(target);n=len(calls)
            try:
                invoke('file_symlink_'+name.replace('.','_'),code)
                issues.append({'id':'bundle_file_symlink_escape','file':name,'detail':'프로젝트 반복 code 밖의 파일 symlink가 wrapper 검사를 통과했다. 실제 worker는 mock으로 실행하지 않았다.'})
            except ValueError:
                assert len(calls)==n;checks.append({'name':'bundle file symlink 탈출 차단: '+name,'status':'PASS'})
            finally:p.unlink();shutil.copy2(RUNTIME/name,p)
    report={'status':'PASS' if not issues else 'NEEDS_FIX','checked_at':launch_job.now(),'checks':checks,'findings':issues,'actual_gpu_training':False,'actual_child_execution':False,'wrapper_sha256':hashlib.sha256((RUNTIME/'launch_job.py').read_bytes()).hexdigest(),'scope':'subprocess.Popen만 mock, 원본 코드·모델 수정 없음'}
    (ROOT/'work/migration/code-bundle-independent-review.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print(json.dumps(report,ensure_ascii=False))
if __name__=='__main__':main()
