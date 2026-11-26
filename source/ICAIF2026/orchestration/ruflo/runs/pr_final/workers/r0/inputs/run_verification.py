from common import *
import subprocess,signal
name=sys.argv[1];assert name in ['ops_verify','final_risk_fixture','missing_engine_fixture'];b=Budget('final',name+'_compute');folder=HERE/'cycles'/(name+'_compute');folder.mkdir(parents=True,exist_ok=False)
with (HERE/'heavy.lock').open('a+') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);res=b.reserve_compute(120);child=watch=None;rc=1;error=None
 dump(folder/'registration.json',{'script':name+'.py','source_sha256':sha(HERE/(name+'.py')),'phase':'final','max_seconds':120,'new_policy_settings':0})
 try:
  with (folder/'stdout.log').open('w') as out,(folder/'stderr.log').open('w') as err:
   child=subprocess.Popen([sys.executable,str(HERE/(name+'.py'))],stdout=out,stderr=err,start_new_session=True)
   watch=subprocess.Popen([sys.executable,str(HERE/'watchdog.py'),str(child.pid),str(os.getpid()),'120',str(folder/'watchdog.json')],start_new_session=True)
   while child.poll() is None:
    if watch.poll() is not None:raise RuntimeError('WATCHDOG_EXITED_BEFORE_CHILD')
    if time.monotonic()-res[0]>=120:raise TimeoutError('VALIDATION_TIME_LIMIT')
    time.sleep(.1)
   rc=child.returncode
 except Exception as exc:error=type(exc).__name__+':'+str(exc);rc=1
 finally:
  if child is not None and child.poll() is None:
   try:os.killpg(child.pid,signal.SIGTERM);child.wait(timeout=3)
   except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
   except ProcessLookupError:pass
  if watch is not None and watch.poll() is None:watch.terminate();watch.wait()
  elapsed=b.settle_compute(res);dump(folder/'completion.json',{'status':'COMPLETED' if rc==0 else 'FAILED','elapsed_seconds':elapsed,'returncode':rc,'error':error});print(name,rc,elapsed,flush=True)
 sys.exit(rc)
