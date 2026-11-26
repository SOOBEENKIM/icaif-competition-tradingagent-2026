from common import *
import argparse,subprocess,signal
p=argparse.ArgumentParser();p.add_argument('stage');p.add_argument('--phase',default='development');p.add_argument('--seconds',type=int,default=1800);a=p.parse_args()
assert 1<=a.seconds<=5400,'CYCLE_TIME_LIMIT';folder=HERE/'cycles'/a.stage;folder.mkdir(parents=True,exist_ok=True)
if (folder/'completion.json').exists():raise RuntimeError('Completed/failed cycle exists; no blind rerun')
code={n:sha(HERE/n) for n in ['common.py','engine.py','models.py','qwen.py','driver.py','run_cycle.py','watchdog.py'] if (HERE/n).exists()}
if not a.stage.startswith('prepare') and a.stage!='smoke':
 review=json.loads((HERE/'code_review_approved.json').read_text())
 for n,h in review['code'].items():assert sha(HERE/n)==h,'REVIEW_CODE_HASH_CHANGED '+n
b=Budget(a.phase,a.stage)
with (HERE/'heavy.lock').open('a+') as f:
 fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
 reservation=b.reserve_compute(a.seconds)
 dump(folder/'registration.json',{'stage':a.stage,'phase':a.phase,'code':code,'source':sha(ROOT/'data/raw/hourly_market_data_2021_2026.parquet'),'seconds':a.seconds,'deadline':'2026-10-07T09:00:00Z','final_reserve_protected':True})
 with (folder/'stdout.log').open('w') as out,(folder/'stderr.log').open('w') as err:
  child=subprocess.Popen([sys.executable,str(HERE/'driver.py'),a.stage,a.phase],stdout=out,stderr=err,start_new_session=True)
  watch=subprocess.Popen([sys.executable,str(HERE/'watchdog.py'),str(child.pid),str(os.getpid()),str(a.seconds),str(folder/'watchdog.json')],start_new_session=True)
  try:rc=child.wait(timeout=a.seconds+5)
  except subprocess.TimeoutExpired:
   os.killpg(child.pid,signal.SIGKILL);rc=child.wait()
  finally:
   if watch.poll() is None:watch.terminate();watch.wait()
 elapsed=b.settle_compute(reservation)
 dump(folder/'completion.json',{'stage':a.stage,'phase':a.phase,'returncode':rc,'elapsed':elapsed,'status':'COMPLETED' if rc==0 else 'FAILED','code':code})
 print(json.dumps({'stage':a.stage,'status':'COMPLETED' if rc==0 else 'FAILED','elapsed':elapsed,'returncode':rc}),flush=True)
 sys.exit(rc)
