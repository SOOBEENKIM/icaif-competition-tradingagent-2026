"""Detached local runner. Closing Terminal is allowed; Mac still needs power/network."""
from pathlib import Path
import argparse,fcntl,json,os,signal,subprocess,sys,time
ROOT=Path(__file__).resolve().parent
PRIVATE=ROOT/'private/official'
def main():
 p=argparse.ArgumentParser();p.add_argument('action',choices=['start','stop','status']);p.add_argument('--upload',action='store_true');args=p.parse_args();PRIVATE.mkdir(parents=True,exist_ok=True);PRIVATE.chmod(0o700)
 record=PRIVATE/'background_process.json';lock=(PRIVATE/'background_control.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
 d=json.loads(record.read_text()) if record.exists() else {}
 def alive():
  if not d:return False
  try:
   os.kill(d['pid'],0)
   command=subprocess.check_output(['/bin/ps','-p',str(d['pid']),'-o','command='],text=True)
   return str(ROOT/'official_runner.py') in command
  except (OSError,subprocess.CalledProcessError):return False
 active=alive()
 if args.action=='status':print(json.dumps({'status':'RUNNING' if active else 'STOPPED','mode':d.get('mode'),'pid':d.get('pid')}));return
 if args.action=='stop':
  if active:os.killpg(d['pid'],signal.SIGTERM)
  print(json.dumps({'status':'STOP_SIGNAL_SENT' if active else 'ALREADY_STOPPED','saved_state_preserved':True}));return
 if active:raise SystemExit('Already running; inspect status before changing mode.')
 log=PRIVATE/'background.log';fd=os.open(log,os.O_WRONLY|os.O_APPEND|os.O_CREAT,0o600)
 command=['/usr/bin/caffeinate','-i',sys.executable,str(ROOT/'official_runner.py')]
 if args.upload:command.append('--upload')
 process=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=fd,stderr=fd,start_new_session=True,close_fds=True);os.close(fd)
 d={'pid':process.pid,'mode':'production' if args.upload else 'dry_run','started_at_epoch':time.time(),'runner':str(ROOT/'official_runner.py')}
 record.write_text(json.dumps(d,indent=2)+'\n');record.chmod(0o600)
 print(json.dumps({'status':'BACKGROUND_STARTED','mode':d['mode'],'pid':d['pid'],'terminal_can_close':True,'mac_must_be_awake_and_online':True}))
if __name__=='__main__':main()
