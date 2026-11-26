"""Small independent wall-time monitor for the director-owned scientific child group."""
import argparse,json,os,signal,time
from pathlib import Path
def alive(pid):
 try:os.kill(pid,0);return True
 except ProcessLookupError:return False
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--child',type=int,required=True);ap.add_argument('--parent',type=int,required=True)
 ap.add_argument('--ready-file',type=Path,required=True);ap.add_argument('--stop-at',type=float,required=True);ap.add_argument('--stop-file',type=Path,required=True);ap.add_argument('--result',type=Path,required=True)
 a=ap.parse_args();reason='CHILD_EXITED'
 a.ready_file.touch()
 while alive(a.child):
  if a.stop_file.exists():reason='SUPERVISOR_CLEAN_STOP';break
  if time.monotonic()>=a.stop_at or not alive(a.parent):
   reason='HARD_DEADLINE' if time.monotonic()>=a.stop_at else 'SUPERVISOR_DISAPPEARED'
   try:os.killpg(a.child,signal.SIGTERM)
   except ProcessLookupError:break
   end=time.monotonic()+1
   while alive(a.child) and time.monotonic()<end:time.sleep(.05)
   if alive(a.child):
    try:os.killpg(a.child,signal.SIGKILL)
    except ProcessLookupError:pass
   break
  time.sleep(.1)
 a.result.write_text(json.dumps({'reason':reason,'child_pid':a.child,'independent_timer':True})+'\n')
if __name__=='__main__':main()
