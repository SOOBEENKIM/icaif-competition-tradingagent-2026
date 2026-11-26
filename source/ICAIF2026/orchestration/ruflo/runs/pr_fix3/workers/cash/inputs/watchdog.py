import os,sys,time,signal,datetime,json
from pathlib import Path
pid,parent,seconds=int(sys.argv[1]),int(sys.argv[2]),float(sys.argv[3]);out=Path(sys.argv[4]);started=time.monotonic()
while True:
 try:os.kill(pid,0)
 except ProcessLookupError:break
 reason=None
 try:os.kill(parent,0)
 except ProcessLookupError:reason='PARENT_EXIT'
 if time.monotonic()-started>seconds:reason='CYCLE_TIMEOUT'
 if datetime.datetime.now(datetime.timezone.utc)>=datetime.datetime(2026,10,7,9,tzinfo=datetime.timezone.utc):reason='GLOBAL_DEADLINE'
 if reason:
  try:os.killpg(pid,signal.SIGTERM)
  except ProcessLookupError:pass
  time.sleep(3)
  try:os.killpg(pid,signal.SIGKILL)
  except ProcessLookupError:pass
  out.write_text(json.dumps({'reason':reason,'pid':pid,'TERM_then_KILL':True}));break
 time.sleep(.5)
