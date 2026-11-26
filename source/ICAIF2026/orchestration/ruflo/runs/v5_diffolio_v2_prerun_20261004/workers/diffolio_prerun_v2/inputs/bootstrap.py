"""No scientific imports before an EOF-safe parent release and watchdog readiness."""
import argparse,os,select,sys,time
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--driver',required=True);ap.add_argument('--go-fd',type=int,required=True)
 ap.add_argument('--parent',type=int,required=True);ap.add_argument('--stop-at',type=float,required=True);a=ap.parse_args()
 if os.getppid()!=a.parent:return 71
 left=a.stop_at-time.monotonic()
 if left<=0:return 72
 ready,_,_=select.select([a.go_fd],[],[],left)
 if not ready:return 73
 release=os.read(a.go_fd,4);os.close(a.go_fd)
 if release!=b'RUN\n' or os.getppid()!=a.parent or time.monotonic()>=a.stop_at:return 74
 os.execv(sys.executable,[sys.executable,a.driver])
if __name__=='__main__':raise SystemExit(main())
