from pathlib import Path
import json,subprocess,sys,selectors,hashlib,os
import numpy as np
from nonlinear_head import features
ROOT=Path(__file__).resolve().parent
class RankTree:
    def __init__(self,h):
        self.spec=json.loads((ROOT/f'rank_tree_h{h}.json').read_text());self.covariance=np.array(self.spec['daily_covariance']);env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1');self.error=(ROOT/f'rank_worker_h{h}.log').open('a')
        self.proc=subprocess.Popen([sys.executable,str(ROOT/'rank_tree_worker.py'),str(h)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.error,text=True,bufsize=1,env=env);self.selector=selectors.DefaultSelector();self.selector.register(self.proc.stdout,selectors.EVENT_READ)
    def predict(self,o):
        f=features(o['hourly_intraday'],o['joint_metadata'],o['deep_X']);x=np.concatenate([f[:,:65],np.eye(30,dtype='float32')],axis=1);identity=hashlib.sha256(x.astype('float32').tobytes()).hexdigest()
        self.proc.stdin.write(json.dumps(dict(features=x.tolist(),input_identity=identity))+'\n');self.proc.stdin.flush()
        if not self.selector.select(30):self.proc.kill();raise RuntimeError('Ranking worker timeout')
        line=self.proc.stdout.readline()
        if not line:raise RuntimeError('Ranking worker exited; inspect retained local log')
        value=json.loads(line);p=np.array(value['prediction']);assert value['input_identity']==identity and p.shape==(30,) and np.isfinite(p).all();return p
    def __del__(self):
        if hasattr(self,'proc'):
            try:self.proc.stdin.close();self.proc.wait(timeout=2)
            except (OSError,subprocess.TimeoutExpired):self.proc.kill()
        if hasattr(self,'error'):self.error.close()
