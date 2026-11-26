"""Compare predeclared saved epochs as training finishes; retain all trials."""
from pathlib import Path
import subprocess,sys,time,json
ROOT=Path(__file__).resolve().parent
def main():
    pending=[(seed,epoch) for epoch in [16,32,48,64] for seed in [21,22]];started=time.time()
    while pending:
        ready=[(s,e) for s,e in pending if (ROOT/'fits'/f'hybrid_202610{s}_risk0.5_budget1_roundcost'/f'epoch_{e}.pt').exists()]
        if not ready:
            if time.time()-started>1800:raise RuntimeError('Training checkpoints were not available in30minutes')
            time.sleep(5);continue
        for seed,epoch in ready:
            v=f'ppo_s{seed}_e{epoch}';p=subprocess.run([sys.executable,str(ROOT/'run_comparisons.py'),'--variants',v],capture_output=True,text=True);(ROOT/(v+'_comparison.log')).write_text(p.stdout+p.stderr)
            if p.returncode:raise RuntimeError(v+' comparison failed; inspect retained log')
            pending.remove((seed,epoch));print(json.dumps(dict(event='PPO_checkpoint_comparison_complete',seed=seed,epoch=epoch,remaining=len(pending))),flush=True)
if __name__=='__main__':main()
