from pathlib import Path
import argparse,subprocess,sys,json,time
ROOT=Path(__file__).resolve().parent
from evaluate_candidates import VARIANTS
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--variants',nargs='*');parser.add_argument('--result-file',default='new_candidate_results.json');args=parser.parse_args();selected=args.variants or VARIANTS;rows=[];started=time.time()
    for name in selected:
        for script,scenarios in [('evaluate_candidates.py',['complete_11_sessions','15_sessions_one_round_cancelled']),('evaluate_validation.py',['actual_validation_dates_replay'])]:
            paths=[ROOT/'experiments'/s/name/'summary.json' for s in scenarios]
            if not all(p.exists() for p in paths):
                q=subprocess.run([sys.executable,str(ROOT/script),'--variant',name],capture_output=True,text=True)
                (ROOT/(name+'_'+script+'.log')).write_text(q.stdout+q.stderr)
                if q.returncode:raise RuntimeError(name+' '+script+' failed; see retained local log')
            rows.extend(json.loads(p.read_text()) for p in paths)
        (ROOT/args.result_file).write_text(json.dumps(rows,indent=2)+'\n')
        print(json.dumps(dict(event='fixed_period_comparison_complete',candidate=name,completed=len(rows),elapsed_seconds=time.time()-started)),flush=True)
if __name__=='__main__':main()
