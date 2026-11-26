"""한 번 승인된 유한 학습·평가 작업만 수행하며 실제 종료 상태를 남깁니다."""
import argparse
import json
import os
import subprocess
import sys
from datetime import datetime,timezone
from data_pipeline import HERE,V1,save,sha

def main():
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int);args=p.parse_args()
    name='untrained' if args.seed is None else f'seed{args.seed}'
    folder=HERE/'jobs'/name;folder.mkdir(parents=True,exist_ok=True)
    if (folder/'status.json').exists():raise SystemExit('기존 작업은 덮어쓰지 않습니다.')
    protected=json.loads((V1/'preservation_before.json').read_text())
    assert all(sha(f)==h for f,h in protected.items())
    stages=[]
    if args.seed is not None:
        stages.append(('train',10800,[sys.executable,str(HERE/'runner.py'),'train','--seed',str(args.seed),'--epochs','1']))
    stages.append(('evaluate',7200,[sys.executable,str(HERE/'runner.py'),'evaluate','--arm','untrained' if args.seed is None else 'trained',
                                   '--seed',str(args.seed or 17),'--period','all','--epoch','1']))
    state={'job':name,'gpu':os.environ.get('CUDA_VISIBLE_DEVICES'),'started_at':datetime.now(timezone.utc).isoformat(),'stages':[]}
    for stage,limit,cmd in stages:
        entry={'stage':stage,'command':cmd,'timeout_seconds':limit,'status':'실행 중','started_at':datetime.now(timezone.utc).isoformat()}
        state['stages'].append(entry);save(folder/'status.json',state)
        with (folder/f'{stage}.log').open('x') as log:
            process=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            entry['pid']=process.pid;save(folder/'status.json',state)
            try:code=process.wait(timeout=limit)
            except subprocess.TimeoutExpired:
                import signal
                os.killpg(process.pid,signal.SIGTERM)
                try:process.wait(timeout=15)
                except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait()
                code=124
        entry.update({'returncode':code,'finished_at':datetime.now(timezone.utc).isoformat(),'status':'완료' if code==0 else '실패 또는 시간초과'})
        save(folder/'status.json',state)
        if code:break
    state['preservation_mismatches']=[f for f,h in protected.items() if sha(f)!=h]
    state['status']='완료' if all(s.get('returncode')==0 for s in state['stages']) and not state['preservation_mismatches'] else '실패 또는 부분 완료'
    save(folder/'status.json',state)
    print(json.dumps(state,ensure_ascii=False),flush=True)
    if state['status']!='완료':raise SystemExit(1)

if __name__=='__main__':main()
