# -*- coding: utf-8 -*-
"""여섯 seed·비용 작업의 GPU 배정 계획만 만든다. 프로세스·학습은 시작하지 않는다."""
import argparse,sys
from runtime_config import Settings,RUNTIME,atomic_json,now,identifier


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project-root');p.add_argument('--run-id',required=True);p.add_argument('--gpus',default='0,1,2,3');args=p.parse_args()
    cfg=Settings(args.project_root);identifier(args.run_id)
    gpus=[int(x) for x in args.gpus.split(',')]
    if not gpus or len(set(gpus))!=len(gpus) or any(g<0 or g>3 for g in gpus):raise ValueError('확인된 GPU번호0~3을 중복 없이 지정합니다.')
    output=cfg.runs/args.run_id/'queue.json'
    if output.exists():raise ValueError('실험큐가이미등록되어있습니다. 덮어쓰지않습니다.')
    jobs=[]
    for i,(cost,seed) in enumerate([(c,s) for c in (.001,0.) for s in (20261010,20261011,20261012)]):
        job_id=f'cost_{"001" if cost else "0"}_seed_{seed}';identifier(job_id);gpu=gpus[i%len(gpus)]
        jobs.append({'job_id':job_id,'status':'대기','physical_gpu':gpu,'seed':seed,'penalty':cost,'등록wave':i//len(gpus)+1,'환경':{'TRADING_PROJECT_ROOT':str(cfg.project)},'명령인자':[str(cfg.project/'.venv/bin/python'),str(RUNTIME/'launch_job.py'),'--run-id',args.run_id,'--job-id',job_id,'--seed',str(seed),'--penalty',str(cost),'--gpu',str(gpu),'--max-epochs','40','--max-seconds','600'],'검산명령인자':[str(cfg.project/'.venv/bin/python'),str(RUNTIME/'audit.py'),'--run-id',args.run_id,'--job-id',job_id]})
    plan={'상태':'계획등록·실행전','등록시각':now(),'run_id':args.run_id,'최대동시GPU작업':len(gpus),'동일물리GPU중복작업금지':True,'작업수':6,'jobs':jobs,'원칙':['root가먼저한CUDAseed환경검증을통과한뒤실행한다.','이파일은학습을시작하지않는다.','worker마다별도progress/results를쓴다.','GPU실제배정과실행시간은trainer결과로확인한다.','각작업600초·40epoch상한,전체round wallclock/GPU총사용시간은실행controller가별도유한예산으로등록한다.','세seed중실패가있으면앙상블완료로표시하지않는다.','모든세seed를동일평균하며2025점수로seed를고르지않는다.','GPU4개는연구·검토agent4개를의미하지않는다.'],'evaluation_split':'validation','paid_api_krw':0}
    atomic_json(output,plan);print('GPU작업큐등록완료·아직실행안함: '+str(output))

if __name__=='__main__':main()
