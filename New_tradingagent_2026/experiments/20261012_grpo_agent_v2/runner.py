"""도구 호출 경로와 포트폴리오 출력을 함께 최적화하는 유한한 GRPO 실행."""
import argparse
import fcntl
import json
import os
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from data_pipeline import *
from policy import Policy,allocation,account_state,routing_text,action_text,grpo_terms

def reward(example,bundle,cash,shares,codes):
    weights=allocation(codes,bundle['valid'])
    px=np.array(example['round']['prices'])
    before=float(cash+shares@px)
    c,q,gross,fee=(cash,shares.copy(),0.,0.) if weights is None else fill(cash,shares,px,weights)
    points={example['round']['execution_time']:before}
    for f in example['future']:points[f['execution_time']]=float(c+q@np.array(f['prices']))
    for f in example['closes']:points[f['time']]=float(c+q@np.array(f['prices']))
    values=np.array([v for _,v in sorted(points.items())])
    drawdown=float(np.max(1-values/np.maximum.accumulate(values)))
    score=float(np.log(values[-1]/before)-.5*drawdown-.0005*gross/before)
    return score,{'net_log_return':float(np.log(values[-1]/before)),'drawdown':drawdown,'turnover':gross/before,'fees':fee}

def update(policy,optimizer,rt,rollout,rewards):
    policy.model.eval()
    routes=torch.tensor(rollout['routes'],device='cuda')
    codes=torch.tensor(rollout['codes'],device='cuda')
    sampled_action=torch.tensor(rollout['old_logps'],device='cuda')
    sampled_route=torch.tensor(rollout['route_old_logps'],device='cuda')
    mask=torch.tensor(rollout['mask'],device='cuda',dtype=torch.float32)
    rewards_tensor=torch.tensor(rewards,device='cuda')
    advantages=(rewards_tensor-rewards_tensor.mean())/rewards_tensor.std(unbiased=False).clamp_min(1e-5)
    with torch.no_grad(),policy.reference():
        reference_route=policy.route_logps([rt])[0][routes]
        reference_action=policy.action_distributions(rollout['texts'],rollout['codes']).gather(-1,codes[:,:,None]).squeeze(-1)
    policy.model.train()
    # 캐시를 사용한 BF16 수집과 학습 경로의 차이를 별도로 보정합니다.
    # PPO 비율의 분모는 같은 학습 경로에서 재계산한 갱신 전 정책입니다.
    with torch.no_grad():
        old_route=policy.route_logps([rt])[0][routes]
        old_action=policy.action_distributions(rollout['texts'],rollout['codes']).gather(-1,codes[:,:,None]).squeeze(-1)
        route_correction=(old_route-sampled_route).exp().clamp(max=2.)
        raw_correction=(old_action-sampled_action).exp()
        action_correction=raw_correction.clamp(max=2.)
    optimizer.zero_grad(set_to_none=True)
    current_route=policy.route_logps([rt])[0][routes]
    # 경로의 첫 토큰(도구 선택)과 뒤의 행동 토큰을 같은 길이 정규화로 합칩니다.
    normalizer=mask.sum(-1)+1
    route_ratio=(current_route-old_route).exp()
    route_surrogate=torch.minimum(route_ratio*advantages,route_ratio.clamp(.8,1.2)*advantages)
    route_delta=reference_route-current_route
    route_kl=route_delta.exp()-route_delta-1
    route_loss=((-route_surrogate+.02*route_kl)*route_correction/normalizer).mean()
    route_loss.backward()
    route_grad=sum(float(p.grad.detach().float().square().sum()) for p in policy.model.parameters() if p.grad is not None)**.5
    current_action=policy.action_distributions(rollout['texts'],rollout['codes']).gather(-1,codes[:,:,None]).squeeze(-1)
    recompute_error=float((current_action.detach()-old_action).abs()[mask.bool()].max())
    if recompute_error>1e-4:raise ValueError(f'갱신 전 동일 학습 경로 불일치: {recompute_error}')
    ratio=(current_action-old_action).exp()
    surrogate=torch.minimum(ratio*advantages[:,None],ratio.clamp(.8,1.2)*advantages[:,None])
    difference=reference_action-current_action
    kl=difference.exp()-difference-1
    action_loss=(((-surrogate+.02*kl)*action_correction*mask).sum(-1)/normalizer).mean()
    if not torch.isfinite(action_loss+route_loss):raise ValueError('GRPO 손실 비유한값')
    action_loss.backward()
    norm=torch.nn.utils.clip_grad_norm_([p for p in policy.model.parameters() if p.requires_grad],1.)
    if not torch.isfinite(norm):raise ValueError('기울기 비유한값으로 학습 중단')
    optimizer.step()
    policy.model.eval()
    return {'route_loss':float(route_loss.detach()),'action_loss':float(action_loss.detach()),'gradient_norm':float(norm),
            'route_gradient_norm':route_grad,'reward_mean':float(rewards_tensor.mean()),'reward_std':float(rewards_tensor.std(unbiased=False)),
            'selected_routes':rollout['routes'],'trade_trajectories':sum(int(c[0]) for c in rollout['codes']),
            'mean_action_kl':float((kl.detach()*mask).sum()/mask.sum()),'group_size':len(rewards),
            'training_path_recompute_error':recompute_error,
            'sampling_logprob_max_difference':float((old_action-sampled_action).abs()[mask.bool()].max()),
            'importance_correction_min':float(raw_correction[mask.bool()].min()),
            'importance_correction_max':float(raw_correction[mask.bool()].max()),
            'importance_correction_clipped_fraction':float((raw_correction[mask.bool()]>2).float().mean())}

def load_data():
    return json.loads((HERE/'training_examples.json').read_text()),json.loads((HERE/'tool_bundles.json').read_text())

def smoke():
    started=time.monotonic()
    examples,bundles=load_data()
    policy=Policy(trainable=True)
    optimizer=torch.optim.AdamW([p for p in policy.model.parameters() if p.requires_grad],lr=1e-5)
    rows=[]
    for example in examples[:3]:
        bundle=bundles[example['round']['round_id']]
        cash,shares=initial_account(bundle,example['initial_state'])
        state=account_state(bundle,cash,shares)
        rt=routing_text(bundle,state)
        rollout=policy.rollout(rt,lambda route:action_text(bundle,state,route),group=4)
        with torch.no_grad():
            codes=torch.tensor(rollout['codes'],device='cuda')
            actual=policy.action_distributions(rollout['texts'],rollout['codes']).gather(-1,codes[:,:,None]).squeeze(-1)
            mask=torch.tensor(rollout['mask'],device='cuda')
            error=float((actual-torch.tensor(rollout['old_logps'],device='cuda')).abs()[mask].max())
        # 차이는 숨기거나 허용오차로 지우지 않고 update의 중요도 가중으로 보정합니다.
        assert np.isfinite(error)
        rewards=[reward(example,bundle,cash,shares,c)[0] for c in rollout['codes']]
        result=update(policy,optimizer,rt,rollout,rewards)
        rows.append({'round_id':example['round']['round_id'],'rollout_recompute_max_logprob_error':error,**result})
        print(json.dumps(rows[-1],ensure_ascii=False),flush=True)
    assert any(x['route_gradient_norm']>0 for x in rows)
    assert any(x['reward_std']>0 for x in rows)
    save(HERE/'grpo_smoke.json',{'status':'통과','elapsed_seconds':time.monotonic()-started,'rows':rows,
         'max_allocated_bytes':torch.cuda.max_memory_allocated(),'checkpoints_used_for_training':False})

def train(seed,epochs):
    examples,bundles=load_data()
    policy=Policy(seed=seed,trainable=True)
    optimizer=torch.optim.AdamW([p for p in policy.model.parameters() if p.requires_grad],lr=1e-5)
    folder=HERE/'models'/f'seed{seed}'
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'history.jsonl').exists():raise ValueError('기존 학습 원장을 덮어쓰지 않습니다.')
    rng=np.random.default_rng(seed)
    start=time.monotonic();step=0
    for epoch in range(epochs):
        for idx in rng.permutation(len(examples)):
            example=examples[int(idx)];bundle=bundles[example['round']['round_id']]
            # 정해진 세 초기 계좌 상태를 epoch별로 순환합니다. 장기 연속 계좌 학습이라고 표기하지 않습니다.
            cash,shares=initial_account(bundle,(example['initial_state']+epoch)%3)
            state=account_state(bundle,cash,shares);rt=routing_text(bundle,state)
            rollout=policy.rollout(rt,lambda route:action_text(bundle,state,route),group=4)
            rewards=[reward(example,bundle,cash,shares,c)[0] for c in rollout['codes']]
            result=update(policy,optimizer,rt,rollout,rewards)
            step+=1
            row={'epoch':epoch+1,'step':step,'round_id':example['round']['round_id'],'elapsed_seconds':time.monotonic()-start,**result}
            with (folder/'history.jsonl').open('a') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')
            if step%20==0:print(json.dumps({'stage':'본학습','seed':seed,**row},ensure_ascii=False),flush=True)
            if step%100==0:
                # 감사용 실제 표본 경로. 훈련 전용 미래 보상은 평가 입력과 분리합니다.
                save(folder/f'trajectory_step{step}.json',{'round_id':example['round']['round_id'],'route_prompt':rt,
                    'rollout':rollout,'rewards':rewards,'label_end':example['future'][-1]['execution_time']})
        checkpoint=folder/f'epoch{epoch+1}'
        policy.model.save_pretrained(checkpoint,safe_serialization=True)
        save(checkpoint/'training.json',{'seed':seed,'epoch':epoch+1,'step':step,'elapsed_seconds':time.monotonic()-start,
             'adapter_sha256':sha(checkpoint/'adapter_model.safetensors'),'status':'해당 epoch 완료'})
    save(folder/'training_complete.json',{'status':'완료','seed':seed,'epochs':epochs,'steps':step,'training_days':len(examples),
         'rollout_trajectories':step*4,'elapsed_seconds':time.monotonic()-start,'max_allocated_bytes':torch.cuda.max_memory_allocated(),
         'final_adapter_sha256':sha(folder/f'epoch{epochs}/adapter_model.safetensors')})

def evaluate_policy(arm,period,seed,epoch):
    schedules=json.loads((HERE/'schedules.json').read_text());schedule=schedules[period]
    bundles=json.loads((HERE/'tool_bundles.json').read_text())
    adapter=None if arm=='untrained' else str(HERE/'models'/f'seed{seed}'/f'epoch{epoch}')
    policy=Policy(adapter=adapter)
    folder=HERE/'results'/period/('untrained' if adapter is None else f'seed{seed}_epoch{epoch}')
    if (folder/'summary.json').exists():raise ValueError('완성된 평가를 덮어쓰지 않습니다.')
    folder.mkdir(parents=True,exist_ok=True)
    def decide(r,cash,shares,ledger):
        bundle=bundles[r['round_id']];state=account_state(bundle,cash,shares)
        rt=routing_text(bundle,state)
        rollout=policy.rollout(rt,lambda route:action_text(bundle,state,route),group=1,greedy=True)
        route=rollout['routes'][0];codes=rollout['codes'][0]
        evidence=list(bundle['evidence']['price'])
        if route in (1,3):evidence+=bundle['evidence']['news']
        if route in (2,3):evidence+=bundle['evidence']['fundamentals']
        for ev in evidence:assert pd.Timestamp(ev['available_at'])<pd.Timestamp(r['deadline'])
        detail={'route':route,'codes':codes,'evidence':evidence,'selected_action':int(codes[0]),'prompt':rollout['texts'][0],
                'input_sha256':__import__('hashlib').sha256(rollout['texts'][0].encode()).hexdigest()}
        if (len(ledger)+1)%25==0:print(json.dumps({'stage':'평가','arm':arm,'seed':seed,'period':period,'completed':len(ledger)+1,'total':len(schedule)},ensure_ascii=False),flush=True)
        return allocation(codes,bundle['valid']),detail
    result=replay(schedule,decide)
    result['summary'].update({'arm':arm,'seed':seed if adapter else None,'epoch':epoch if adapter else 0,'period':period,
                              'adapter_sha256':sha(Path(adapter)/'adapter_model.safetensors') if adapter else None})
    save_replay(folder,result)
    print(json.dumps(result['summary'],ensure_ascii=False),flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['smoke','train','evaluate'])
    parser.add_argument('--seed',type=int,default=17);parser.add_argument('--epochs',type=int,default=1)
    parser.add_argument('--arm',choices=['untrained','trained'],default='untrained')
    parser.add_argument('--period',default='2024_Q1');parser.add_argument('--epoch',type=int,default=1)
    args=parser.parse_args()
    if args.mode!='smoke':
        contract=json.loads((HERE/'preregistration.json').read_text())
        for filename,expected in contract['frozen_sha256'].items():
            if sha(filename)!=expected:raise ValueError(f'동결 계약 해시 불일치: {filename}')
        if args.mode=='train' and (args.seed not in contract['seeds'] or args.epochs!=contract['epochs']):
            raise ValueError('사전등록 학습 범위 불일치')
    gpu=os.environ.get('CUDA_VISIBLE_DEVICES','')
    assert gpu in {'0','1','2','3'}
    with (HERE.parent/f'physical_gpu_{gpu}.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.mode=='smoke':smoke()
        elif args.mode=='train':train(args.seed,args.epochs)
        else:
            periods=['2024_Q1','2024_Q2','2024_Q3','2024_Q4','legacy_2026'] if args.period=='all' else [args.period]
            for period in periods:evaluate_policy(args.arm,period,args.seed,args.epoch)

if __name__=='__main__':main()
