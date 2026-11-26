"""캐시 생성과 teacher forcing의 정렬·정밀도 차이를 수치로 확인합니다."""
import json
import torch
from runner import load_data
from data_pipeline import HERE,initial_account,save
from policy import Policy,account_state,routing_text,action_text,categorical_logprobs

examples,bundles=load_data();example=examples[0];b=bundles[example['round']['round_id']]
policy=Policy(trainable=True);cash,q=initial_account(b,0);state=account_state(b,cash,q)
rt=routing_text(b,state)
roll=policy.rollout(rt,lambda route:action_text(b,state,route),group=4)
codes=torch.tensor(roll['codes'],device='cuda');mask=torch.tensor(roll['mask'],device='cuda')
with torch.no_grad():
    dist=policy.action_distributions(roll['texts'],roll['codes'])
    lp=dist.gather(-1,codes[:,:,None]).squeeze(-1)
    old=torch.tensor(roll['old_logps'],device='cuda')
    direct=[]
    # 캐시 없이 각 prefix를 재계산하여 응답 위치 정렬을 검증합니다.
    x=policy.inputs(roll['texts'])
    for step in [0,1,5,15,31]:
        response=policy.digits[codes[:,:step]]
        ids=torch.cat([x.input_ids,response],dim=-1)
        attention=torch.cat([x.attention_mask,torch.ones_like(response)],dim=-1)
        logits=policy.model(input_ids=ids,attention_mask=attention,position_ids=(attention.cumsum(-1)-1).clamp_min(0),
                           use_cache=False,logits_to_keep=1).logits[:,-1,policy.digits]
        values=categorical_logprobs(logits,2 if step==0 else 10).gather(1,codes[:,step,None]).squeeze(1)
        direct.append({'step':step,'without_cache':values.cpu().tolist(),'rollout_cached':old[:,step].cpu().tolist(),
                       'teacher_forcing':lp[:,step].cpu().tolist(),'active':mask[:,step].cpu().tolist()})
    delta=(lp-old)[mask]
    result={'max_absolute_logprob_difference':float(delta.abs().max()),'mean_absolute_logprob_difference':float(delta.abs().mean()),
            'importance_ratio_min':float(delta.exp().min()),'importance_ratio_max':float(delta.exp().max()),'position_checks':direct}
save(HERE/'rollout_precision_diagnosis.json',result)
print(json.dumps(result,ensure_ascii=False,indent=2))
