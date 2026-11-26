"""학습 전 데이터 시점, 경계, 새 도구 조회, 계좌 제약을 검산합니다."""
import json
import numpy as np
import pandas as pd
import torch
from data_pipeline import *
from policy import allocation,grpo_terms

def main():
    bundles=json.loads((HERE/'tool_bundles.json').read_text())
    cases=json.loads((HERE/'training_examples.json').read_text())
    schedules=json.loads((HERE/'schedules.json').read_text())
    checks=0
    for b in bundles.values():
        cutoff=pd.Timestamp(b['cutoff'])
        for items in b['evidence'].values():
            for item in items:
                assert pd.Timestamp(item['available_at'])<cutoff
                checks+=1
    for x in cases:
        assert pd.Timestamp(x['future'][-1]['execution_time'])<pd.Timestamp('2024-01-01',tz='UTC')
        assert pd.Timestamp(x['round']['deadline'])<pd.Timestamp(x['round']['execution_time'])
        checks+=2
    assert len(cases)>650
    # 새 빠른 뉴스 조회는 원래 읽기 전용 SQL의 최신 결과와 같아야 합니다.
    data=ResearchData()
    for rid in [cases[0]['round']['round_id'],cases[len(cases)//2]['round']['round_id'],schedules['2024_Q4'][0]['round_id']]:
        b=bundles[rid]
        for ev in b['evidence']['news'][:3]:
            queried=news_asof(data.db,ev['ticker'],b['cutoff'],limit=1)
            assert queried and queried[0]['id']==ev['id'];checks+=1
    rng=np.random.default_rng(2026)
    for _ in range(1000):
        codes=rng.integers(0,10,size=32);codes[0]=1
        valid=rng.random(30)>.15
        w=allocation(codes,valid)
        assert w.shape==(30,) and w.min()>=0 and w.max()<=.3+1e-12 and w.sum()<=.95+1e-12 and not w[~valid].any()
        checks+=1
    # GRPO clipping 및 KL 수식의 자동미분을 유한차분으로 대조합니다.
    current=torch.tensor([[-.5,-.7],[-.8,-.4]],dtype=torch.float64,requires_grad=True)
    old=torch.tensor([[-.52,-.71],[-.82,-.42]],dtype=torch.float64)
    advantages=torch.tensor([1.,-1.],dtype=torch.float64)
    reference=old-.05
    mask=torch.ones_like(current)
    loss,_=grpo_terms(current,old,advantages,reference,mask)
    loss.backward();analytic=current.grad.detach().numpy().copy()
    def independent(x):
        rat=np.exp(x-old.numpy());a=advantages.numpy()[:,None]
        delta=reference.numpy()-x
        return float((-np.minimum(rat*a,np.clip(rat,.8,1.2)*a)+.02*(np.exp(delta)-delta-1)).mean())
    base=current.detach().numpy();numeric=np.zeros_like(base)
    for i in range(2):
        for j in range(2):
            plus=base.copy();minus=base.copy();plus[i,j]+=1e-6;minus[i,j]-=1e-6
            numeric[i,j]=(independent(plus)-independent(minus))/2e-6
    assert np.max(np.abs(analytic-numeric))<1e-7
    checks+=4
    before=json.loads((V1/'preservation_before.json').read_text())
    assert all(sha(p)==h for p,h in before.items())
    save(HERE/'input_checks.json',{'status':'통과','checks':checks,'training_days':len(cases),
         'evaluation_rounds':{k:len(v) for k,v in schedules.items()},'grpo_gradient_error':float(np.max(np.abs(analytic-numeric))),
         'old_preservation_files':len(before),'limitations':['주최 체결 원장 동일성 인증 아님','과거 뉴스 원문 불변성 인증 아님','2024는 개발 자료']})
    print(json.dumps({'status':'입력·제약·GRPO 수식·보존 검산 통과','checks':checks,'training_days':len(cases)},ensure_ascii=False))

if __name__=='__main__':main()
