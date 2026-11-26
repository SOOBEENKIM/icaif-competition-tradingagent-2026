"""선택된 동결 모델의 훈련 한정 상태 반응 진단. 추가 fit/GPU/시험 평가 없음."""
from pathlib import Path
import json,hashlib
import numpy as np
import torch
from runtime_config import Settings,sha256,atomic_json,now
from stateful_core import StatefulPortfolio,rollout,objective

def main():
    cfg=Settings();data=dict(np.load(cfg.data,allow_pickle=False));train=data['train'].astype(bool)
    if sha256(cfg.data)!='ac9a128660a03abb243b503134e67e302fa803d161c6b6bc247d87b89b366e49' or (data['target_end'][train].astype(str)>='2024-01-01').any():raise ValueError('동결 훈련 자료/시점 계약 불일치')
    torch.set_num_threads(2);rows=[]
    for seed in (20261010,20261011,20261012):
        job=cfg.runs/'stateful_holdings_v1/workers'/('real_'+str(seed))
        result=json.loads((job/'results.json').read_text());audit=json.loads((job/'independent-audit.json').read_text())
        if audit['status']!='PASS':raise ValueError('동결 모델 감사 미통과')
        scaler=json.loads((job/'savedscaler.json').read_text());x=np.zeros_like(data['X'],dtype='float32');v=data['X'][train].copy();v-=np.array(scaler['mean']);v/=np.array(scaler['scale']);x[train]=np.clip(v,-8,8)
        payload=torch.load(job/'model.pt',map_location='cpu',weights_only=True);model=StatefulPortfolio();model.load_state_dict(payload['state_dict'])
        targets,states,trace=rollout(model,x,data,train,'real','cpu')
        with torch.no_grad():
            tx=torch.from_numpy(x[train]);ts=torch.tensor(states,dtype=torch.float32)
            real=model(tx,ts).numpy();zero=model(tx,torch.zeros_like(ts)).numpy()
        effect=np.abs(real-zero).sum(1);movement=np.abs(real[1:]-real[:-1]).sum(1)
        rows.append({'seed':seed,'train_origins':int(train.sum()),'selected_epoch':result['selected_epoch'],'state_effect_l1_mean':float(effect.mean()),'state_effect_l1_max':float(effect.max()),'daily_target_change_l1_mean':float(movement.mean()),'state_effect_to_daily_change_ratio':float(effect.mean()/movement.mean()) if movement.mean()>0 else None,'stock_state_temporal_std_mean':float(states[:,:30].std(0).mean()),'cash_state_mean':float(states[:,30].mean()),'model_sha256':sha256(job/'model.pt'),'audit_sha256':sha256(job/'independent-audit.json'),'state_source_end_max':str(data['source_end'][train][-1]),'train_target_end_max':str(data['target_end'][train][-1])})
    output={'schema_version':1,'status':'PASS','question_id':'training_causal_self_state_sensitivity','method_id':'frozen_counterfactual_state_zero_no_fit_v1','created_at':now(),'rows':rows,'data_sha256':sha256(cfg.data),'script_sha256':sha256(Path(__file__)),'new_training_jobs':0,'new_model_inferences_scope':'훈련 구간 동결CPU모델·상태 반응만 확인','new_validation_evaluations':0,'new_test_evaluations':0,'paid_api_krw':0,'limitations':['이 checkpoint는2024 개발에서 선택됐다. 훈련 반응 진단은 독립 일반화 검증이 아니다.','state zero는 반사실적 진단 입력이며 별도 거래 성능이 아니다.','작은 출력 반응이 실패의 인과 원인을 확정하지 않는다.','동일 과거자료·평가만 사용하며 기존 후보 자동교체 없음']}
    atomic_json(Path(__file__).parent.parent/'training-state-diagnostic.json',output);print(json.dumps(output,ensure_ascii=False))

if __name__=='__main__':main()
