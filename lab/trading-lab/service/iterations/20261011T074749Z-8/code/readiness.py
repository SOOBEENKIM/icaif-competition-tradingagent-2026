"""순차 입력의 인과성·고정 회계 정합성·명시적 두 입력 export 확인."""
from pathlib import Path
import json,hashlib,copy
import numpy as np
import torch
from stateful_core import StatefulPortfolio,rollout
from common_daily_replay import replay
from runtime_config import Settings,sha256,atomic_json

def main():
    cfg=Settings();data=dict(np.load(cfg.data,allow_pickle=False))
    if sha256(cfg.data)!='ac9a128660a03abb243b503134e67e302fa803d161c6b6bc247d87b89b366e49':raise ValueError('자료 해시 불일치')
    # 준비 검사는 train의 짧은 앞부분만 사용한다. 개발/닫힌시험 성능을 보지 않는다.
    ids=np.flatnonzero(data['train'])[:20];mask=np.zeros(len(data['X']),bool);mask[ids]=True
    x=np.zeros_like(data['X'],dtype='float32');x[mask]=data['X'][mask].clip(-8,8)
    torch.manual_seed(20261010);torch.set_num_threads(2);model=StatefulPortfolio()
    for head in (model.stock,model.cash):torch.nn.init.normal_(head[-1].weight,std=.05)
    checks=[]
    def check(name,value):
        checks.append({'name':name,'status':'PASS' if value else 'FAIL'})
        if not value:raise AssertionError(name)
    targets,states,trace=rollout(model,x,data,mask,'real','cpu')
    check('split_cash_reset',np.array_equal(states[0],np.r_[np.zeros(30),1.]))
    replayed=replay(targets[:,:30],data,mask)
    ledger={r['session']:r for r in replayed['ledger']}
    for t in trace[1:]:
        previous=str(data['calendar_dates'][t['calendar_index']-1]);a=ledger[previous]
        check('native_fee_share_cash_'+str(t['row_index']),np.allclose(a['shares'],t['shares'],atol=1e-8,rtol=1e-10) and abs(a['cash']-t['cash'])<1e-7)
    altered=copy.deepcopy(data);j=int(data['calendar_index'][ids[0]])
    altered['calendar_open'][j]*=1.7;altered['current_open'][ids[0]]*=1.7
    alt,_,_=rollout(model,x,altered,mask,'real','cpu')
    check('current_open_invariance',np.array_equal(alt[0],targets[0]))
    altered=copy.deepcopy(data);boundary=int(data['calendar_index'][ids[12]])
    altered['calendar_open'][boundary:]*=1.7;altered['calendar_last_close'][boundary:]*=1.3
    xx=x.copy();xx[ids[12:]]+=.3
    alt,_,_=rollout(model,xx,altered,mask,'real','cpu')
    check('future_prefix_invariance',np.array_equal(alt[:12],targets[:12]))
    empty=mask.copy();empty[ids[8]]=False
    targets_h,_,trace_h=rollout(model,x,data,empty,'real','cpu');rp=replay(targets_h[:,:30],data,empty)
    held={r['session']:r for r in rp['ledger']};t=trace_h[8];prev=str(data['calendar_dates'][t['calendar_index']-1])
    check('native_gap_hold',held[prev]['action']=='HOLD' and held[prev]['fee']==0 and np.allclose(held[prev]['shares'],t['shares']))
    missing=copy.deepcopy(data);missing['calendar_open'][j+3,0]=np.nan
    tm,_,_=rollout(model,x,missing,mask,'real','cpu');rm=replay(tm[:,:30],missing,mask)
    check('missing_quote_cancel',rm['ledger'][3]['action']=='HOLD' and rm['ledger'][3]['fee']==0)
    sx=torch.from_numpy(x[ids[:2]]);ss=torch.tensor(states[:2],dtype=torch.float32)
    shifted=ss.clone();shifted[:,0]+=.1;shifted[:,30]-=.1
    check('explicit_state_response',not torch.allclose(model(sx,ss),model(sx,shifted),atol=1e-8,rtol=0))
    dim=torch.export.Dim('batch',min=1,max=1255);ep=torch.export.export(model,(sx,ss),dynamic_shapes=({0:dim},{0:dim}),strict=True)
    check('cpu_stateful_export',torch.allclose(ep.module()(sx,ss),model(sx,ss),atol=1e-7,rtol=0))
    scaled=StatefulPortfolio(state_scale=31.);scaled.load_state_dict(model.state_dict())
    st,_,_=rollout(scaled,x,data,mask,'real','cpu')
    changed=copy.deepcopy(data);changed['calendar_open'][j]*=1.7
    current,_,_=rollout(scaled,x,changed,mask,'real','cpu')
    check('scaled_channel_first_target_invariance',np.array_equal(st[0],current[0]))
    scaled_ep=torch.export.export(scaled,(sx,ss),dynamic_shapes=({0:dim},{0:dim}),strict=True)
    check('scaled_explicit_export',torch.allclose(scaled_ep.module()(sx,ss),scaled(sx,ss),atol=1e-7,rtol=0) and sum(s.kind.name=='USER_INPUT' for s in scaled_ep.graph_signature.input_specs)==2 and not scaled_ep.constants)
    atomic_json(Path(__file__).parent.parent/'readiness.json',{'status':'PASS','checks':checks,'data_sha256':sha256(cfg.data),'actual_training_started':False,'test_evaluations':0,'code_sha256':{p.name:sha256(p) for p in Path(__file__).parent.glob('*.py')},'limitations':['공식 시점 인증 자료가 아닌 기존 일별 대용 데이터','미래 라벨 완전성을 기준으로 선택된 기존 표본 집합은 동일하게 유지']})
    print('준비 검사 PASS',len(checks))

if __name__=='__main__':main()
