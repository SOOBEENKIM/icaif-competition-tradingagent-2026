"""보유 상태의 단일인자 실험. 고정 wrapper의600초 상한 안에서만 실행."""
from pathlib import Path
import argparse,os,sys,time,json,copy,hashlib,importlib.util
from runtime_config import Settings,atomic_json,sha256,now,verify_snapshot,RUNTIME
from stateful_core import StatefulPortfolio,rollout,objective
import numpy as np
import torch

def main():
    p=argparse.ArgumentParser()
    for k in ('run-id','job-id','seed','penalty','evaluation-split','device','mode','max-epochs','max-seconds'):p.add_argument('--'+k,required=True)
    a=p.parse_args();cfg=Settings();seed=int(a.seed);epochs=int(a.max_epochs);seconds=int(a.max_seconds)
    if a.evaluation_split!='validation' or a.mode!='fit' or float(a.penalty)!=.001 or epochs>40 or seconds>600:raise ValueError('개발/비용/예산 계약 위반')
    mode='zero' if a.job_id.startswith('zero_') else 'real' if a.job_id.startswith(('real_','scale31_')) else None
    if mode is None:raise ValueError('사전등록 arm 이름 필요')
    state_scale=31. if a.job_id.startswith('scale31_') else 1.
    spec=importlib.util.spec_from_file_location('fixed_train',cfg.lab/'remote-runtime/train.py');base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
    data,manifest,masks=base.load_data(cfg,np);train,valid,test=masks
    before_guard=verify_snapshot(cfg);job=cfg.job(a.run_id,a.job_id);job.mkdir(parents=True,exist_ok=False)
    base.PROGRESS=job/'progress.json';lock=base.acquire_gpu_lock(cfg,a)
    start=time.monotonic()
    try:
        device=torch.device(a.device)
        if not torch.cuda.is_available():raise RuntimeError('CUDA 미확인')
        torch.cuda.set_device(device);torch.set_num_threads(2);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        prop=torch.cuda.get_device_properties(device)
        if str(prop.uuid).lower().replace('gpu-','').replace('-','')!=lock['gpu_uuid'].lower().replace('gpu-','').replace('-',''):raise RuntimeError('GPU UUID 불일치')
        # 원래와 동일한 train-only StandardScaler, clipping. 2025 배열을 변환/추론하지 않는다.
        from sklearn.preprocessing import StandardScaler
        scaler=StandardScaler().fit(data['X'][train].reshape(-1,18));x=np.zeros_like(data['X'],dtype='float32')
        for mask in (train,valid):x[mask]=np.clip(scaler.transform(data['X'][mask].reshape(-1,18)).reshape(-1,30,18),-8,8).astype('float32')
        atomic_json(job/'savedscaler.json',{'mean':scaler.mean_.tolist(),'scale':scaler.scale_.tolist(),'clip':8.,'fit_through':str(data['source_end'][train][-1]),'fit_label_end':str(data['target_end'][train][-1])})
        model=StatefulPortfolio(state_scale=state_scale).to(device);initial={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        torch.save(initial,job/'initial-state.pt')
        init_hash=hashlib.sha256(b''.join(initial[k].numpy().tobytes() for k in sorted(initial))).hexdigest()
        prereg={'execution_contract':'stateful_v2','run_id':a.run_id,'job_id':a.job_id,'seed':seed,'state_mode':mode,'state_scale':state_scale,'paid_api_krw':0,'test_evaluations':0,'initial_state_sha256':init_hash,'max_epochs':epochs,'max_seconds':seconds,'evaluation_fee':.001,'data_sha256':sha256(cfg.data),'code_sha256':{f.name:sha256(f) for f in RUNTIME.glob('*.py')},'GPU배타잠금':lock,'gradient_rule':'각 epoch의 현재 정책으로 train 순차 q/cash 상태를 다시 생성하되 상태 경로 기울기는 끊고 같은 상태에서 batch objective를 미분한다. 두 arm 모두 동일.','selection':'두 arm 모두40epoch 완료,5/10/20/30/40epoch 개발 Sharpe/수익/-MDD/-회전율 tuple 선택. 과거 실험의 조기중지와 다르므로 과거 결과와는 평가 조건만 동일.','objective':'기존 cycle1 regularized 효용(비용 .001, 회전율 정규화 .001)을 유지한다. 현금/상태 input 통로만 단일 비교요인.','snapshot':before_guard,'fixed_helper_sha256':sha256(cfg.lab/'remote-runtime/train.py')}
        atomic_json(job/'preregister.json',prereg)
        cpu=copy.deepcopy(model).cpu();sample=torch.from_numpy(x[train][:2]);state=torch.tensor([[0.]*30+[1.]]*2,dtype=torch.float32)
        with torch.no_grad():delta=float((cpu(sample,state)-model(sample.to(device),state.to(device)).cpu()).abs().max())
        if delta>2e-5:raise RuntimeError('CPU/GPU 출력 불일치')
        cy=torch.tensor(data['returns'][train][:2],dtype=torch.float32)
        cl=-(cpu(sample,state)[:,:30]*cy).mean();gl=-(model(sample.to(device),state.to(device))[:,:30]*cy.to(device)).mean()
        cl.backward();gl.backward();gradient_delta=0.
        for k,p in cpu.named_parameters():
            gp=dict(model.named_parameters())[k]
            if p.grad is None or gp.grad is None or not torch.isfinite(gp.grad).all():raise RuntimeError('기울기 미확인')
            gradient_delta=max(gradient_delta,float((p.grad-gp.grad.cpu()).abs().max()))
            if not torch.allclose(p.grad,gp.grad.cpu(),atol=2e-6,rtol=2e-4):raise RuntimeError('CPU/GPU 기울기 불일치')
        model.zero_grad()
        atomic_json(job/'device-smoke.json',{'status':'PASS','device':str(device),'gpu':prop.name,'max_output_delta':delta,'max_gradient_delta':gradient_delta})
        opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001);tx=torch.from_numpy(x[train]).to(device);ty=torch.tensor(data['returns'][train],dtype=torch.float32,device=device);prices=torch.tensor(data['current_open'][train],dtype=torch.float32,device=device)
        history=[];best=None;best_state=None;best_epoch=None;fails=0
        for epoch in range(1,epochs+1):
            if time.monotonic()-start>seconds-15:raise TimeoutError('작업 시간 예산 종료')
            base.progress(status='보유 상태 순차 학습 중',actual_training_started=epoch>1,epoch=epoch,max_epochs=epochs,seed=seed,device=str(device),pid=os.getpid(),state_mode=mode)
            _,states,_=rollout(model,x,data,train,mode,device)
            inp=torch.tensor(states if mode=='real' else np.zeros_like(states),dtype=torch.float32,device=device)
            model.train();loss,_=objective(model(tx,inp),ty,prices)
            if not torch.isfinite(loss):raise ValueError('손실 비유한')
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();torch.cuda.synchronize(device)
            if epoch in (5,10,20,30,40) or epoch==epochs:
                targets,_,_=rollout(model,x,data,valid,mode,device)
                from common_daily_replay import replay
                metrics=replay(targets[:,:30],data,valid,cost=.001)['metrics']
                score=(metrics['sharpe_ratio'],metrics['cumulative_return'],-metrics['maximum_drawdown'],-metrics['turnover'])
                history.append({'epoch':epoch,'train_loss':float(loss.detach().cpu()),'validation':metrics});atomic_json(job/'history.json',history)
                if best is None or score>best:best=score;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};best_epoch=epoch;fails=0
                else:fails+=1
        model.load_state_dict(best_state);targets,states,trace=rollout(model,x,data,valid,mode,device)
        np.save(job/'targets.npy',targets);np.save(job/'inputs.npy',states);atomic_json(job/'state-trace.json',trace)
        from common_daily_replay import replay
        result=replay(targets[:,:30],data,valid,cost=.001);atomic_json(job/'metrics_input.json',result);atomic_json(job/'ledger.json',result['ledger'])
        benchmark=replay(np.full((int(valid.sum()),30),1/31.),data,valid,cost=.001)
        atomic_json(job/'control_equal31.json',benchmark)
        cpu=copy.deepcopy(model).cpu().eval();example_x=torch.from_numpy(x[valid][:2]);example_s=torch.tensor(states[:2] if mode=='real' else np.zeros((2,31)),dtype=torch.float32)
        dim=torch.export.Dim('batch',min=1,max=1255)
        program=torch.export.export(cpu,(example_x,example_s),dynamic_shapes=({0:dim},{0:dim}),strict=True)
        if any(not torch.equal(program.state_dict[k],v) for k,v in best_state.items()):raise ValueError('export 상태 불일치')
        torch.export.save(program,job/'model_cpu.pt2');torch.save({'state_dict':best_state,'state_mode':mode,'state_scale':state_scale,'selected_epoch':best_epoch},job/'model.pt')
        guard=verify_snapshot(cfg)
        if sha256(cfg.data)!=prereg['data_sha256']:raise RuntimeError('자료 보존 실패')
        output={'status':'COMPLETED','updated_at':now(),'actual_training_started':True,'device':str(device),'execution_contract':'stateful_v2','run_id':a.run_id,'job_id':a.job_id,'seed':seed,'state_mode':mode,'state_scale':state_scale,'penalty':.001,'selected_epoch':best_epoch,'epochs_completed':epoch,'elapsed_seconds':time.monotonic()-start,'paid_api_krw':0,'evaluation_split':'validation','test_evaluations':0,'selection_used_test':False,'preregister':prereg,'results':[{'model':'보유 상태 입력' if mode=='real' else '동일 구조 상태 가림 대조','seed':seed,'selected_epoch':best_epoch,'validation':result['metrics']},{'model':'30종목+현금 균등','validation':benchmark['metrics']}],'original_guard':guard,'export_sha256':sha256(job/'model_cpu.pt2'),'audit_status':'미실행'}
        atomic_json(job/'results.json',output);base.progress(status='학습 완료 · 독립 검산 대기',actual_training_started=True,epoch=epoch)
        print(json.dumps(output['results'],ensure_ascii=False))
    finally:base.release_gpu_lock()

if __name__=='__main__':main()
