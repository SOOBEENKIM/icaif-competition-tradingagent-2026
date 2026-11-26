# -*- coding: utf-8 -*-
"""CUDA 한 seed 작업을 수행한다. root만 실행하며 원본 실험과 별도 폴더에 기록한다."""
from pathlib import Path
import argparse,json,os,sys,time,traceback,fcntl,re,subprocess,copy,inspect,hashlib
from runtime_config import Settings,RUNTIME,RAW_SHA256,ENGINE_SHA256,atomic_json,read_json,sha256,now,identifier,verify_snapshot

WARNING='자동 연구는 2024 개발 검증만 사용합니다. 2025는 이미 조사한 일별 진단 자료입니다. 원래 후보6.020%의 공식7라운드 점수와 직접 비교하지 않습니다. 원논문 재현이 아닌 작은 적응 모델입니다.'
FEE=.001
CHECKS=(5,10,20,30,40)
PROGRESS=None
GPU_LOCK=None
ARTIFACT_VERSION='cpu-export-v2_20261011'


class ExportFailure(RuntimeError):pass


def constant_manifest(value,torch):
    """표준 tensor와 JSON 상수만 기록하며 사용자 정의 객체는 지원하지 않는다."""
    if isinstance(value,torch.Tensor):
        tensor=value.detach().cpu().contiguous()
        if not torch.isfinite(tensor).all():raise ExportFailure('그래프 상수가 유한하지 않습니다.')
        raw=tensor.reshape(-1).view(torch.uint8).numpy().tobytes()
        return {'kind':'tensor','shape':list(tensor.shape),'dtype':str(tensor.dtype),'sha256':hashlib.sha256(raw).hexdigest()}
    if value is None or isinstance(value,(bool,int,float,str)):
        json.dumps(value,allow_nan=False)
        return {'kind':'literal','type':type(value).__name__,'value':value}
    raise ExportFailure('표준 tensor/JSON 밖의 그래프 상수는 지원하지 않습니다.')


def save_cpu_export(model,example,max_batch,payload,job,torch):
    """선택된 GPU 모델을 바꾸지 않고 동일 파라미터의 CPU 그래프를 저장한다."""
    source=inspect.getsourcefile(type(model))
    architecture={'class':type(model).__qualname__,'module':type(model).__module__,'description':repr(model),'source_file':Path(source).name if source else None,'source_sha256':sha256(source) if source else None,'state_shapes':{k:list(v.shape) for k,v in payload['state_dict'].items()}}
    interface={'input_dtype':'torch.float32','input_shape':[None,30,18],'output_dtype':'torch.float32','output_shape':[None,31],'batch_min':1,'batch_max':int(max_batch),'long_only':True,'stock_cap':.3,'cash_index':30}
    payload.update({'artifact_version':ARTIFACT_VERSION,'architecture':architecture,'interface':interface,'export_status':'미완료','export_file':'model_cpu.pt2','export_sha256':None,'export_torch_version':str(torch.__version__)})
    torch.save(payload,job/'model.pt')
    try:
        cpu=copy.deepcopy(model).cpu().eval()
        sample=example[:2].detach().cpu().clone()
        if tuple(sample.shape)!=(2,30,18):raise ExportFailure('학습 자료의 두 표본이 필요합니다.')
        dim=torch.export.Dim('batch',min=1,max=int(max_batch))
        program=torch.export.export(cpu,(sample,),dynamic_shapes=({0:dim},),strict=True)
        exported=program.state_dict;expected=payload['state_dict']
        if set(exported)!=set(expected):raise ExportFailure('그래프와 선택 모델의 상태 키가 다릅니다.')
        for name,value in exported.items():
            other=expected[name]
            if value.shape!=other.shape or value.dtype!=other.dtype or not torch.equal(value.detach().cpu(),other.detach().cpu()):raise ExportFailure('그래프와 선택 모델의 상태가 다릅니다: '+name)
        signature=[{'kind':spec.kind.name,'target':spec.target,'arg':getattr(spec.arg,'name',str(spec.arg)),'persistent':getattr(spec,'persistent',None)} for spec in program.graph_signature.input_specs]
        constants={k:constant_manifest(v,torch) for k,v in program.constants.items()}
        with torch.no_grad():
            result=program.module()(sample)
            if not isinstance(result,torch.Tensor) or result.shape!=(2,31) or result.dtype!=torch.float32 or not torch.isfinite(result).all():raise ExportFailure('표준30×18→31 출력 인터페이스가 다릅니다.')
        torch.export.save(program,job/'model_cpu.pt2')
        payload.update({'export_status':'완료','export_sha256':sha256(job/'model_cpu.pt2'),'export_signature':signature,'export_constant_manifest':constants,'export_constants':copy.deepcopy(program.constants),'model_buffers':{k:v.detach().cpu().clone() for k,v in cpu.named_buffers()}})
        torch.save(payload,job/'model.pt')
        atomic_json(job/'architecture-lineage.json',{'artifact_version':ARTIFACT_VERSION,'architecture':architecture,'interface':interface,'export_signature':signature,'export_constant_manifest':constants,'export_sha256':payload['export_sha256'],'model_sha256':sha256(job/'model.pt'),'torch_version':str(torch.__version__),'example_source':'선택에 사용하지 않은 학습 표본 앞2개','해석':'CPU 실행 그래프는 저장 모델 재실행이다. 전략의 독립 수기 재구현을 뜻하지 않는다.'})
    except Exception as exc:
        payload['export_status']='실패';payload['export_error']=str(exc);torch.save(payload,job/'model.pt')
        atomic_json(job/'export-failure.json',{'status':'부분 완료','시각':now(),'설명':str(exc),'artifact_version':ARTIFACT_VERSION,'architecture':architecture,'interface':interface,'성과성공':False})
        raise ExportFailure('CPU 그래프 저장 실패로 성과 성공을 판정하지 않습니다: '+str(exc)) from exc


def acquire_gpu_lock(cfg,args):
    """CUDA 별칭을 실제 UUID로 합쳐 동일 물리 GPU의 다른 작업을 차단한다."""
    global GPU_LOCK
    logical=int(args.device.split(':')[1])
    visible=os.environ.get('CUDA_VISIBLE_DEVICES')
    mapping=visible.split(',') if visible else None
    physical=mapping[logical].strip() if mapping is not None else str(logical)
    inventory=subprocess.run(['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True,timeout=10)
    rows=[tuple(v.strip() for v in line.split(',')) for line in inventory.stdout.splitlines() if ',' in line]
    matched=[uuid for index,uuid in rows if physical==index or physical==uuid]
    if len(matched)!=1:raise RuntimeError('물리 GPU UUID를 확인할 수 없어 배타 실행을 보장하지 못합니다.')
    uuid=matched[0]
    key=re.sub(r'[^A-Za-z0-9_-]','_',str(uuid))
    folder=Path('/tmp')/('icaif-gpu-locks-'+str(os.getuid()));folder.mkdir(mode=0o700,parents=True,exist_ok=True)
    stream=(folder/(key+'.lock')).open('a+')
    try:fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        stream.close()
        raise RuntimeError('같은 물리 GPU의 다른 작업이 실행 중입니다. 대기·중복 학습 없이 이 작업을 차단합니다: '+physical)
    GPU_LOCK=stream
    stream.seek(0);stream.truncate()
    json.dump({'pid':os.getpid(),'run_id':args.run_id,'job_id':args.job_id,'physical_gpu':physical,'gpu_uuid':str(uuid),'acquired_at':now()},stream,ensure_ascii=False)
    stream.flush()
    record={'physical_gpu':physical,'gpu_uuid':str(uuid),'lock_key':key,'os_shared_lock_path':str(folder/(key+'.lock'))}
    atomic_json(cfg.project/'lab/trading-lab/service/gpu-locks'/(key+'.json'),{**record,'pid':os.getpid(),'run_id':args.run_id,'job_id':args.job_id,'acquired_at':now()})
    return record


def release_gpu_lock():
    global GPU_LOCK
    if GPU_LOCK is not None:
        fcntl.flock(GPU_LOCK,fcntl.LOCK_UN);GPU_LOCK.close();GPU_LOCK=None


def progress(**values):
    if PROGRESS is None:return
    old=read_json(PROGRESS,{})
    old.pop('error',None)
    old.update(values);old['updated_at']=now();old['warning']=WARNING
    atomic_json(PROGRESS,old)


def load_data(settings,np):
    manifest=read_json(settings.manifest)
    if not manifest or manifest.get('official_raw_only') is not True or manifest.get('raw_sha256')!=RAW_SHA256:raise ValueError('공식 원본만 사용한다는 자료 계약이 확인되지 않았습니다.')
    if sha256(settings.raw)!=RAW_SHA256:raise ValueError('실제 공식 원본 해시가 다릅니다.')
    if sha256(settings.data)!=manifest['dataset_sha256']:raise ValueError('학습 배열 해시가 다릅니다.')
    if sha256(RUNTIME/'common_daily_replay.py')!=ENGINE_SHA256 or manifest['common_replay_sha256']!=ENGINE_SHA256:raise ValueError('공통 계좌 엔진 해시가 다릅니다.')
    data={k:v for k,v in np.load(settings.data,allow_pickle=False).items()}
    x=data['X'];y=data['returns']
    if x.ndim!=3 or x.shape[1:]!=(30,18) or y.shape!=x.shape[:2] or not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError('30종목×18특징의 유한 배열이 필요합니다.')
    if not np.isfinite(data['current_open']).all() or not np.isfinite(data['next_open']).all() or (data['current_open']<=0).any() or (data['next_open']<=0).any():raise ValueError('실제 체결 시점 가격이 없습니다.')
    if not np.allclose(y,data['next_open']/data['current_open']-1,atol=1e-7,rtol=1e-6):raise ValueError('목표 수익률과 실제 가격 종료점이 다릅니다.')
    origin=data['decision_time'].astype(str);ends=data['target_end'].astype(str)
    if not np.all(origin[1:]>origin[:-1]) or not np.all(ends>origin) or not np.all(data['source_end'].astype(str)<origin):raise ValueError('입력·판단·목표의 시간 경계가 잘못되었습니다.')
    masks=[data[k].astype(bool) for k in ('train','valid','test')]
    if any(m.shape!=(len(x),) or not m.any() for m in masks) or np.any(sum(m.astype(int) for m in masks)>1):raise ValueError('학습·검증·진단 분할이 잘못되었습니다.')
    for mask,limit in zip(masks,('2024-01-01','2025-01-01','2026-01-01')):
        if np.any(ends[mask]>=limit):raise ValueError('목표 종료점이 다음 분할로 넘어갑니다.')
    if (origin[masks[1]]<'2024-01-01').any() or (origin[masks[2]]<'2025-01-01').any():raise ValueError('검증·진단 시작 경계가 다릅니다.')
    return data,manifest,masks


def score(metrics):return (metrics['sharpe_ratio'],metrics['cumulative_return'],-metrics['maximum_drawdown'],-metrics['turnover'])


def main():
    global PROGRESS
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root');parser.add_argument('--run-id',required=True);parser.add_argument('--job-id',required=True)
    parser.add_argument('--seed',type=int,choices=(20261010,20261011,20261012),default=20261010)
    parser.add_argument('--penalty',type=float,choices=(0.,.001),default=.001)
    parser.add_argument('--device',default='cuda:0');parser.add_argument('--mode',choices=('smoke','fit'),default='fit')
    parser.add_argument('--max-seconds',type=int,default=600);parser.add_argument('--max-epochs',type=int,default=40)
    parser.add_argument('--check-only',action='store_true')
    parser.add_argument('--evaluation-split',choices=('validation','test'),default='validation')
    args=parser.parse_args();cfg=Settings(args.project_root)
    identifier(args.run_id);identifier(args.job_id)
    if args.evaluation_split=='test':raise ValueError('자동 학습 실행본은 2025 시험을 차단합니다. 신뢰된 별도 승인·중앙 노출 원장·동결 체크포인트 평가기가 필요합니다.')
    if not args.device.startswith('cuda:') or not args.device[5:].isdigit():raise ValueError('실행 장치는 cuda:번호로 지정합니다. CPU 자동 대체는 하지 않습니다.')
    if not 1<=args.max_epochs<=40 or not 1<=args.max_seconds<=600:raise ValueError('사전 등록 상한은40epoch·600초입니다.')
    os.environ.setdefault('MPLCONFIGDIR',str(cfg.cache/'matplotlib'))
    os.environ['CUDA_DEVICE_ORDER']='PCI_BUS_ID'
    job_started=time.monotonic()
    import numpy as np,torch,joblib
    from sklearn.preprocessing import StandardScaler
    from model_core import DirectPortfolio,objective,sanitize,TURNOVER_REGULARIZATION,DOWNSIDE_COEFFICIENT
    from common_daily_replay import replay
    data,manifest,masks=load_data(cfg,np);train,valid,test=masks
    evaluation=valid if args.evaluation_split=='validation' else test
    evaluation_key=args.evaluation_split
    active=train|valid|(test if args.evaluation_split=='test' else np.zeros(len(train),dtype=bool))
    approval=None
    snapshot=verify_snapshot(cfg)
    job=cfg.job(args.run_id,args.job_id)
    if job.exists():raise ValueError('작업 폴더가 이미 있습니다. 기존 출력은 덮어쓰지 않습니다.')
    prereg={'등록시각':now(),'run_id':args.run_id,'job_id':args.job_id,'seed':args.seed,'penalty':args.penalty,'turnover_regularization':TURNOVER_REGULARIZATION,'downside_coefficient':DOWNSIDE_COEFFICIENT,'device':args.device,'mode':args.mode,'evaluation_split':args.evaluation_split,'test_evaluation_authorized':approval is not None,'max_seconds':args.max_seconds,'max_epochs':args.max_epochs,'validation_check_epochs':list(CHECKS),'evaluation_fee':FEE,'paid_api_krw':0,'warning':WARNING,'paths':cfg.describe(),'snapshot':snapshot,'data_sha256':sha256(cfg.data),'manifest_sha256':sha256(cfg.manifest),'raw_sha256':RAW_SHA256,'engine_sha256':ENGINE_SHA256,'code_sha256':{p.name:sha256(p) for p in RUNTIME.glob('*.py')},'분할':{n:{'samples':int(m.sum()),'first_origin':str(data['decision_time'][m][0]),'last_target':str(data['target_end'][m][-1])} for n,m in zip(('train','valid','test'),masks)},'선택':'2024 검증Sharpe/수익/낙폭/회전율 순서만 사용하며 두 번 연속 개선이 없으면 중지.자동 루프는2024만 평가. 시험은별도동결계약의명시승인1회만허용.','효용':'훈련순수익평균−2.5×훈련순수익분산−0.001×훈련평균회전율−하방계수×평균min(훈련순수익,0)^2. 하방계수만0또는2.5로비교하며2.5는기존GAMMA/2를고정한값이다. 순수익의학습비용계수와정확평가fee는0.001. 추가위험항은수수료나순수익수정이아니고경로최대낙폭을직접최소화하지않는다. 이전목표비중은이전fee보유차이를무시하는근사이다. 실제결과는같은exact계좌.','구조':'두arm공통이전기준구조:종목공유18→64→32→1Tanh 및18→32→1cash head;float32,AMP/TF32미사용','원본경로전략':'보존manifest의문자열은유지하고실제raw경로는설정으로해결한다.','libraries':{'python':sys.version.split()[0],'numpy':np.__version__,'torch':torch.__version__,'cuda_runtime':torch.version.cuda},'actual_training_started':False}
    prereg.update({'artifact_version':ARTIFACT_VERSION,'training_code_root':str(RUNTIME),'export_required':True,'export_interface':{'input':[None,30,18],'output':[None,31],'dtype':'torch.float32'},'fixed_audit_version':'cpu-export-audit-v2_20261011'})
    if args.check_only:
        print(json.dumps({'상태':'입력·해시검사통과','cuda_available':torch.cuda.is_available(),'사전등록':prereg},ensure_ascii=False,indent=2));return
    job.mkdir(parents=True);PROGRESS=job/'progress.json';atomic_json(job/'preregister.json',prereg)
    progress(status='GPU 잠금 확인 중',actual_training_started=False,pid=os.getpid(),run_id=args.run_id,job_id=args.job_id,device=args.device)
    lock_info=acquire_gpu_lock(cfg,args)
    if not torch.cuda.is_available():raise RuntimeError('실제CUDA가용성이확인되지않았습니다. CPU학습으로대체하지않습니다.')
    device=torch.device(args.device);torch.cuda.set_device(device)
    torch.set_num_threads(4);torch.manual_seed(args.seed);torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    prop=torch.cuda.get_device_properties(device)
    actual_uuid=str(getattr(prop,'uuid','')).lower().replace('gpu-','').replace('-','')
    locked_uuid=lock_info['gpu_uuid'].lower().replace('gpu-','').replace('-','')
    if actual_uuid!=locked_uuid:raise RuntimeError('CUDA 논리 장치와 잠근 물리 GPU UUID가 다릅니다.')
    prereg['실제GPU']={'name':prop.name,'total_memory_bytes':prop.total_memory,'visible_device_count':torch.cuda.device_count(),'visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES')}
    prereg['GPU배타잠금']=lock_info;atomic_json(job/'preregister.json',prereg)
    started=time.monotonic();deadline=float('inf')
    def budget():
        if time.monotonic()>=deadline:raise TimeoutError('600초이하의작업예산이끝났습니다.')
    progress(status='GPU 연산 검증 중',actual_training_started=False,device=str(device),run_id=args.run_id,job_id=args.job_id,seed=args.seed,pid=os.getpid(),physical_gpu=lock_info['physical_gpu'],gpu_uuid=lock_info['gpu_uuid'],evaluation_split=args.evaluation_split,current_model='DPPP 적응 신경망',epoch=0,max_epochs=args.max_epochs,train_loss=None,validation_loss=None)
    scaler=StandardScaler().fit(data['X'][train].reshape(-1,18))
    x=np.zeros_like(data['X'],dtype='float32')
    x[active]=np.clip(scaler.transform(data['X'][active].reshape(-1,18)).reshape((-1,30,18)),-8,8).astype('float32')
    y=np.zeros_like(data['returns'],dtype='float32');y[train]=data['returns'][train].astype('float32')
    target_scale=max(float(np.std(y[train])),1e-5)
    joblib.dump({'scaler':scaler,'clip':8.,'target_scale':target_scale,'fit_label_end':str(data['target_end'][train][-1])},job/'train_only_scaler.joblib')
    tx=torch.from_numpy(x[train]).to(device);ty=torch.from_numpy(y[train]).to(device);prices=torch.tensor(data['current_open'][train],dtype=torch.float32,device=device)
    # 신경망의 실제 연산·마지막 출력층 기울기를 같은 CPU입력과 비교한다.
    cpu=DirectPortfolio(18);gpu=DirectPortfolio(18).to(device);gpu.load_state_dict(cpu.state_dict())
    cx=torch.from_numpy(x[train][:8]);cy=torch.from_numpy(y[train][:8])
    co=cpu(cx);go=gpu(tx[:8]);cpu_loss=-(co[:,:30]*cy).mean();gpu_loss=-(go[:,:30]*ty[:8]).mean()
    cpu_loss.backward();gpu_loss.backward();torch.cuda.synchronize(device)
    out_delta=float(abs(co.detach().numpy()-go.detach().cpu().numpy()).max());grad_delta=0.;gradient_count=0
    if out_delta>2e-5:raise RuntimeError('CPU/GPU출력오차가허용범위를넘었습니다.')
    for name,cp in cpu.named_parameters():
        gp=dict(gpu.named_parameters())[name]
        if gp.grad is not None and not torch.isfinite(gp.grad).all():raise RuntimeError('GPU기울기가유한하지않습니다.')
        if cp.grad is not None or gp.grad is not None:
            if cp.grad is None or gp.grad is None:raise RuntimeError('CPU/GPU 기울기 존재 여부가 다릅니다.')
            a=cp.grad.numpy();b=gp.grad.detach().cpu().numpy();grad_delta=max(grad_delta,float(abs(a-b).max()))
            if not np.allclose(a,b,atol=2e-6,rtol=2e-4):raise RuntimeError('CPU/GPU출력층기울기오차가허용범위를넘었습니다.')
            gradient_count+=1
    if not gradient_count:raise RuntimeError('비교할 CPU/GPU 기울기가 없습니다.')
    smoke={'status':'PASS','device':str(device),'실제GPU':prereg['실제GPU'],'max_cpu_gpu_output_delta':out_delta,'max_last_layer_gradient_delta':grad_delta,'gradient_scope':'기울기가 있는 모든 파라미터','gradient_tensors_checked':gradient_count,'실제학습시작':False,'checked_at':now()}
    atomic_json(job/'device-smoke.json',smoke);del cpu,gpu
    if args.mode=='smoke':
        progress(status='GPU 연산 검증 완료',actual_training_started=False,epoch=0)
        atomic_json(job/'results.json',{'status':'SMOKE_COMPLETED','actual_training_started':False,'run_id':args.run_id,'job_id':args.job_id,'device':str(device),'paid_api_krw':0,'smoke':smoke,'warning':WARNING});print('GPU 연산·기울기 검증 완료');return
    started=time.monotonic();deadline=started+args.max_seconds
    torch.manual_seed(args.seed);torch.cuda.manual_seed_all(args.seed)
    fit_started=False
    history=[];completed=[];model=DirectPortfolio(18).to(device);opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
    best=None;best_state=None;best_epoch=None;failures=0;state='COMPLETED'
    def evaluate(targets,mask):return replay(sanitize(targets)[:,:30],data,mask,cost=FEE)
    try:
        for epoch in range(1,args.max_epochs+1):
            budget();model.train();loss,_,_=objective(model(tx),ty,prices,args.penalty)
            if not torch.isfinite(loss):raise RuntimeError('학습손실이유한하지않습니다.')
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();torch.cuda.synchronize(device);fit_started=True
            progress(status='학습 중',actual_training_started=True,epoch=epoch,train_loss=float(loss.detach().cpu()),validation_loss=None)
            if epoch in CHECKS or epoch==args.max_epochs:
                budget();model.eval()
                with torch.no_grad():v=model(torch.from_numpy(x[valid]).to(device)).detach().cpu().numpy()
                targets=np.zeros((len(x),31));targets[:,-1]=1;targets[valid]=v
                val=evaluate(targets,valid);s=score(val['metrics'])
                history.append({'epoch':epoch,'train_loss':float(loss.detach().cpu()),'validation_loss':-s[0],'validation_metrics':val['metrics'],'time':now()});atomic_json(job/'history.json',history)
                progress(status='검증 중',validation_loss=-s[0])
                if best is None or s>best:best=s;best_epoch=epoch;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};failures=0
                else:failures+=1
                if failures>=2:break
        if best_state is None:raise RuntimeError('검증으로선택한체크포인트가없습니다.')
        model.load_state_dict(best_state);model.eval();budget()
        targets=np.zeros((len(x),31));targets[:,-1]=1
        with torch.no_grad():targets[active]=sanitize(model(torch.from_numpy(x[active]).to(device)).detach().cpu().numpy())
        np.save(job/'targets.npy',targets)
        payload={'state_dict':best_state,'features':18,'selected_epoch':best_epoch,'seed':args.seed,'penalty':args.penalty,'turnover_regularization':TURNOVER_REGULARIZATION,'downside_coefficient':DOWNSIDE_COEFFICIENT,'fit_through':str(data['target_end'][train][-1]),'paper_reproduction':False}
        progress(status='CPU 그래프 저장 중',current_model='선택 모델의 CPU 실행 그래프')
        save_cpu_export(model,torch.from_numpy(x[train][:2]),len(x),payload,job,torch)
        prereg['artifact_version']=ARTIFACT_VERSION;prereg['구조']=payload['architecture']['description'];prereg['artifact_actual']={'export_file':'model_cpu.pt2','export_sha256':payload['export_sha256'],'architecture_source_sha256':payload['architecture']['source_sha256'],'model_sha256':sha256(job/'model.pt')};atomic_json(job/'preregister.json',prereg)
        validation=evaluate(targets,valid)
        final=validation if args.evaluation_split=='validation' else evaluate(targets,test)
        atomic_json(job/'validation.json',validation);atomic_json(job/'metrics_input.json',final);atomic_json(job/'ledger.json',final['ledger']);atomic_json(job/'trace.json',final['trace'])
        completed.append({'model':'DPPP 적응 신경망','seed':args.seed,'penalty':args.penalty,'turnover_regularization':TURNOVER_REGULARIZATION,'downside_coefficient':DOWNSIDE_COEFFICIENT,'selected_epoch':best_epoch,'epochs_completed':epoch,'validation':validation['metrics'],evaluation_key:final['metrics'],'evaluation_split':evaluation_key,'test_evaluations':int(evaluation_key=='test')})
        # 기준정책도같은자료·일정·.001평가비용을쓴다. 테스트로recipe를선택하지않는다.
        for name,w in [('현금',np.c_[np.zeros((len(x),30)),np.ones(len(x))]),('30종목+현금 균등',np.full((len(x),31),1/31.))]:
            budget();control=evaluate(w,evaluation);completed.append({'model':name,evaluation_key:control['metrics'],'evaluation_split':evaluation_key,'test_evaluations':int(evaluation_key=='test')})
            atomic_json(job/('control_cash.json' if name=='현금' else 'control_equal31.json'),control)
        with torch.no_grad():_,nets,_=objective(model(tx),ty,prices,args.penalty);nets=nets.detach().cpu().numpy()
        exact=evaluate(targets,train);session_net={r['session']:r['nav_after_period']/r['nav_before']-1 for r in exact['ledger']}
        diff=np.array([float(nets[k])-session_net[d[:10]] for k,d in enumerate(data['decision_time'][train].astype(str))])
        atomic_json(job/'surrogate_discrepancy.json',{'max_abs_return_difference':float(abs(diff).max()),'mean_abs_return_difference':float(abs(diff).mean()),'mean_surrogate_minus_exact_return':float(diff.mean()),'설명':'이전수수료에따른보유차이를무시하는훈련근사와exact계좌차이. 비용계수0은평가fee.001과의의도적차이도포함.'})
        budget()
    except TimeoutError as exc:
        state='TIMEOUT';atomic_json(job/'timeout.json',{'시각':now(),'설명':str(exc),'동결결과':completed})
    except ExportFailure as exc:
        state='PARTIAL';atomic_json(job/'partial-result.json',{'시각':now(),'설명':str(exc),'성과성공':False,'selected_epoch':best_epoch,'동결결과':completed})
    finally:
        training_elapsed=time.monotonic()-started
        verify_snapshot(cfg)
        if sha256(cfg.raw)!=RAW_SHA256 or sha256(cfg.data)!=prereg['data_sha256'] or sha256(cfg.manifest)!=prereg['manifest_sha256']:raise RuntimeError('실행중원본자료해시가바뀌었습니다.')
    output={'status':state,'updated_at':now(),'actual_training_started':fit_started,'device':str(device),'run_id':args.run_id,'job_id':args.job_id,'seed':args.seed,'penalty':args.penalty,'turnover_regularization':TURNOVER_REGULARIZATION,'downside_coefficient':DOWNSIDE_COEFFICIENT,'elapsed_seconds':time.monotonic()-started,'training_elapsed_seconds':training_elapsed,'total_job_elapsed_seconds':time.monotonic()-job_started,'paid_api_krw':0,'results':completed,'selection_used_test':False,'evaluation_split':evaluation_key,'test_evaluations':int(evaluation_key=='test'),'warning':WARNING,'preregister':prereg,'실행권한':'root실행','원본보존':True}
    atomic_json(job/'results.json',output)
    progress(status='완료' if state=='COMPLETED' else '부분 완료 · CPU 그래프 저장 실패' if state=='PARTIAL' else '시간 제한 중지',actual_training_started=fit_started,current_model=None,epoch=None,train_loss=None,validation_loss=None)
    if completed:
        m=completed[0][evaluation_key];b=completed[-1][evaluation_key];verdict='균등기준대비성능벡터를검토해야합니다. 현재후보는보존하며독립검산전승격하지않습니다.'
        atomic_json(job/'dashboard-result.json',{'id':args.run_id+'/'+args.job_id,'title':'CUDA 한 seed 환경·학습 검증','status':state,'kind':'2024 개발 검증' if evaluation_key=='validation' else '승인된2025일별진단','hypothesis':'한GPU에서신경망연산과원본동일계좌검산이실행되는가?','executed_at':output['updated_at'],'verdict':verdict,'method':f"실제장치{device},seed{args.seed},훈련비용계수{args.penalty},학습{int(train.sum())}/개발검증{int(valid.sum())}일,평가분할{evaluation_key}.40epoch/600초이하.",'limitations':WARNING+' 독립audit는아직진행전입니다.','headers':['모델','수익률','Sharpe','최대낙폭','회전율'],'rows':[[r['model'],f"{r[evaluation_key]['cumulative_return']*100:.4f}%",f"{r[evaluation_key]['sharpe_ratio']:.4f}",f"{r[evaluation_key]['maximum_drawdown']*100:.4f}%",f"{r[evaluation_key]['turnover']*100:.4f}%"] for r in completed]})
    print(json.dumps({'상태':state,'출력':str(job/'results.json'),'실제장치':str(device)},ensure_ascii=False))
    if state!='COMPLETED':raise SystemExit(2)

if __name__=='__main__':
    try:main()
    except Exception as exc:
        progress(status='실패',error=str(exc));traceback.print_exc();sys.exit(1)
    finally:release_gpu_lock()
