# -*- coding: utf-8 -*-
"""저장된 CUDA 작업을 CPU에서 독립 검산한다. 학습·공통 계좌 모듈·외부 API를 실행하지 않는다."""
from pathlib import Path
import argparse,json,math,statistics,hashlib
from datetime import datetime
from zoneinfo import ZoneInfo
from runtime_config import Settings,RUNTIME,RAW_SHA256,atomic_json,read_json,sha256,now,verify_snapshot,identifier
AUDIT_VERSION='cpu-export-audit-v2_20261011'
LEGACY_TRAIN_SHA256='5fce40f0445139a4a839a34e5bee47c9ad9196b25d8a883c732daa85ff0eae38'
LEGACY_CORE_SHA256='dc56569fc5ab6799713037fd7fce1c9a43c0521c6ee8fc8d3e3beaea061c88e4'
LEGACY_RESULT_SHA256='b3d11cfbaf5be10db2893612afbaa18f6625e11de33cba35a9bd58c50b3ccdd9'
LEGACY_MODEL_SHA256='4768193f0136ddb5106040d07b7051496341f78666617841cbe6a750e3968209'
LEGACY_PREREG_SHA256='cfb832109af03720b04c17c69705c00cbf16f8d3c9c4c333a9064826103d5d17'


def constant_evidence(value,torch):
    if isinstance(value,torch.Tensor):
        t=value.detach().cpu().contiguous()
        assert torch.isfinite(t).all()
        return {'kind':'tensor','shape':list(t.shape),'dtype':str(t.dtype),'sha256':hashlib.sha256(t.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()}
    if value is None or isinstance(value,(bool,int,float,str)):
        json.dumps(value,allow_nan=False)
        return {'kind':'literal','type':type(value).__name__,'value':value}
    raise ValueError('사용자 정의 그래프 상수는 독립 평가 adapter에서 지원하지 않습니다.')


def load_cpu_graph(payload,job,torch,max_batch):
    interface=payload.get('interface',{})
    assert interface.get('input_shape')==[None,30,18] and interface.get('output_shape')==[None,31]
    assert interface.get('input_dtype')==interface.get('output_dtype')=='torch.float32'
    assert interface.get('batch_min')==1 and interface.get('batch_max')==max_batch
    assert interface.get('long_only') is True and interface.get('stock_cap')==.3 and interface.get('cash_index')==30
    path=job/'model_cpu.pt2'
    assert payload.get('export_file')=='model_cpu.pt2' and payload.get('export_status')=='완료'
    assert path.is_file() and sha256(path)==payload.get('export_sha256')
    assert payload.get('export_torch_version')==str(torch.__version__)
    program=torch.export.load(path)
    state=program.state_dict;expected=payload['state_dict']
    assert set(state)==set(expected)
    for name,t in state.items():
        other=expected[name]
        assert t.device.type=='cpu' and t.shape==other.shape and t.dtype==other.dtype and torch.equal(t,other.detach().cpu())
    signature=[{'kind':spec.kind.name,'target':spec.target,'arg':getattr(spec.arg,'name',str(spec.arg)),'persistent':getattr(spec,'persistent',None)} for spec in program.graph_signature.input_specs]
    assert signature==payload['export_signature']
    constants={k:constant_evidence(v,torch) for k,v in program.constants.items()}
    assert constants==payload['export_constant_manifest']
    assert set(program.constants)==set(payload['export_constants'])
    for name,value in program.constants.items():assert constant_evidence(value,torch)==constant_evidence(payload['export_constants'][name],torch)
    for spec in program.graph_signature.input_specs:
        if spec.kind.name=='BUFFER':
            expected_buffer=payload['model_buffers'][spec.target]
            actual=state[spec.target] if spec.target in state else program.constants[spec.target]
            assert actual.shape==expected_buffer.shape and actual.dtype==expected_buffer.dtype and torch.equal(actual.detach().cpu(),expected_buffer.detach().cpu())
        elif spec.kind.name not in ('PARAMETER','USER_INPUT','CONSTANT_TENSOR'):raise ValueError('지원되지 않는 그래프 입력 상태입니다: '+spec.kind.name)
    assert sum(spec.kind.name=='USER_INPUT' for spec in program.graph_signature.input_specs)==1
    return program.module(),{'mode':'저장CPU그래프재실행','graph_sha256':sha256(path),'state_tensors_checked':len(state),'constants_checked':len(constants),'signature':signature,'독립성한계':'저장 모델의 CPU 재실행이며 구조/전략을 수기로 다시 구현한 검증은 아니다.'}


def metric_check(value):
    rr=[p['nav_after_period']/p['nav_before']-1 for p in value['periods']]
    sd=statistics.stdev(rr) if len(rr)>1 else 0.
    peak=value['initial_nav'];dd=0.
    for point in value['valuation_points']:peak=max(peak,point['nav']);dd=max(dd,1-point['nav']/peak)
    return {'cumulative_return':value['valuation_points'][-1]['nav']/value['initial_nav']-1,'sharpe_ratio':math.sqrt(252)*statistics.mean(rr)/sd if sd else 0.,'maximum_drawdown':dd,'turnover':statistics.mean(p['traded_notional']/p['nav_before'] for p in value['periods'])}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project-root');p.add_argument('--run-id',required=True);p.add_argument('--job-id',required=True);args=p.parse_args()
    cfg=Settings(args.project_root);job=cfg.job(args.run_id,args.job_id)
    result=read_json(job/'results.json');prereg=read_json(job/'preregister.json');smoke=read_json(job/'device-smoke.json')
    if not result or not prereg or not smoke:raise ValueError('완료 결과·사전등록·GPU연산검증이 필요합니다.')
    snapshot=verify_snapshot(cfg)
    legacy_recipe=(args.run_id,args.job_id)==('cuda_environment_v1','seed_20261010') and prereg['code_sha256'].get('train.py')==LEGACY_TRAIN_SHA256 and prereg['code_sha256'].get('model_core.py')==LEGACY_CORE_SHA256 and not prereg.get('export_required') and sha256(job/'results.json')==LEGACY_RESULT_SHA256 and sha256(job/'model.pt')==LEGACY_MODEL_SHA256 and sha256(job/'preregister.json')==LEGACY_PREREG_SHA256
    submitted=Path(prereg.get('training_code_root',str(RUNTIME)))
    code_root=submitted.resolve()
    allowed=(cfg.lab/'service/iterations').resolve()
    if code_root!=RUNTIME.resolve():
        if allowed not in code_root.parents:raise ValueError('학습 코드 경로가 승인된 runtime/iteration 범위 밖입니다.')
        parts=code_root.relative_to(allowed).parts
        if len(parts)!=2 or parts[1]!='code':raise ValueError('iteration/<id>/code 경로만 허용합니다.')
        identifier(parts[0])
        if not submitted.is_absolute() or submitted.absolute()!=code_root:raise ValueError('학습 코드 경로의 symlink/상대경로를 허용하지 않습니다.')
        for folder in (submitted,*submitted.parents):
            if folder==allowed:break
            if folder.is_symlink():raise ValueError('학습 코드 폴더 symlink를 허용하지 않습니다.')
        for fixed in ('audit.py','runtime_config.py','common_daily_replay.py','origin-snapshot.json'):
            if (code_root/fixed).is_symlink() or sha256(code_root/fixed)!=sha256(RUNTIME/fixed):raise ValueError('고정 검산/경로/계좌/원본 계약이 바뀌었습니다: '+fixed)
    for name,expected in prereg['code_sha256'].items():
        if Path(name).name!=name:raise ValueError('사전등록 코드 이름이 파일 이름이 아닙니다.')
        if name=='audit.py':continue
        if legacy_recipe:continue
        path=(code_root/name).resolve()
        if path.parent!=code_root or sha256(path)!=expected:raise ValueError('실행 코드가 사전등록 해시와 다릅니다: '+name)
    if sha256(cfg.data)!=prereg['data_sha256'] or sha256(cfg.manifest)!=prereg['manifest_sha256'] or sha256(cfg.raw)!=RAW_SHA256:raise ValueError('입력 자료 해시가 다릅니다.')
    if smoke['status']!='PASS' or not smoke['device'].startswith('cuda:') or smoke['max_cpu_gpu_output_delta']>2e-5 or smoke['max_last_layer_gradient_delta']>2e-6:raise ValueError('CUDA 연산·기울기 검증이 통과하지 않았습니다.')
    if result['status']=='SMOKE_COMPLETED':
        report={'status':'PASS','분류':'GPU 연산 검증 결과 감사·학습 아님','checked_at':now(),'run_id':args.run_id,'job_id':args.job_id,'snapshot':snapshot,'smoke':smoke,'actual_training_started':False}
        atomic_json(job/'independent-audit.json',report);print(json.dumps(report,ensure_ascii=False));return
    if result['status']!='COMPLETED' or result['selection_used_test'] is not False or result['paid_api_krw']!=0:raise ValueError('완료·검증만 선택·유료API0 조건이 다릅니다.')
    assert result['device']==smoke['device']==prereg['device']
    assert result['seed']==prereg['seed'] and result['penalty']==prereg['penalty']
    assert 1<=prereg['max_epochs']<=40 and 1<=prereg['max_seconds']<=600
    assert result['training_elapsed_seconds']<=prereg['max_seconds']
    assert prereg['validation_check_epochs']==[5,10,20,30,40]
    input_hashes={name:sha256(job/name) for name in ('results.json','preregister.json','device-smoke.json','ledger.json','trace.json','metrics_input.json','validation.json','control_cash.json','control_equal31.json','history.json','targets.npy','model.pt','train_only_scaler.joblib')}
    if (job/'model_cpu.pt2').exists():input_hashes['model_cpu.pt2']=sha256(job/'model_cpu.pt2')
    if (job/'architecture-lineage.json').exists():input_hashes['architecture-lineage.json']=sha256(job/'architecture-lineage.json')
    import numpy as np,torch,joblib
    data={k:v for k,v in np.load(cfg.data,allow_pickle=False).items()};targets=np.load(job/'targets.npy',allow_pickle=False)
    assert targets.shape==(len(data['X']),31) and np.isfinite(targets).all()
    assert (targets[:,:30]>=0).all() and (targets[:,:30]<=.3+1e-12).all() and np.allclose(targets.sum(1),1,atol=1e-12)
    final=read_json(job/'metrics_input.json');validation=read_json(job/'validation.json')
    assert read_json(job/'ledger.json')==final['ledger'] and read_json(job/'trace.json')==final['trace']
    max_metric=max_cash=max_fee=max_nav=max_weight=0.;periods=0
    split='valid' if result.get('evaluation_split')=='validation' else 'test'
    key=result.get('evaluation_split','test')
    values=[(split,final,targets)]
    if split=='test':values.append(('valid',validation,targets))
    # 현금·균등 기준의 저장 원장도 같은 회계식으로 검증한다.
    cash=np.c_[np.zeros((len(targets),30)),np.ones(len(targets))];equal=np.full_like(targets,1/31.)
    values.extend([(split,read_json(job/'control_cash.json'),cash),(split,read_json(job/'control_equal31.json'),equal)])
    for split,value,weights in values:
        ci=data['calendar_index'][data[split]].astype(int)
        expected=list(data['calendar_dates'][int(ci.min()):int(ci.max())+1])
        assert [r['session'] for r in value['ledger']]==expected
        assert value['initial_nav']==1e6 and value['completed_periods']==len(expected)
        assert len(value['periods'])==len(expected) and len(value['valuation_points'])==1+2*len(expected)
        def native(day):return datetime.fromisoformat(str(day)+'T09:30:00').replace(tzinfo=ZoneInfo('America/New_York')).isoformat()
        assert value['valuation_points'][0]=={'as_of':native(expected[0]),'nav':1e6,'kind':'initial','stale_assets':[]}
        for row,period in zip(value['ledger'],value['periods']):
            assert period=={key:row[key] for key in ('start_time','end_time','nav_before','nav_after_period','traded_notional')}
        observed=metric_check(value)
        for name,v in observed.items():max_metric=max(max_metric,abs(v-value['metrics'][name]));assert abs(v-value['metrics'][name])<1e-10
        q=np.zeros(30);cash_usd=1e6;origins={int(i):w for i,w in zip(data['calendar_index'][data[split]],weights[data[split],:30])}
        for row_index,row in enumerate(value['ledger']):
            j=int(np.flatnonzero(data['calendar_dates']==row['session'])[0]);px=data['calendar_open'][j];npx=data['calendar_open'][j+1]
            assert np.isfinite(px).all() and np.isfinite(npx).all() and row['execution_stale_assets']==[] and row['endpoint_stale_assets']==[]
            before=cash_usd+float(q@px);newq=np.array(row['shares']);gross=float(abs((newq-q)*px).sum());fee=.001*gross
            newcash=cash_usd-float((newq-q)@px)-fee;nav=newcash+float(newq@npx)
            max_cash=max(max_cash,abs(newcash-row['cash']));max_fee=max(max_fee,abs(fee-row['fee']));max_nav=max(max_nav,abs(nav-row['nav_after_period']),abs(before-row['nav_before']))
            assert abs(newcash-row['cash'])<1e-7 and abs(fee-row['fee'])<1e-7 and abs(nav-row['nav_after_period'])<1e-7 and abs(before-row['nav_before'])<1e-7
            assert abs(gross-row['traded_notional'])<1e-7
            assert row['start_time']==native(data['calendar_dates'][j]) and row['end_time']==native(data['calendar_dates'][j+1])
            assert row['fee_rate']==.001 and row['execution_price_substituted'] is False
            if row['action']=='TRADE':
                actual=newq*px/(before-fee);max_weight=max(max_weight,float(abs(actual-origins[j]).max()));assert np.allclose(actual,origins[j],atol=1e-12)
            else:assert np.array_equal(q,newq) and gross==0
            close_nav=newcash+float(newq@data['calendar_last_close'][j]);marks=[m for m in value['valuation_points'] if m['kind']=='last_observed_close_proxy' and m['as_of']==str(data['calendar_last_close_time'][j])]
            assert len(marks)==1 and abs(marks[0]['nav']-close_nav)<1e-7
            assert value['valuation_points'][1+2*row_index]==marks[0]
            endpoint=value['valuation_points'][2+2*row_index]
            assert endpoint['kind']=='next_native_open' and endpoint['as_of']==row['end_time'] and abs(endpoint['nav']-nav)<1e-7 and endpoint['stale_assets']==[]
            q,cash_usd=newq,newcash;periods+=1
        assert value['stale_valuation_periods']==0
    learned=result['results'][0];assert learned['test_evaluations']==int(split=='test')
    assert learned[key]==final['metrics'] and learned['validation']==validation['metrics']
    history=read_json(job/'history.json');best=max(history,key=lambda h:(h['validation_metrics']['sharpe_ratio'],h['validation_metrics']['cumulative_return'],-h['validation_metrics']['maximum_drawdown'],-h['validation_metrics']['turnover']))
    assert learned['selected_epoch']==best['epoch'] and learned['epochs_completed']<=prereg['max_epochs']
    assert all(h['epoch'] in prereg['validation_check_epochs'] or h['epoch']==prereg['max_epochs'] for h in history)
    bundle=joblib.load(job/'train_only_scaler.joblib');scaler=bundle['scaler'];flat=data['X'][data['train']].reshape(-1,18)
    mean_error=float(abs(scaler.mean_-flat.astype(float).mean(0)).max());var_error=float(abs(scaler.var_-flat.astype(float).var(0)).max());assert mean_error<1e-12 and var_error<1e-10
    assert int(scaler.n_samples_seen_)==int(data['train'].sum())*30
    # 학습 코드를 호출하지 않고 저장 모델의 구조를 별도로 구성한다.
    class CPUModel(torch.nn.Module):
        def __init__(self):
            super().__init__();self.stock=torch.nn.Sequential(torch.nn.Linear(18,32),torch.nn.Tanh(),torch.nn.Linear(32,16),torch.nn.Tanh(),torch.nn.Linear(16,1));self.cash=torch.nn.Sequential(torch.nn.Linear(18,16),torch.nn.Tanh(),torch.nn.Linear(16,1))
        def forward(self,z):
            w=torch.softmax(torch.cat([self.stock(z).squeeze(-1),self.cash(z.mean(1))],dim=-1),dim=-1);s=w[:,:30].clamp(max=.3);return torch.cat([s,(1-s.sum(-1,keepdim=True)).clamp(min=0)],dim=-1)
    payload=torch.load(job/'model.pt',map_location='cpu',weights_only=True)
    if payload.get('artifact_version'):
        if payload['artifact_version']!='cpu-export-v2_20261011':raise ValueError('지원하지 않는 모델 artifact 버전입니다.')
        m,graph_review=load_cpu_graph(payload,job,torch,len(data['X']))
        assert prereg.get('export_required') is True and prereg['artifact_actual']['export_sha256']==payload['export_sha256']
        assert prereg['artifact_actual']['model_sha256']==sha256(job/'model.pt')
        assert payload['architecture']['source_sha256']==prereg['code_sha256']['model_core.py']
    else:
        if not legacy_recipe or (job/'model_cpu.pt2').exists():raise ValueError('새 구조의 CPU 그래프가 없습니다. 기존 고정 MLP 외 fallback을 지원하지 않습니다.')
        m=CPUModel();m.load_state_dict(payload['state_dict'],strict=True);m.eval()
        graph_review={'mode':'기존고정MLP수기재구현','graph_sha256':None,'legacy_recipe_hash_checked':True,'legacy_original_code_recheck':False,'독립성한계':'이미 승인한 첫 CUDA 결과/model/preregister의 정확한SHA에만 허용한다. 원래 버전의 코드 파일을 다시 읽은 검증은 아니며 보존된 사전등록SHA를 사용한다.'}
    active=data['train']|data['valid']|(data['test'] if split=='test' else np.zeros(len(targets),dtype=bool))
    x=np.clip(scaler.transform(data['X'][active].reshape(-1,18)).reshape((-1,30,18)),-8,8).astype('float32')
    w=np.zeros_like(targets);w[:,-1]=1
    with torch.no_grad():
        for batch in (1,2):
            probe=m(torch.from_numpy(x[:batch]))
            assert isinstance(probe,torch.Tensor) and probe.shape==(batch,31) and probe.dtype==torch.float32 and torch.isfinite(probe).all()
        if payload.get('artifact_version'):
            upper=m(torch.from_numpy(x[:1]).expand(len(data['X']),30,18).contiguous())
            assert upper.shape==(len(data['X']),31) and torch.isfinite(upper).all()
        raw=m(torch.from_numpy(x))
        assert isinstance(raw,torch.Tensor) and raw.shape==(int(active.sum()),31) and raw.dtype==torch.float32 and torch.isfinite(raw).all()
        assert (raw>=-1e-8).all() and (raw[:,:30]<=.3+2e-7).all() and (raw[:,30]<=1+2e-7).all()
        assert torch.allclose(raw.sum(1),torch.ones(len(raw)),atol=2e-6,rtol=0)
        w[active]=raw.numpy().astype(float)
    w[:,:30]=np.clip(w[:,:30],0,.3);w[:,:30]/=np.maximum(1.,w[:,:30].sum(1))[:,None];w[:,30]=1-w[:,:30].sum(1)
    cpu_delta=float(abs(w-targets).max());assert cpu_delta<2e-5
    assert payload['fit_through']==str(data['target_end'][data['train']][-1]) and payload['selected_epoch']==best['epoch']
    assert payload['seed']==prereg['seed'] and payload['penalty']==prereg['penalty']
    for i,name in enumerate(('control_cash.json','control_equal31.json'),1):assert result['results'][i][key]==read_json(job/name)['metrics']
    if split=='valid':assert result['test_evaluations']==0 and np.array_equal(targets[data['test']],np.c_[np.zeros((int(data['test'].sum()),30)),np.ones(int(data['test'].sum()))])
    verify_snapshot(cfg)
    assert all(sha256(job/name)==expected for name,expected in input_hashes.items())
    report={'status':'PASS','checked_at':now(),'run_id':args.run_id,'job_id':args.job_id,'검증모델수':3,'원장기간수':periods,'max_metric_error':max_metric,'max_cashflow_error_usd':max_cash,'max_fee_error_usd':max_fee,'max_nav_error_usd':max_nav,'max_target_error':max_weight,'max_saved_model_cpu_target_delta':cpu_delta,'scaler_mean_error':mean_error,'scaler_variance_error':var_error,'snapshot':snapshot,'selection_used_test':False,'evaluation_split':key,'test_evaluations':int(split=='test'),'training_elapsed_seconds':result['training_elapsed_seconds'],'total_job_elapsed_seconds':result['total_job_elapsed_seconds'],'surrogate_discrepancy_independently_verified':False,'paid_api_krw':0,'한계':['저장 결과와CPU추론 검산이며GPU학습을별도로반복하지않았다.','훈련비용근사의차이보고서는이감사의독립검산범위에포함하지않는다.','2025는이미점검한일별진단이고현재후보6.020%와직접비교하지않는다.','이작업은seed한개이므로3seed앙상블개선을주장하지않는다.']}
    report.update({'input_sha256':input_hashes,'data_sha256':prereg['data_sha256'],'manifest_sha256':prereg['manifest_sha256'],'code_sha256':prereg['code_sha256'],'seed':result['seed'],'penalty':result['penalty'],'verified_metrics':{r['model']:r[key] for r in result['results']},'audit_version':AUDIT_VERSION,'audit_sha256':sha256(Path(__file__)),'training_recorded_audit_sha256':prereg['code_sha256'].get('audit.py'),'audit_version_changed':prereg['code_sha256'].get('audit.py')!=sha256(Path(__file__)),'cpu_model_review':graph_review,'architecture':payload.get('architecture'),'interface':payload.get('interface'),'training_code_root':str(code_root)})
    atomic_json(job/'independent-audit.json',report)
    dashboard=read_json(job/'dashboard-result.json',{});dashboard['independent_review_status']='PASS';dashboard['limitations']=result['warning']+' 독립저장결과·계좌·CPU모델검산PASS. GPU재학습검증은아니다.';atomic_json(job/'dashboard-result.json',dashboard)
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
