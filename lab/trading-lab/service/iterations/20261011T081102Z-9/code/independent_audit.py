"""보유 상태 실험의 독립 CPU·시간·계좌 감사. 학습/주문/원본 변경을 하지 않는다.

저장 목표를 이용해 math.fsum으로 계좌를 재구성하고, 그 계좌에서 계산한
결정 직전 상태로 저장 CPU 그래프를 재추론한다. GPU 학습 재현이나 새로운
미관측 성능 검증은 아니다. hourly bar의 공개 시점 인증은 별도 제한이다.
"""
import argparse
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
from zoneinfo import ZoneInfo

DATA_SHA = 'ac9a128660a03abb243b503134e67e302fa803d161c6b6bc247d87b89b366e49'
ENGINE_SHA = 'c266067797a8ffff1c3908d48f2eec14fa097f24f86d1629695d06be3ec30816'
ET = ZoneInfo('America/New_York')
FEE = .001


def sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1048576), b''):
            result.update(chunk)
    return result.hexdigest()


def read(path):
    def invalid(value): raise ValueError('비유한 JSON 상수: ' + value)
    return json.loads(Path(path).read_text(), parse_constant=invalid)


def instant(value):
    stamp = dt.datetime.fromisoformat(str(value).replace('Z', '+00:00'))
    return stamp.replace(tzinfo=ET) if stamp.tzinfo is None else stamp


def opened(day): return instant(str(day) + 'T09:30:00')


def close(a, b, name, absolute=1e-5, relative=1e-9):
    if not math.isfinite(float(a)) or not math.isfinite(float(b)) or not math.isclose(float(a), float(b), abs_tol=absolute, rel_tol=relative):
        raise ValueError(name + ' 불일치')
    return abs(float(a)-float(b))


def vector(a, b, name, absolute=1e-10, relative=1e-9):
    if len(a) != len(b): raise ValueError(name + ' 길이 불일치')
    return max((close(x, y, name, absolute, relative) for x, y in zip(a, b)), default=0.)


def projected(raw):
    if len(raw) != 31 or any(not math.isfinite(float(x)) or float(x)<-1e-7 for x in raw):
        raise ValueError('그래프 출력 형식/유한성/long-only 불일치')
    stocks = [min(.3, max(0., float(x))) for x in raw[:30]]
    total = math.fsum(stocks)
    stocks = [x/max(1., total) for x in stocks]
    return stocks + [1-math.fsum(stocks)]

def actual_state_scale(program,expected):
    signature=program.graph_signature.input_specs
    state_arg=[s.arg.name for s in signature if s.kind.name=='USER_INPUT'][1]
    state_node=next(n for n in program.graph.nodes if n.op=='placeholder' and n.name==state_arg)
    multipliers=[n for n in state_node.users if n.op=='call_function' and str(n.target)=='aten.mul.Tensor' and len(n.args)==2 and n.args[0] is state_node and type(n.args[1]) in (int,float)]
    if len(multipliers)!=1 or float(multipliers[0].args[1])!=expected:raise ValueError('실제 export의 상태 배율과 사전등록 불일치')
    if any(n is not multipliers[0] and str(n.target)!='aten.sym_size.int' for n in state_node.users):raise ValueError('등록 배율을 우회하는 직접 상태 통로')
    return float(multipliers[0].args[1])

def audit_equal31(data,benchmark):
    import numpy as np
    indices=np.flatnonzero(data['valid']);ci=np.asarray(data['calendar_index'])[indices];calendar=np.asarray(data['calendar_dates']).astype(str)
    known=np.full(30,np.nan);source=np.array(['']*30,dtype=object);q=np.zeros(30);cash=1e6
    origins={int(j):(int(i),k) for k,(i,j) in enumerate(zip(indices,ci))};traces=[];states=[];targets=[]
    fixed=np.r_[np.full(30,1/31.),1-math.fsum([1/31.]*30)]
    def observe(raw,clock):
        good=np.isfinite(raw)&(raw>0);known[good]=raw[good];source[good]=clock
    for j in range(int(ci[0])):
        observe(data['calendar_open'][j],opened(calendar[j]).isoformat());observe(data['calendar_last_close'][j],str(data['calendar_last_close_time'][j]))
    for offset,j in enumerate(range(int(ci[0]),int(ci[-1])+1)):
        if j in origins:
            row,k=origins[j];nav=cash+math.fsum(q*known);state=np.r_[q*known/nav,cash/nav]
            states.append(state);targets.append(fixed);traces.append({'row_index':row,'calendar_index':j,'decision_time':str(data['decision_time'][row]),'source_times':source.tolist(),'state':state.tolist(),'shares':q.tolist(),'cash':float(cash),'target':fixed.tolist()})
        # 저장 기준 원장을 준비 trace에만 사용한다. audit_account가 독립 q/cash를 재구성해 대조한다.
        q=np.asarray(benchmark['ledger'][offset]['shares']);cash=float(benchmark['ledger'][offset]['cash'])
        observe(data['calendar_open'][j],opened(calendar[j]).isoformat());observe(data['calendar_last_close'][j],str(data['calendar_last_close_time'][j]))
    report=audit_account(data,np.asarray(targets),np.asarray(states),traces,benchmark,lambda row,state:fixed.tolist())
    expected={'cumulative_return':.22583308811739022,'sharpe_ratio':1.6860571481328321,'maximum_drawdown':.0878951302919927,'turnover':.01509218442320288}
    for key,value in expected.items():close(report['verified_metrics'][key],value,'고정 equal31 '+key,absolute=1e-12,relative=0)
    return report['verified_metrics']


def audit_account(data, targets, states, trace, final, infer):
    """공통 replay를 호출하지 않는 상태/계좌 재구성. infer(row,state)->31 비중."""
    import numpy as np
    indices = np.flatnonzero(np.asarray(data['valid'], bool))
    if targets.shape != (len(indices),31) or states.shape != targets.shape or len(trace)!=len(indices):
        raise ValueError('검증 분할 목표/상태/trace 행 수 불일치')
    calendar = np.asarray(data['calendar_dates']).astype(str)
    opens = np.asarray(data['calendar_open'], float)
    closes = np.asarray(data['calendar_last_close'], float)
    close_times = np.asarray(data['calendar_last_close_time']).astype(str)
    ci = np.asarray(data['calendar_index'], int)[indices]
    if len(set(ci.tolist()))!=len(ci) or np.any(ci[1:]<=ci[:-1]):
        raise ValueError('검증 원점 calendar 순서/중복 불일치')
    start,end = int(ci[0]),int(ci[-1])+1
    if end>=len(calendar): raise ValueError('계좌 종료 가격 원점 없음')
    origins = {int(j):(int(row),k) for k,(row,j) in enumerate(zip(indices,ci))}
    q=[0.]*30; cash=1e6
    last=[math.nan]*30; known_close=[math.nan]*30; source=['']*30
    def mark(raw):
        for a,value in enumerate(raw):
            if math.isfinite(float(value)) and value>0: last[a]=float(value)
        if not all(math.isfinite(p) and p>0 for p in last): raise ValueError('자산 평가 관측 없음')
        return list(last)
    def known(raw,clock):
        for a,value in enumerate(raw):
            if math.isfinite(float(value)) and value>0:
                known_close[a]=float(value);source[a]=str(clock)
    for j in range(start):
        for raw in (opens[j],closes[j]):
            for a,value in enumerate(raw):
                if math.isfinite(float(value)) and value>0: last[a]=float(value)
        known(opens[j],opened(calendar[j]).isoformat());known(closes[j],close_times[j])
    if not all(math.isfinite(p) and p>0 for p in known_close):
        raise ValueError('초기 상태에 실제 이전 세션 관측가격이 없습니다.')
    ledger=final['ledger']; periods=final['periods']; points=final['valuation_points']
    if len(ledger)!=end-start or len(periods)!=len(ledger) or len(points)!=1+2*len(ledger):
        raise ValueError('native calendar 원장/기간/평가점 수 불일치')
    if final['initial_nav']!=1e6 or final['completed_periods']!=len(ledger): raise ValueError('초기 자본/완료 기간 불일치')
    if points[0]['kind']!='initial' or instant(points[0]['as_of'])!=opened(calendar[start]): raise ValueError('초기 NAV 시점 불일치')
    close(points[0]['nav'],1e6,'초기 NAV')
    nav_marks=[1e6]; rr=[]; turns=[]; fees=[]
    maximum={'state':0.,'cpu_target':0.,'cash_usd':0.,'fee_usd':0.,'nav_usd':0.,'shares':0.}
    preceding_nav=1e6
    for offset,j in enumerate(range(start,end)):
        row=ledger[offset]; period=periods[offset]
        if row['session']!=calendar[j]: raise ValueError('원장 native session 불일치')
        selected=origins.get(j)
        target=None
        if selected:
            row_index,k=selected;record=trace[k]
            decision=instant(data['decision_time'][row_index])
            if str(data['decision_time'][row_index])[:4]!='2024' or instant(data['target_end'][row_index]).year!=2024:
                raise ValueError('검증 분할 밖 원점/목표 종료점')
            if instant(data['source_end'][row_index])>=decision or decision>=opened(calendar[j]):
                raise ValueError('시장 특징/결정/체결 시점 순서 불일치')
            if record['row_index']!=row_index or record['calendar_index']!=j or instant(record['decision_time'])!=decision:
                raise ValueError('상태 trace 원점/시각 불일치')
            if len(record['source_times'])!=30 or any(instant(t)>=decision for t in source):
                raise ValueError('결정 상태에 현재/미래 가격 시점이 있습니다.')
            if any(instant(a)!=instant(b) for a,b in zip(record['source_times'],source)):
                raise ValueError('실제 최신 과거 관측과 trace source_times 불일치')
            nav_decision=cash+math.fsum(a*b for a,b in zip(q,known_close))
            state=[a*b/nav_decision for a,b in zip(q,known_close)]+[cash/nav_decision]
            maximum['state']=max(maximum['state'],vector(state,states[k],'저장 실제 상태',absolute=2e-7),vector(state,record['state'],'trace 실제 상태',absolute=2e-7))
            vector(q,record['shares'],'결정 전 주식 수',absolute=1e-7)
            close(cash,record['cash'],'결정 전 현금')
            target=[float(x) for x in targets[k]]
            if any(not math.isfinite(x) or x<0 for x in target) or any(x>.3+1e-12 for x in target[:30]): raise ValueError('저장 목표 long-only/cap 위반')
            close(math.fsum(target),1.,'저장 목표 합',absolute=1e-12,relative=0)
            vector(target,record['target'],'trace 목표',absolute=1e-12,relative=0)
            cpu=projected(infer(row_index,state))
            maximum['cpu_target']=max(maximum['cpu_target'],vector(cpu,target,'CPU 그래프 목표',absolute=2e-5,relative=0))
        px=mark(opens[j]); missing=not all(math.isfinite(float(p)) and p>0 for p in opens[j])
        known(opens[j],opened(calendar[j]).isoformat())  # 해당일 추론 이후에만 갱신한다.
        before=cash+math.fsum(a*b for a,b in zip(q,px))
        close(before,preceding_nav,'연속 NAV')
        gross=fee=0.;action='HOLD'
        oldq=list(q)
        if target is not None and not missing:
            action='TRADE';lo,hi=0.,before
            for _ in range(60):
                mid=(lo+hi)/2
                obligation=mid+FEE*math.fsum(abs(target[a]*mid-q[a]*px[a]) for a in range(30))
                if obligation>before:hi=mid
                else:lo=mid
            post=(lo+hi)/2
            q=[target[a]*post/px[a] for a in range(30)]
            gross=math.fsum(abs((q[a]-oldq[a])*px[a]) for a in range(30));fee=FEE*gross
            cash-=math.fsum((q[a]-oldq[a])*px[a] for a in range(30))+fee
            if cash < -1e-7: raise ValueError('음수 현금')
            cash=max(0.,cash)
        if row['action']!=action or row['fee_rate']!=FEE or row['execution_price_substituted'] is not False:
            raise ValueError('거래/HOLD/수수료/체결 대체 계약 불일치')
        if target is None:
            if row['target_weights'] is not None: raise ValueError('미등록 origin 목표 없음 계약')
        else: vector(target[:30],row['target_weights'],'원장 목표',absolute=1e-12,relative=0)
        expected_stale=[a for a,p in enumerate(opens[j]) if not(math.isfinite(float(p)) and p>0)]
        if row['execution_stale_assets']!=expected_stale: raise ValueError('결측open 전체 취소 정보 불일치')
        maximum['shares']=max(maximum['shares'],vector(q,row['shares'],'체결 주식',absolute=1e-7))
        maximum['cash_usd']=max(maximum['cash_usd'],close(cash,row['cash'],'체결 현금'))
        maximum['fee_usd']=max(maximum['fee_usd'],close(fee,row['fee'],'양방향 fee'))
        close(gross,row['traded_notional'],'거래 금액')
        close(before,row['nav_before'],'체결 전 NAV')
        close_px=mark(closes[j]);close_nav=cash+math.fsum(a*b for a,b in zip(q,close_px))
        known(closes[j],close_times[j])  # 다음날 open은 결정 관측 buffer에 넣지 않는다.
        next_px=mark(opens[j+1]);nav=cash+math.fsum(a*b for a,b in zip(q,next_px))
        maximum['nav_usd']=max(maximum['nav_usd'],close(nav,row['nav_after_period'],'종료 NAV'))
        if instant(row['start_time'])!=opened(calendar[j]) or instant(row['end_time'])!=opened(calendar[j+1]):
            raise ValueError('원장 시작/종료 시점 불일치')
        for field in ('start_time','end_time','nav_before','nav_after_period','traded_notional'):
            if period[field]!=row[field]: raise ValueError('period와 원장 필드 불일치')
        for point,expected_nav,kind,clock,raw in ((points[1+2*offset],close_nav,'last_observed_close_proxy',instant(close_times[j]),closes[j]),(points[2+2*offset],nav,'next_native_open',opened(calendar[j+1]),opens[j+1])):
            if point['kind']!=kind or instant(point['as_of'])!=clock: raise ValueError('평가점 시각/종류 불일치')
            close(point['nav'],expected_nav,'평가점 NAV')
            stale=[a for a,p in enumerate(raw) if not(math.isfinite(float(p)) and p>0)]
            if point['stale_assets']!=stale: raise ValueError('평가점 결측 표시 불일치')
        nav_marks.extend((close_nav,nav));rr.append(nav/before-1);turns.append(gross/before);fees.append(fee);preceding_nav=nav
    mean=math.fsum(rr)/len(rr)
    std=math.sqrt(math.fsum((r-mean)**2 for r in rr)/(len(rr)-1)) if len(rr)>1 else 0.
    peak=nav_marks[0];mdd=0.
    for nav in nav_marks:peak=max(peak,nav);mdd=max(mdd,1-nav/peak)
    metrics={'cumulative_return':nav_marks[-1]/1e6-1,'sharpe_ratio':math.sqrt(252)*mean/std if std>0 else 0.,'maximum_drawdown':mdd,'turnover':math.fsum(turns)/len(turns)}
    metric_error=max(close(value,final['metrics'][key],'지표 '+key,absolute=1e-8,relative=0) for key,value in metrics.items())
    close(math.fsum(fees),final['total_fees'],'전체 fee')
    return {'status':'PASS','completed_periods':len(rr),'selected_origins':len(indices),'max_errors':maximum,'max_metric_error':metric_error,'verified_metrics':metrics,'decision_state_causal_timestamp_verified':True,'independent_accounting_verified':True}


def main():
    import numpy as np
    import torch
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root',required=True,type=Path)
    parser.add_argument('--job-dir',required=True,type=Path)
    args=parser.parse_args();root=args.project_root.resolve();job=args.job_dir.resolve()
    job.relative_to(root/'runs')
    output=job/'independent-audit.json'
    if output.exists():raise ValueError('기존 감사 결과 덮어쓰기 금지')
    data_path=root/'lab/trading-lab/challenger-pilot/data.npz'
    if sha(data_path)!=DATA_SHA:raise ValueError('동결 공식 archive-only 배열 SHA 불일치')
    engine=root/'lab/trading-lab/remote-runtime/common_daily_replay.py'
    if sha(engine)!=ENGINE_SHA:raise ValueError('고정 공통 engine SHA 불일치')
    names=('targets.npy','inputs.npy','state-trace.json','metrics_input.json','savedscaler.json','model_cpu.pt2','model.pt','results.json','ledger.json','history.json','initial-state.pt','control_equal31.json')
    hashes={name:sha(job/name) for name in names}
    recipe_path=job/'preregister.json' if (job/'preregister.json').exists() else job/'recipe.json'
    recipe=read(recipe_path);hashes[recipe_path.name]=sha(recipe_path)
    mode=recipe.get('state_mode')
    if mode not in ('real','zero'):raise ValueError('사전등록 state_mode=real/zero 필요')
    result=read(job/'results.json');history=read(job/'history.json')
    for key in ('run_id','job_id','seed','state_mode','state_scale'):
        if result.get(key)!=recipe.get(key):raise ValueError('결과/사전등록 동일 작업 연결 불일치: '+key)
    if result.get('status')!='COMPLETED' or result.get('actual_training_started') is not True or not str(result.get('device','')).startswith('cuda:') or result.get('evaluation_split')!='validation' or result.get('test_evaluations')!=0 or result.get('selection_used_test') is not False or result.get('paid_api_krw')!=0:
        raise ValueError('실제 GPU 완료·검증 전용·시험 미사용·0원 계약 불일치')
    if result.get('epochs_completed')!=40 or recipe.get('max_epochs')!=40:
        raise ValueError('두 arm 동일40epoch 완료 계약 불일치')
    if not isinstance(history,list) or [row['epoch'] for row in history]!=[5,10,20,30,40]:raise ValueError('동일 체크포인트 선택 일정 불일치')
    selected=max(history,key=lambda row:(row['validation']['sharpe_ratio'],row['validation']['cumulative_return'],-row['validation']['maximum_drawdown'],-row['validation']['turnover']))
    if result['selected_epoch']!=selected['epoch']:raise ValueError('사전등록 동일 선택 규칙 불일치')
    with np.load(data_path,allow_pickle=False) as archive:
        # 시험 X/labels는 추론/감사 배열로 만들지 않는다. 원본 hash 검산은 별도다.
        keys=('X','valid','train','calendar_dates','calendar_open','calendar_last_close','calendar_last_close_time','calendar_index','decision_time','target_end','source_end')
        data={key:archive[key] for key in keys}
    indices=np.flatnonzero(data['valid']);train=np.asarray(data['train'],bool)
    if np.any(np.asarray(data['target_end']).astype(str)[train]>='2024-01-01'):raise ValueError('scaler 학습 cutoff 위반')
    scaler=read(job/'savedscaler.json');mean=np.asarray(scaler['mean'],float);scale=np.asarray(scaler['scale'],float)
    if mean.shape!=(18,) or scale.shape!=(18,) or not np.isfinite(mean).all() or not np.isfinite(scale).all() or (scale<=0).any() or scaler['clip']!=8:
        raise ValueError('scaler 형식/clip 불일치')
    fit=np.asarray(data['X'][train],float).reshape(-1,18)
    variance=fit.var(axis=0);expected_scale=np.where(variance==0,1.,np.sqrt(variance))
    if not np.allclose(mean,fit.mean(axis=0),atol=1e-10,rtol=1e-9) or not np.allclose(scale,expected_scale,atol=1e-10,rtol=1e-9):raise ValueError('train-only scaler 수치 불일치')
    # StandardScaler.transform의 float32 in-place 두 연산과 같은 반올림을 쓴다.
    x=np.asarray(data['X'][indices],dtype='float32').copy();x-=mean;x/=scale;x=np.clip(x,-8,8)
    program=torch.export.load(job/'model_cpu.pt2');graph=program.module()
    signature=[{'kind':spec.kind.name,'target':spec.target,'arg':getattr(spec.arg,'name',str(spec.arg))} for spec in program.graph_signature.input_specs]
    if sum(s['kind']=='USER_INPUT' for s in signature)!=2 or any(s['kind'] not in ('PARAMETER','USER_INPUT') for s in signature) or program.constants:
        raise ValueError('고정 상태 모델은 명시적 두 입력·parameter만 허용합니다. 숨은 buffer/상수 입력 불허')
    verified_scale=actual_state_scale(program,recipe.get('state_scale'))
    payload=torch.load(job/'model.pt',map_location='cpu',weights_only=True)
    parameters=payload.get('state_dict') if isinstance(payload,dict) else None
    if not isinstance(parameters,dict) or set(parameters)!=set(program.state_dict):raise ValueError('저장 모델과 export의 state 키 불일치')
    if payload.get('state_scale')!=recipe.get('state_scale') or payload.get('state_mode')!=mode or payload.get('selected_epoch')!=result['selected_epoch']:raise ValueError('저장 모델/결과 동일 arm·선택epoch 불일치')
    for key,value in program.state_dict.items():
        if value.dtype!=torch.float32 or parameters[key].dtype!=value.dtype or parameters[key].shape!=value.shape or not torch.equal(value.cpu(),parameters[key].cpu()):raise ValueError('저장 모델과 export parameter 불일치: '+key)
    initial=torch.load(job/'initial-state.pt',map_location='cpu',weights_only=True)
    if not isinstance(initial,dict) or set(initial)!=set(parameters):raise ValueError('동일 초기값 상태 키 불일치')
    for key,value in initial.items():
        if value.dtype!=parameters[key].dtype or value.shape!=parameters[key].shape or not torch.isfinite(value).all():raise ValueError('초기 tensor dtype/shape/유한성 불일치')
    if all(torch.equal(initial[key],parameters[key]) for key in initial):raise ValueError('완료 모델의 parameter가 초기값과 모두 같습니다.')
    initial_sha=hashlib.sha256(b''.join(initial[key].numpy().tobytes() for key in sorted(initial))).hexdigest()
    if initial_sha!=recipe['initial_state_sha256']:raise ValueError('사전등록 초기 tensor SHA 불일치')
    origin_to_x={int(row):k for k,row in enumerate(indices)}
    def infer(row,state):
        given=np.zeros(31,dtype='float32') if mode=='zero' else np.asarray(state,dtype='float32')
        with torch.no_grad():value=graph(torch.from_numpy(x[origin_to_x[row]:origin_to_x[row]+1]),torch.from_numpy(given[None]))
        if not isinstance(value,torch.Tensor) or tuple(value.shape)!=(1,31) or value.dtype!=torch.float32:raise ValueError('export 두 입력/31 출력 인터페이스 불일치')
        return value.numpy()[0].astype(float).tolist()
    with torch.no_grad():
        for batch in (1,2):
            probe_state=torch.zeros((batch,31),dtype=torch.float32);probe_state[:,30]=1
            probe=graph(torch.from_numpy(x[:batch]),probe_state)
            if not isinstance(probe,torch.Tensor) or tuple(probe.shape)!=(batch,31) or probe.dtype!=torch.float32 or not torch.isfinite(probe).all():raise ValueError('CPU graph batch1/2 두 입력 인터페이스 불일치')
    final=read(job/'metrics_input.json')
    if read(job/'ledger.json')!=final['ledger']:raise ValueError('실제 저장 원장/metrics_input 원장 불일치')
    for key,value in final['metrics'].items():
        close(value,result['results'][0]['validation'][key],'실제 결과와 원장 지표 '+key,absolute=1e-8,relative=0)
        close(value,selected['validation'][key],'선택 history와 실제 결과 '+key,absolute=1e-8,relative=0)
    report=audit_account(data,np.load(job/'targets.npy',allow_pickle=False),np.load(job/'inputs.npy',allow_pickle=False),read(job/'state-trace.json'),final,infer)
    benchmark=read(job/'control_equal31.json');benchmark_metrics=audit_equal31(data,benchmark)
    benchmark_result=next(row['validation'] for row in result['results'] if row['model']=='30종목+현금 균등')
    for key,value in benchmark_metrics.items():close(value,benchmark_result[key],'동일 실제 equal31 결과 연결',absolute=1e-12,relative=0)
    report['benchmark_verified_metrics']=benchmark_metrics;report['benchmark_independent_accounting_verified']=True
    if any(sha(job/name)!=value for name,value in hashes.items()):raise ValueError('감사 중 입력 파일 변경')
    if sha(data_path)!=DATA_SHA or sha(engine)!=ENGINE_SHA:raise ValueError('감사 중 자료/engine 변경')
    report.update({'checked_at':dt.datetime.now(dt.timezone.utc).isoformat(),'run_id':result['run_id'],'job_id':result['job_id'],'seed':result['seed'],'selected_epoch':result['selected_epoch'],'epochs_completed':result['epochs_completed'],'initial_state_sha256':initial_sha,'state_mode':mode,'state_scale':verified_scale,'actual_export_state_scale_verified':True,'input_sha256':hashes,'data_sha256':DATA_SHA,'engine_sha256':ENGINE_SHA,'audit_sha256':sha(Path(__file__)),'torch_version':str(torch.__version__),'export_signature':signature,'export_constants_count':len(program.constants),'closed_test_evaluations':0,'paid_api_krw':0,'limitations':['저장 모델의 CPU 재실행이며 GPU 재학습은 아니다.','hourly bar의 실제 공개 시점은 인증하지 않는다; 기록 시각의 엄격한 과거성만 검산한다.','CPU 출력 오차 비교는 저장 목표가 만든 독립 재구성 계좌 상태를사용한다.','일별 proxy 개발검증이며 공식 7라운드 점수·2025 미관측 일반화·원후보 승격 근거가 아니다.','훈련 비용근사는 독립 재계산하지 않았다.']})
    temporary=output.with_suffix('.tmp');temporary.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n');temporary.replace(output)
    print(json.dumps(report,ensure_ascii=False))


if __name__=='__main__':main()
