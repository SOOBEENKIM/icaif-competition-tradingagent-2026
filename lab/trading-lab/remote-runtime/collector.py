"""보존된 연구 결과와 작업별 CUDA 진행 기록을 읽기 전용으로 투영한다."""
import csv
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

from runtime_config import Settings
CONFIG = Settings()
HERE = CONFIG.lab
SOURCE = CONFIG.source
METRICS = ('cumulative_return', 'maximum_drawdown', 'turnover', 'sharpe_ratio', 'average_stock_exposure', 'total_fees', 'trade_rounds')
CURRENT_ROLES = ('model_strategy','rules_reviewer','validation_reviewer')


def current_telemetry(records,cycle_id,adapter=None,present=False):
    """감독기 원장의 현재 반복 관측을 투영한다. 원시 개수로 검토 통과를 추론하지 않는다."""
    by_id={}
    for item in records:
        item=dict(item)
        if item.get('capture_id')!=cycle_id or item.get('captured_by')!='icaif-supervisor':continue
        if item.get('kind') not in ('agent_metadata','call_completed','agent_final'):continue
        key=item.get('event_id')
        args=item.get('arguments',{})
        if item.get('secret_suspected') is True or args.get('secret_suspected') is True:
            if 'arguments' in item:
                item['arguments']=dict(args);item['arguments'].pop('message',None)
            if 'output' in item:
                item['output']=dict(item['output']);item['output'].pop('message',None)
            if 'text' in item:item['text']='비밀값 의심 표시로 본문 제외'
            item['content_redacted']=True
        if isinstance(key,str):by_id[key]=item
    events=sorted(by_id.values(),key=lambda v:(v.get('timestamp',''),v.get('event_id','')))
    metadata=[e for e in events if e['kind']=='agent_metadata']
    calls=[e for e in events if e['kind']=='call_completed']
    finals=[e for e in events if e['kind']=='agent_final' and e.get('native_task_complete') is True]
    lookup={}
    for meta in metadata:
        role=meta.get('agent_role')
        for key in (meta.get('thread_id'),meta.get('agent_path')):
            if key:lookup[key]=role
    roles=[]
    for role in CURRENT_ROLES:
        metas=[m for m in metadata if m.get('agent_role')==role]
        replies=[m for m in finals if m.get('agent_role')==role]
        roles.append({'role':role,'metadata_observed':bool(metas),'profile_loading_observed':any(m.get('profile_loading_verified') is True for m in metas),'sessions':len({m.get('thread_id') for m in metas}),'native_completed_replies':len(replies),'latest_reply_at':replies[-1].get('timestamp') if replies else None,'thread_ids':[m.get('thread_id') for m in metas]})
    peer_calls=0
    for call in calls:
        args=call.get('arguments',{});out=call.get('output',{})
        target=args.get('target') or out.get('agent_id') or out.get('task_name')
        target_role=lookup.get(target)
        call['resolved_sender_role']=call.get('sender_role') or lookup.get(call.get('sender_agent_path'))
        call['resolved_target_role']=target_role
        if call.get('name') in ('send_message','followup_task') and call.get('call_output_observed') is True and call.get('success') is True and call.get('resolved_sender_role') in CURRENT_ROLES and target_role in CURRENT_ROLES and target_role!=call.get('resolved_sender_role'):
            peer_calls+=1
    adapter=adapter if isinstance(adapter,dict) else {}
    keys=('profile_loading_verified','actual_delegation_verified','actual_replies_verified','actual_peer_exchange_verified','peer_content_visibility','peer_content_verified','current_cycle_reply_bound')
    verified={k:adapter.get(k) for k in keys}
    return {'cycle_id':cycle_id,'canonical_file_present':present,'records':events,'roles':roles,'observed':{'events':len(events),'profile_roles':sum(r['profile_loading_observed'] for r in roles),'profile_sessions':sum(r['sessions'] for r in roles),'completed_calls':sum(c.get('call_output_observed') is True for c in calls),'peer_completed_calls':peer_calls,'native_completed_replies':len(finals),'encrypted_calls':sum(c.get('arguments',{}).get('encrypted_message') is True for c in calls)},'adapter_verification':verified,'interpretation':'현재 반복의 감독기 원시 관측이다. 역할/회신/교환의 계약 검증과 메시지 본문 검증은 별도 상태다.'}

def read_json(path, default=None):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default

def json_lines(path):
    try:lines=path.read_text().splitlines()
    except OSError:return []
    values=[]
    for line in lines:
        try:item=json.loads(line)
        except ValueError:continue
        if isinstance(item,dict):values.append(item)
    return values


def process_state(pid,expected):
    if not isinstance(pid,int) or pid<=0:return None
    try:os.kill(pid,0)
    except OSError:return False
    proc=Path('/proc')/str(pid)/'cmdline'
    if not proc.exists():return None
    try:
        command=proc.read_bytes().replace(bytes([0]),b' ').decode(errors='replace')
        return all(token in command for token in expected) if isinstance(expected,list) else expected in command
    except OSError:return None


def completed_training_records(paths):
    """실제 결과 파일을 작업별로 읽는다. 제어 모델을 GPU 학습 횟수로 세지 않는다."""
    records={}
    for path in paths:
        result=read_json(path,{})
        if not isinstance(result,dict) or not result.get('run_id') or not result.get('job_id'):continue
        fitted=[r for r in result.get('results',[]) if isinstance(r,dict) and isinstance(r.get('selected_epoch'),int)]
        item={key:result.get(key) for key in ('run_id','job_id','status','updated_at','actual_training_started','device','seed','evaluation_split','elapsed_seconds','training_elapsed_seconds','total_job_elapsed_seconds')}
        item['completed_models']=len(result.get('results',[]))
        item['neural_fit_count']=len(fitted)
        item['selected_epochs']=[{'model':r.get('model'),'seed':r.get('seed'),'selected_epoch':r['selected_epoch'],'epochs_completed':r.get('epochs_completed',result.get('epochs_completed'))} for r in fitted]
        item['current_model']=' · '.join(dict.fromkeys(str(r['model']) for r in fitted if r.get('model'))) or None
        item['epoch']=max((r['epochs_completed'] for r in item['selected_epochs'] if isinstance(r.get('epochs_completed'),int)),default=None)
        item['max_epochs']=result.get('preregister',{}).get('max_epochs')
        item['result_file']=str(path)
        records[(item['run_id'],item['job_id'])]=item
    return list(records.values())


def read_discovery():
    """새 근거 탐색의 실제 상태·현재 시도 파일만 읽기 전용으로 투영한다."""
    folder=HERE/'service'
    state_path=folder/'discovery-state.json'
    control_path=folder/'discovery-control.json'
    current=read_json(state_path)
    control=read_json(control_path)
    errors=[]
    for path,value in ((state_path,current),(control_path,control)):
        if path.exists() and not isinstance(value,dict):errors.append(path.name+' 읽기 실패 또는 객체 형식 아님')
    current=current if isinstance(current,dict) else {}
    control=control if isinstance(control,dict) else {}
    records={}
    identity=current.get('discovery_id')
    telemetry=current_telemetry([],identity)
    telemetry['scope']='discovery'
    if isinstance(identity,str) and re.fullmatch(r'[A-Za-z0-9_-]{1,100}',identity):
        attempt=folder/'discovery'/'attempts'/identity
        for name in ('hypothesis','review','launch','supervisor-result'):
            path=attempt/(name+'.json')
            value=read_json(path)
            if isinstance(value,dict):records[name]=value
            elif path.exists():errors.append(name+'.json 읽기 실패 또는 객체 형식 아님')
        # 이전 탐색의 last_result는 현재 탐색의 계약 검산으로 사용하지 않는다.
        outcome=records.get('supervisor-result',{})
        audit=outcome.get('contract_audit',{})
        telemetry_file=attempt/'agent-telemetry.jsonl'
        telemetry=current_telemetry(json_lines(telemetry_file),identity,audit.get('evidence',{}),telemetry_file.is_file())
        telemetry.update(scope='discovery',contract_status=audit.get('status'),new_evidence_verified=audit.get('evidence',{}).get('new_evidence_verified'))
        direct=[e for e in telemetry['records'] if e.get('kind')=='call_completed' and e.get('name') in ('send_message','followup_task') and e.get('success') is True and e.get('call_output_observed') is True and e.get('resolved_sender_role') in CURRENT_ROLES and e.get('resolved_target_role') in CURRENT_ROLES and e['resolved_sender_role']!=e['resolved_target_role']]
        for role in telemetry['roles']:
            role['profile_records']=sum(e.get('kind')=='agent_metadata' and e.get('agent_role')==role['role'] for e in telemetry['records'])
            role['direct_peer_sent']=sum(e['resolved_sender_role']==role['role'] for e in direct)
            role['direct_peer_received']=sum(e['resolved_target_role']==role['role'] for e in direct)
    elif identity is not None:
        errors.append('탐색 ID 형식 확인 필요 · 시도 파일을 읽지 않음')
    return {**current,'configured':state_path.is_file() or control_path.is_file(),'control':control,'attempt_records':records,'agent_telemetry':telemetry,'read_errors':errors}

def read_external_experiment():
    """독립 GPU 실험 상태와 동일 조건 비교 스냅샷을 읽기 전용으로 수집한다."""
    live_path=HERE/'service'/'external-experiment.json'
    comparison_path=HERE/'research-evidence'/'artifacts'/'stateful-comparison.json'
    live=read_json(live_path)
    comparison=read_json(comparison_path)
    errors=[]
    for path,value in ((live_path,live),(comparison_path,comparison)):
        if path.is_file() and not isinstance(value,dict):errors.append(path.name+' 읽기 실패 또는 객체 형식 아님')
    live=live if isinstance(live,dict) else {}
    comparison=comparison if isinstance(comparison,dict) else {}
    run_id=live.get('run_id')
    if isinstance(run_id,str) and re.fullmatch(r'[A-Za-z0-9_-]{1,100}',run_id):
        workers=[];new_rows=[]
        for job in sorted((CONFIG.runs/run_id/'workers').glob('*')):
            if not job.is_dir() or job.is_symlink():continue
            result=read_json(job/'results.json',{}) or {};progress=read_json(job/'progress.json',{}) or {}
            audit=read_json(job/'independent-audit.json',{}) or {}
            workers.append({'job_id':job.name,**progress,'result_status':result.get('status'),'audit_status':audit.get('status')})
            if result.get('status')=='COMPLETED':
                for row in result.get('results',[]):
                    if not isinstance(row.get('selected_epoch'),int):continue
                    new_rows.append({**row,'model':job.name+' · '+str(row.get('model','모델 기록 없음')),'job_id':job.name,'state_mode':result.get('state_mode',result.get('preregister',{}).get('state_mode')),'state_scale':result.get('state_scale',result.get('preregister',{}).get('state_scale')),'status':'완료','device':result.get('device'),'audit':audit.get('status','검산 대기'),'metrics':row.get('validation',{})})
        live['workers']=workers
        if workers:
            latest=max(workers,key=lambda p:p.get('updated_at',''))
            completed=[x for x in workers if x.get('result_status')=='COMPLETED']
            arms=live.get('required_arms',['real','zero'])
            seeds={x['job_id'].split('_')[-1] for x in completed if x['job_id'].split('_')[-1].isdigit()}
            completed_pairs={s for s in seeds if all(any(y['job_id']==arm+'_'+s for y in completed) for arm in arms)}
            live['progress']={**live.get('progress',{}),**latest,'completed_seeds':len(completed_pairs),'completed_jobs':len(completed),'completed_audits':sum(x.get('audit_status')=='PASS' for x in workers)}
            live['actual_training_started']=any(x.get('actual_training_started') is True for x in workers)
            live['updated_at']=max(live.get('updated_at',''),latest.get('updated_at',''))
        if new_rows:
            live['comparison']={**live.get('comparison',{}),'seed_rows':new_rows}
    return {**live,'configured':live_path.is_file() or comparison_path.is_file(),'comparison_snapshot':comparison,'source_files':[str(p.relative_to(HERE)) for p in (live_path,comparison_path) if p.is_file()],'read_errors':errors}

def state():
    errors = []
    status = read_json(SOURCE / 'FINAL_STATUS.json', {})
    experiments = []
    try:
        with (SOURCE / 'COMPARISON.csv').open(newline='') as stream:
            for row in csv.DictReader(stream):
                item = {key: row[key] for key in ('scenario', 'policy')}
                for key in METRICS:
                    item[key] = float(row[key]) if row.get(key) else None
                for key in ('all_four_non_worsening', 'all_strict_best_of_both'):
                    item[key] = row.get(key, '').lower() == 'true'
                experiments.append(item)
    except (OSError, ValueError, KeyError) as exc:
        errors.append('비교 자료 읽기 실패: ' + type(exc).__name__)
    pipeline = read_json(HERE / 'pipeline-audit.json', {})
    validation = read_json(HERE / 'validation-audit.json', {})
    trace = pipeline.get('trace', {})
    try:
        from trace_reader import read_trace
        trace = read_trace(SOURCE)
    except ImportError:
        pass
    except (OSError, ValueError, KeyError, TypeError) as exc:
        trace = {'missing': True, 'assets': [], 'detail': '최신 trace 읽기 실패: ' + type(exc).__name__}
        errors.append('최신 판단 추적 읽기에 실패했습니다. 이전 스냅샷을 최신 결과로 표시하지 않습니다.')
    audits = []
    for agent, audit in [('validation_reviewer', validation), ('pipeline_reviewer', pipeline)]:
        if audit:
            audits.append({'agent': agent, **audit})
    pilot_audit = read_json(HERE / 'challenger-pilot' / 'pilot-independent-audit.json', {})
    if pilot_audit:
        audits.append({'agent': 'validation_reviewer · 새 GPU pilot', 'status': pilot_audit.get('status'), 'checks': [
            {'name': '15개 모델 · 비용/NAV/비중 독립 검산', 'status': pilot_audit.get('status'), 'detail': str(pilot_audit.get('validation_plus_test_cashflow_periods_checked')) + '기간 · 지표 최대 오차 ' + str(pilot_audit.get('max_metric_error'))},
            {'name': '실제 MPS와 저장 모델 CPU 추론 일치', 'status': pilot_audit.get('actual_mps_smoke', {}).get('forward_backward'), 'detail': '저장 비중 최대 차이 ' + str(pilot_audit.get('max_saved_neural_cpu_inference_difference'))},
            {'name': '학습만 정규화 · 검증만 선택 · 3seed 모두 보고', 'status': 'PASS' if pilot_audit.get('selection_used_test') is False else '확인 필요', 'detail': pilot_audit.get('selection_audit_basis')},
        ], 'findings': [{'severity': '결과 해석', 'title': '새 모델의 성능 개선 미확인', 'evidence': pilot_audit.get('equal31_vs_cost_ensemble', {}).get('interpretation'), 'implication': '수익률·Sharpe·회전율 개선 미충족. 일부 낙폭만 낮음.', 'next_action': '기존 후보 보존. 이미 조사한 2025 일별 진단을 공식 점수 또는 새 미관측 검증으로 승격하지 않음.'}]})
    events = []
    event_file = HERE / 'events.jsonl'
    if event_file.exists():
        for line in event_file.read_text().splitlines():
            try:
                events.append(json.loads(line))
            except ValueError:
                errors.append('작성 중인 이벤트 1개를 다음 갱신까지 보류')
    # Actual inter-agent messages are supplied by the agents, never synthesized.
    # Pipeline report includes Korean summaries of the exact exchanges that the
    # validation report preserves verbatim. Display once, explicitly as summaries.
    message_audit = pipeline if pipeline.get('messages') else validation
    names = {'검증 agent': 'validation_reviewer', '파이프라인 agent': 'pipeline_reviewer'}
    for message in message_audit.get('messages', []):
            if not any(e.get('text') == message.get('text') and e.get('from') == message.get('from') for e in events):
                events.append({'timestamp': message.get('timestamp'), 'from': names.get(message.get('from'), message.get('from')), 'to': names.get(message.get('to'), message.get('to')), 'type': '실제 교환 요약', 'text': message.get('text', '')})
    primary = status.get('primary', {})
    research = read_json(HERE / 'research-catalog.json', {})
    workflow = read_json(HERE / 'research-workflow.json', {})
    training = read_json(HERE / 'challenger-pilot' / 'progress.json', {})
    new_runs = []
    for path in sorted((HERE / 'experiments').glob('*/dashboard-result.json')):
        run = read_json(path, {})
        if run:
            new_runs.append(run)
    pilot = read_json(HERE / 'challenger-pilot' / 'dashboard-result.json', {})
    if pilot:
        new_runs.append(pilot)
    remote_jobs=[]
    for path in sorted(CONFIG.runs.glob('*/workers/*/progress.json')):
        item=read_json(path,{})
        if item:
            item['run_id']=path.parents[2].name
            item['job_id']=path.parent.name
            item['process_alive']=process_state(item.get('pid'),['train.py','--run-id',str(item.get('run_id')),'--job-id',str(item.get('job_id'))])
            item['progress_file']=str(path.relative_to(CONFIG.project))
            remote_jobs.append(item)
    for path in sorted(CONFIG.runs.glob('*/launches/*/state.json')):
        item=read_json(path,{})
        run_id=path.parents[2].name;job_id=path.parent.name
        if item and not any(j.get('run_id')==run_id and j.get('job_id')==job_id for j in remote_jobs):
            item.update({'run_id':run_id,'job_id':job_id,'pid':item.get('worker_pid'),'current_model':'CUDA 작업 시작 검사','device':'cuda:0','actual_training_started':False})
            item['process_alive']=process_state(item.get('pid'),['train.py','--run-id',run_id,'--job-id',job_id])
            remote_jobs.append(item)
    # 보존된 검증 복사본과 실제 runs의 동일 작업은 한 번만 센다. 실제 runs를 우선한다.
    result_paths=sorted((HERE/'remote-verification').glob('**/results.json'))+sorted(CONFIG.runs.glob('*/workers/*/results.json'))
    completed_jobs=completed_training_records(result_paths)
    for result in completed_jobs:
        existing=next((j for j in remote_jobs if (j.get('run_id'),j.get('job_id'))==(result['run_id'],result['job_id'])),None)
        if existing is None:
            remote_jobs.append({**result,'process_alive':None})
        else:
            # 진행 기록의 PID/실제 프로세스는 유지하며 결과의 완료 정보만 투영한다.
            progress_updated_at=existing.get('updated_at')
            existing.update(result)
            existing['updated_at']=max(progress_updated_at or '',result.get('updated_at') or '')
        projected=existing if existing is not None else remote_jobs[-1]
        audit=read_json(Path(result['result_file']).parent/'independent-audit.json',{})
        if audit:projected['audit_status']=audit.get('status')
    if remote_jobs:
        running=[j for j in remote_jobs if j.get('status') in ('학습 중','GPU 연산 검증 중','검증 중')]
        training=dict(max(running or remote_jobs,key=lambda j:j.get('updated_at') or ''))
    successful=[r for r in completed_jobs if r.get('status')=='COMPLETED' and r.get('actual_training_started') is True]
    training['remote_completed_jobs']=len(successful)
    training['remote_neural_fit_count']=sum(r['neural_fit_count'] for r in successful)
    training['remote_result_models']=sum(r['completed_models'] for r in successful)
    training['remote_completed_job_records']=successful
    for path in sorted(CONFIG.runs.glob('*/workers/*/dashboard-result.json')):
        item=read_json(path,{})
        if item:new_runs.append(item)
    service_dir=HERE/'service'
    service=read_json(service_dir/'state.json',{})
    service['supervisor_alive']=process_state(service.get('supervisor_pid'),'service.py')
    service_results=json_lines(service_dir/'results.jsonl')[-50:]
    iterations=[]
    for folder in sorted((service_dir/'iterations').glob('*'))[-20:]:
        if not folder.is_dir():continue
        record={'id':folder.name}
        for name in ('hypothesis','implementation','review','decision','supervisor-result'):
            value=read_json(folder/(name+'.json'))
            if value is not None:record[name]=value
        telemetry_file=folder/'agent-telemetry.jsonl'
        evidence=record.get('supervisor-result',{}).get('contract_audit',{}).get('evidence',{})
        record['agent_telemetry']=current_telemetry(json_lines(telemetry_file),folder.name,evidence,telemetry_file.is_file())
        iterations.append(record)
        for event in json_lines(folder/'events.jsonl'):
            if not any(e==event for e in events):events.append(event)
    for event in json_lines(service_dir/'events.jsonl'):
        if not any(e==event for e in events):events.append(event)
    service['iterations']=iterations
    service['results']=service_results
    service['current_agent_telemetry']=current_telemetry([],service.get('cycle_id'))
    if iterations:
        current=next((v for v in reversed(iterations) if v['id']==service.get('cycle_id')),None)
        if current is not None:
            service['current_hypothesis']=current.get('hypothesis')
            service['current_review']=current.get('review')
            service['current_decision']=current.get('decision')
            service['current_agent_telemetry']=current['agent_telemetry']
    for path in sorted(CONFIG.runs.glob('*/workers/*/independent-audit.json')):
        item=read_json(path,{})
        if item:audits.append({'agent':'원격 계좌·모델 독립 검산','status':item.get('status'),'checks':[{'name':'실제 저장 결과 검산','status':item.get('status'),'detail':'원장기간 '+str(item.get('원장기간수'))+' / 지표오차 '+str(item.get('max_metric_error'))+' / 평가분할 '+str(item.get('evaluation_split'))}],'findings':[]})
    safe_status = {key: status.get(key) for key in ('status', 'candidate', 'production_started', 'official_uploads', 'no_unseen_validation_claim')}
    safe_status['primary'] = {key: primary.get(key) for key in METRICS}
    manifest = []
    for name in ('FINAL_STATUS.json', 'COMPARISON.csv', 'IMPROVEMENT_REPORT_KO.txt', 'RELEASE_VERIFICATION.json'):
        path = SOURCE / name
        if path.exists():
            manifest.append({'file': name, 'modified_at': datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(), 'bytes': path.stat().st_size})
    return {
        'updated_at': datetime.now(timezone.utc).isoformat(),
        'migration': read_json(HERE / 'migration-status.json', {}),
        'discovery': read_discovery(),
        'external_experiment': read_external_experiment(),
        'source_root': str(SOURCE), 'status': safe_status,
        'session': {'new_training_started': training.get('actual_training_started', False), 'new_official_uploads': 0, 'mode': 'research_and_offline_validation', 'auto_experiment_loop_started': service.get('supervisor_alive') is True},
        'training': training, 'remote_jobs': remote_jobs, 'service': service,
        'experiments': experiments, 'scenarios': list(dict.fromkeys(e['scenario'] for e in experiments)),
        'pipeline': {'stages': pipeline.get('stages', []), 'trace': trace},
        'audits': audits, 'events': events,
        'benchmarks': validation.get('benchmark_checks', []),
        'activity': read_json(HERE / 'activity.json', []),
        'next_experiments': workflow.get('experiments', validation.get('next_experiments', [])),
        'research': research, 'workflow': workflow, 'new_runs': new_runs,
        'warnings': [
            '현재 점수는 반복 선택에 사용한 개발 구간의 회고 결과입니다. 새 미관측 구간의 성능은 아직 확인되지 않았습니다.',
            '실험 비교의 네 시나리오는 서로 중첩하거나 짧은 기간입니다. 독립된 네 번의 검증으로 해석할 수 없습니다.',
            '독립 검토: 냉시작 11일은 77/77라운드, 10/8–9는 14/14라운드의 최종 판단이 baseline과 같습니다. 보조 예측을 계산해도 guard가 최종 배분을 덮어씁니다.',
            'LLM 호출 여부와 모델·전략 단계별 값은 저장된 추적으로만 표시합니다. 없는 값은 확인 필요로 남깁니다.',
            '기존 후보를 보존한 상태에서 규정·문헌 연구와 오프라인 검증을 진행합니다. 새 학습 및 공식 주문 제출 여부는 실행 기록에 따로 표시합니다.'
        ] + errors,
        'evidence_files': manifest,
        'refresh_seconds': 5,
    }

if __name__ == '__main__':
    print(json.dumps(state(), ensure_ascii=False, indent=2, allow_nan=False))
