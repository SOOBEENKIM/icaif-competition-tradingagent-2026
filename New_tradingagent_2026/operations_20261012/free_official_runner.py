"""기존 후보의 보존된 정책을 쓰는 별도 0원 실행기. 기본은 업로드 없는 점검."""
import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

HERE=Path(__file__).resolve().parent
NEW=HERE.parent
PROJECT=NEW.parent
OLD=PROJECT/'source/competition-chat-20261008/outputs/DeepAries_동반하락_추가개선_20261011'
sys.path.insert(0,str(HERE/'python_deps'))
# 먼저 Linux 설치본을 가져와 보존된 Mac 의존성 경로의 덮어쓰기를 방지합니다.
import lightgbm
import torch
torch.set_num_threads(2)
sys.path.append(str(NEW/'.venv/lib/python3.11/site-packages'))
sys.path[:0]=[str(OLD/'runtime'),str(OLD/'runtime/agent'),str(OLD)]
import official_runner as original
import live
import llm_signal
from kit.original_client import AutomationError,write_private_json
from check_credentials import load_settings,PROFILE,PRIVATE

CANDIDATE='runtime_partial_add50_conviction_reserve2'
ROUND='official-2026-10-12-r1'

def prohibited_llm(*args,**kwargs):
    raise AutomationError('0원 운영에서는 유료 LLM 호출을 금지합니다.')

class NoPaidAgent:
    def __init__(self,agent,folder):
        self.agent=agent
        agent.source_folder=folder/'source';agent.context_folder=folder/'context'
    def __getattr__(self,name):return getattr(self.agent,name)
    def decide(self,observation):
        observation=dict(observation,llm_signal={'status':'fallback','reason':'zero_budget_deterministic_gate'})
        return self.agent.decide(observation)

def source_key():
    for line in (NEW/'.env.local').read_text().splitlines():
        if line.strip().startswith('TWELVEDATA_API_KEY='):
            key=line.split('=',1)[1].strip().strip('\"').strip("'")
            if key:return key
    raise AutomationError('기존 Twelve Data 설정에 키가 없습니다.')

def operation_identity():
    names=['free_official_runner.py','check_credentials.py']
    return hashlib.sha256(json.dumps({n:hashlib.sha256((HERE/n).read_bytes()).hexdigest() for n in names},sort_keys=True).encode()).hexdigest()

def run(upload=False,prepare_now=False):
    if upload and prepare_now:raise AutomationError('조기 준비는 업로드 없는 점검에서만 허용합니다.')
    settings=load_settings()
    mode='production' if upload else 'dry_run'
    folder=PRIVATE/'free_legacy_r1'/mode;folder.mkdir(parents=True,exist_ok=True,mode=0o700)
    lock=(PRIVATE/'free_legacy_r1/runner.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    llm_signal.classify=prohibited_llm
    certificate=json.loads((OLD/'DEPLOYMENT_CERTIFICATE.json').read_text())
    constructor=json.loads((HERE/'candidate_constructor_check.json').read_text())
    assert constructor['identity_matches_certificate']
    for name in ['replay_verified','live_adapter_parity','restart_verified','all_105_windows_verified','read_only_server_dry_run_verified']:
        if not certificate.get(name):raise AutomationError('보존 후보의 기존 인증 항목이 누락되었습니다.')
    checks=json.loads((HERE/'original_offline_tests.json').read_text())
    if checks['status']!='통과':raise AutomationError('원래 운영 검사 미통과')
    verified=json.loads((HERE/'legacy_live_numeric_tolerance_check.json').read_text())
    if verified['status']!='PASS' or verified['maximum_weight_difference']>1e-5:raise AutomationError('Linux 판단 재현 검사 미통과')
    agent=original.LiveAgent(CANDIDATE);model_identity=agent.policy.artifact_identity()
    if model_identity!=certificate['artifact_identity']:raise AutomationError('보존 후보 변경 감지')
    op_identity=operation_identity()
    if upload:
        release=json.loads((HERE/'release.json').read_text())
        if release.get('status')!='이번 라운드 승인' or release.get('round_id')!=ROUND or release.get('candidate')!=CANDIDATE or release.get('operation_identity')!=op_identity or release.get('model_identity')!=model_identity:
            raise AutomationError('이번 라운드의 검토된 운영 판정이 없습니다.')
    context=folder/'context'
    if not context.exists():shutil.copytree(OLD/'runtime/agent/context',context)
    state_path=folder/'agent_state.json'
    state=json.loads(state_path.read_text()) if state_path.exists() else {
        'policy':'deeparies_hybrid','model_identity':model_identity,'operation_identity':op_identity,
        'phase':'official','run_mode':mode,'rounds':{},'peak':1e6,'first':True,'selected_candidate':CANDIDATE}
    if state.get('operation_identity')!=op_identity or state.get('model_identity')!=model_identity or state.get('run_mode')!=mode:
        raise AutomationError('기존 운영 상태와 코드·모드가 다릅니다. 원래 상태를 보존합니다.')
    if state.get('policy_checkpoint'):agent.restore_state(state['policy_checkpoint'])
    elif state.get('rounds'):raise AutomationError('정책 복구 상태 누락')
    live.RUNTIME_IDENTITY_PROVIDER=agent.policy.artifact_identity
    def emit(value):
        safe=original.session_redact(value,[settings['CODABENCH_TOKEN'],settings['team_id'],settings['team_token']])
        print(json.dumps(safe,ensure_ascii=False),flush=True)
    budget=original.Budget(PRIVATE/'free_legacy_r1/source_budget.json',limit=120)
    feed=original.RuntimeFeed(source_key(),budget,emit,context);feed.expected_round=ROUND
    runtime=NoPaidAgent(agent,folder)
    with original.OfficialSession(profile=original.load_profile(PROFILE),token=settings['CODABENCH_TOKEN'],
        credentials=PRIVATE/'original_client_credentials.json',checkpoint=folder/'client_checkpoint.json',
        timeout=15,result_timeout=30,uploads_enabled=upload) as client:
        client.expected_round=ROUND
        client._preflight()
        schedule=client.schedule();now=client._now(schedule);row=original.current_row(schedule,now)
        if row is None or row['id']!=ROUND:raise AutomationError('지정한 오늘 첫 라운드의 열린 창이 아닙니다.')
        if client._occupied(client.round(ROUND)):raise AutomationError('이미 사용된 슬롯입니다. 추가 업로드하지 않습니다.')
        session_date=original.timestamp(row['execution_time']).astimezone(original.ZoneInfo('America/New_York')).date().isoformat()
        if not original.daily_ready(context,session_date):
            original.refresh_daily(feed,session_date,emit,original.timestamp(row['deadline']))
        result=live.run_once(client,runtime,feed,state,folder,upload=upload,
                             collection_lead_seconds=86400 if prepare_now else original.lead_seconds(row))
        safe=original.session_redact(result,[settings['CODABENCH_TOKEN'],settings['team_id'],settings['team_token'],feed.key])
        record={'checked_at_utc':dt.datetime.now(dt.timezone.utc).isoformat(),'mode':mode,'candidate':CANDIDATE,
                'operation_identity':op_identity,'model_identity':model_identity,'paid_llm_calls':0,'new_runtime_separately_reviewed':True,
                'original_1e_10_parity':False,'observed_max_weight_difference':verified['maximum_weight_difference'],
                'network_mutations':client.mutations,'result':safe}
        write_private_json(folder/'result.json',record)
        emit(record)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--upload',action='store_true');p.add_argument('--prepare-now',action='store_true');args=p.parse_args()
    try:run(args.upload,args.prepare_now)
    except AutomationError as e:
        print(json.dumps({'status':'실행 보류','reason':str(e)},ensure_ascii=False));raise SystemExit(2)
    except Exception as e:
        print(json.dumps({'status':'실행 보류','error_type':type(e).__name__,'reason':'비밀값을 출력하지 않습니다. 로컬 입력·검증 상태 확인이 필요합니다.'},ensure_ascii=False));raise SystemExit(2)
