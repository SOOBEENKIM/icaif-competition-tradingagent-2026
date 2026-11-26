from pathlib import Path
import sys,json,tempfile,datetime as dt,httpx
import numpy as np
ROOT=Path('outputs/DeepAries_지속개선/agent').resolve();sys.path.insert(0,str(ROOT))
from prepare_manual import ReadOnlySession,export_decision
from kit.original_client import load_profile,AutomationError
from policy import Agent,SYMBOLS
from live import account_identity
schedule=json.loads(Path('work/submission_live_schedule.json').read_text());schedule['current_time']='2026-10-08T13:02:00+00:00'
portfolio=dict(cash=1e6,positions={s:0 for s in SYMBOLS})
control={'occupied':False};requests=[]
def handler(request):
 requests.append(request.method)
 path=request.url.path
 if path.endswith('/api/my_profile/'):data={'username':'LOCAL_TEST_USER'}
 elif path.endswith('/api/competitions/99/'):data=dict(id=99,participant_status='approved',phases=[dict(id=120)])
 elif path.endswith('/api/v1/schedule'):data=schedule
 elif path.endswith('/api/v1/me/portfolio'):data=portfolio
 elif '/api/v1/me/rounds/' in path:data={'decisions':[{'selection_status':'SELECTED'}] if control['occupied'] else []}
 else:raise AssertionError(path)
 return httpx.Response(200,json=data)
report={}
with tempfile.TemporaryDirectory() as name:
 p=Path(name)
 with ReadOnlySession(profile=load_profile(ROOT/'profile99-production.json'),token='LOCAL_TEST_PLATFORM_TOKEN',checkpoint=p/'checkpoint.json',credentials=p/'creds.json',transport=httpx.MockTransport(handler)) as session:
  session.save_credentials('LOCAL_TEST_TEAM','LOCAL_TEST_TOKEN');session._preflight()
  rid='validation-2026-10-08-r1';state=dict(phase='validation',rounds={rid:dict(action='TRADE',weights={s:.02 for s in SYMBOLS},account_identity=account_identity(portfolio))})
  result=export_decision(session,state,rid,p);assert result['status']=='READY_FOR_MANUAL_UPLOAD'
  file=Path(result['file']);assert file.name=='decision.json' and file.stat().st_mode&0o777==0o600
  assert json.loads(file.read_text())['weights']==state['rounds'][rid]['weights'];report['official_schema_export']=True
  assert export_decision(session,state,rid,p)['file']==result['file'];report['immutable_reuse']=True
  def rejected(fn):
   try:fn()
   except AutomationError:return
   raise AssertionError('Expected rejection')
  control['occupied']=True;rejected(lambda:export_decision(session,state,rid,p));control['occupied']=False;report['consumed_slot_rejected']=True
  portfolio['cash']=999999;rejected(lambda:export_decision(session,state,rid,p));portfolio['cash']=1e6;report['changed_account_rejected']=True
  schedule['current_time']='2026-10-08T13:10:00+00:00';rejected(lambda:export_decision(session,state,rid,p));schedule['current_time']='2026-10-08T13:02:00+00:00';report['exclusive_deadline_rejected']=True
  state['rounds'][rid]['weights']['AAPL']=.31;rejected(lambda:export_decision(session,state,rid,p));state['rounds'][rid]['weights']['AAPL']=.02;report['overweight_rejected']=True
  state['rounds'][rid]['action']='HOLD';assert export_decision(session,state,rid,p)['status']=='HOLD_NO_UPLOAD';report['hold_no_upload']=True
  rejected(lambda:session._request('POST','https://hackathon2.deepintomlf.ai/api/submissions/'));report['post_guard_rejected']=True
report['mock_http_methods']=sorted(set(requests));report['actual_server_authenticated_calls']=0;report['real_uploads']=0
replay=0;maximum=0
for scenario in ('complete_11_sessions','15_sessions_one_round_cancelled'):
 base=Path('outputs/DeepAries_지속개선/accounts')/scenario/'selected_deeparies_hybrid'
 if not base.exists():base=Path('work/deeparies_joint_v2/mock/accounts')/scenario/'selected_deeparies_hybrid'
 agent=Agent()
 for row in json.loads((base/'ledger.json').read_text()):
  obs=json.loads((base/'agent_trace'/f"{row['round_id']}.json").read_text())['observation']
  result=agent.decide(obs);assert result['action']==row['agent']['action']
  if result['weights'] is not None:
   difference=max(abs(result['weights'][s]-row['agent']['weights'][s]) for s in SYMBOLS);assert difference<1e-10;maximum=max(maximum,difference)
  replay+=1
report.update(model_decisions_replayed=replay,max_weight_difference=maximum)
Path('outputs/DeepAries_지속개선/수동제출_로컬검증.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
