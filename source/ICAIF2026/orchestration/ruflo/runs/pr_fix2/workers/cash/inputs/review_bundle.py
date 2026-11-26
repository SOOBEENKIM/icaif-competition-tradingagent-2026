from common import *
import subprocess
name=sys.argv[1];assert name.isalnum() or name.replace('_','').isalnum()
run=ROOT/'orchestration/ruflo/runs'/name
if run.exists():raise RuntimeError('No duplicate reviewer starts')
b=Budget(cycle=name);b.use('workers',2);res=b.reserve_compute(1800)
files=['common.py','engine.py','models.py','driver.py','qwen.py','analysis.py','run_cycle.py','watchdog.py','independent_verify.py','review_bundle.py','implementation_contract.md','ICAIF2026_PPO_ReCAP_실험계약_v2_20261004.json']
inputs={n:str((HERE/n).relative_to(ROOT)) for n in files}
start_code={n:sha(HERE/n) for n in files if n.endswith('.py')}
tasks=[]
for ident,focus in [('cash','input/ledger/evaluation/technical selection gate/pricecarry/calendar/cutoff/accountstate/missing logs/independent arithmetic'),('policy','PPO/ReCAP/gate/ensemble/Qwen/errors/trainingchronology/budgets/source identity/deadlines')]:
 tasks.append({'id':ident,'role':'reviewer','description':'Independent technical STATIC pre-execution review of '+focus+'. Check runnable consistency, actualcontract and blockers. Prior reviewerrequested technical flaggate, exactforwardcalendar reservation/finalforwardfloor, strict generationerror fallback, workerstarts reservation/timeout900, forcedKILL,15actualcalendar dates anddigest distinctions. Check current code addresses these. Do not demand purged-validationfolds not required by suppliedcontract (fixed-step RL has no checkpointselection). Source-only review, no claim data/checkpoint executions. Approve technically valid code; do not reject because performance unknown. Return precise blockers if actual.','inputs':inputs,'depends_on':[],'timeout_seconds':900})
spec=HERE/('bundle_'+name+'.json');dump(spec,{'id':name,'reasons':['independent_review'],'max_workers':2,'max_elapsed_seconds':1800,'uses_stress_for_tuning':False,'tasks':tasks})
env=dict(os.environ);env['PATH']='/Applications/ChatGPT.app/Contents/Resources/codex-cli/CodexCLI.app/Contents/MacOS:'+env.get('PATH','')
with (HERE/(name+'_runner.log')).open('w') as log:
 rc=subprocess.call([sys.executable,str(ROOT/'scripts/research_orchestrate.py'),'run','--spec',str(spec),'--memory-gib','24'],stdout=log,stderr=log,env=env)
actual=sum(json.loads(p.read_text())['elapsed_seconds'] for p in run.glob('workers/*/execution.json'))
# Conservatively failed starts retain their 900-second allowance.
completed=len(list(run.glob('workers/*/execution.json')));actual+=(2-completed)*900
b.settle_compute((time.monotonic()-actual,res[1]))
responses=[json.loads(p.read_text()) for p in run.glob('workers/*/response.json')]
bound=True
for w in run.glob('workers/*'):
 try:
  reply=json.loads((w/'response.json').read_text());packet=json.loads((w/'packet_manifest.json').read_text());execution=json.loads((w/'execution.json').read_text())
  bound &= reply['reviewed_artifact_digest']==packet['input_digest']==execution['input_digest']
  bound &= all(sha(w/'inputs'/n)==h for n,h in start_code.items())
 except (OSError,KeyError):bound=False
passed=bound and rc==0 and len(responses)==2 and all(x['status']=='completed' and x['decision']=='approve' for x in responses) and all(sha(HERE/n)==h for n,h in start_code.items())
record={'status':'APPROVED' if passed else 'REJECTED','bundle':name,'responses':responses,'code':start_code,'review_bound_to_exact_immutable_input':bound,'scope':'independent static source review; not performance qualification or raw-data replay','actual_attempts':2}
dump(HERE/(name+'_review.json'),record)
if passed:dump(HERE/'code_review_approved.json',record)
print(json.dumps({'bundle':name,'status':record['status'],'conservative_compute_seconds':actual}),flush=True)
sys.exit(0 if passed else 1)
