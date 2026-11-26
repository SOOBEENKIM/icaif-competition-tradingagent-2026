import sys, json, hashlib, importlib.util
from pathlib import Path
from collections import Counter
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

root = Path('work/competition').resolve()
kit = root / 'starter-kit'
sys.path.insert(0, str(kit))
from kit.evaluation import evaluate
from kit.contracts import validate_payload

files = sorted(p for p in root.rglob('*') if p.is_file() and '.git' not in p.parts and '__pycache__' not in p.parts)
manifest = [{'path': str(p.relative_to(root)), 'bytes': len(p.read_bytes()), 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()} for p in files]
schedule = json.loads((kit / 'schedule.json').read_text())
ny, seoul = ZoneInfo('America/New_York'), ZoneInfo('Asia/Seoul')
rows = schedule['rounds']
assert len(rows) == 119 and len({r['id'] for r in rows}) == 119
deadlines = ['09:10','10:25','11:25','12:25','13:25','14:25','15:25']
day_summary = {}
previous_execution = None
for r in rows:
    times = {k:datetime.fromisoformat(r[k]).astimezone(ny) for k in ('opens_at','deadline','execution_time','close_time')}
    n=r['number']
    assert r['id'] == f"{r['phase']}-{r['day']}-r{n}"
    assert times['opens_at'] < times['deadline'] < times['execution_time'] < times['close_time']
    assert times['deadline'].strftime('%H:%M') == deadlines[n-1]
    assert times['execution_time'].strftime('%H:%M') == f'{8+n:02}:30'
    assert times['close_time'].strftime('%H:%M') == '16:00'
    assert times['execution_time'].date().isoformat() == r['day']
    assert times['execution_time'].weekday() < 5
    if previous_execution:
        assert times['opens_at'] == previous_execution + timedelta(minutes=10)
    previous_execution=times['execution_time']
    day_summary.setdefault(r['day'], {'phase':r['phase'],'rounds':[],'close_kst':times['close_time'].astimezone(seoul).isoformat()})['rounds'].append(n)
assert all(d['rounds']==list(range(1,8)) for d in day_summary.values())
metric = evaluate(json.loads((kit/'examples/evaluation.json').read_text()))
assert metric == json.loads((kit/'examples/evaluation_expected.json').read_text())
spec=importlib.util.spec_from_file_location('baseline',kit/'agents/rule_based_agent.py')
baseline=importlib.util.module_from_spec(spec); spec.loader.exec_module(baseline)
asof=datetime.fromisoformat('2026-10-08T09:09:00-04:00')
baseline.validate_round('validation','validation-2026-10-08-r1',asof)
weights=baseline.momentum_weights(baseline.read_json(kit/'examples/synthetic_prices.json'),baseline.load_universe(),asof)
assert {s for s,w in weights.items() if w}=={'AAPL','BAC','CAT','CRM','GE'}
assert sum(weights.values())==1
payload={'submission_type':'register','team_name':'Format check only','contact_email':'person0@example.org','team_members':[{'name':f'Person {i}','email':f'person{i}@example.org','institution':'Example institute'} for i in range(6)]}
validate_payload(payload,'register.json')
result={'source_commit':'ad237b074d31dca39c5c975b3e5cb61cf85a8feb','tracked_files':len(files),'starter_kit_files':len([p for p in files if p.is_relative_to(kit)]),'manifest':manifest,'schedule_counts':dict(Counter(r['phase'] for r in rows)),'days':day_summary,'metric_example':metric,'baseline_selected':sorted(s for s,w in weights.items() if w),'local_validator_accepts_six_members':True,'r1_kst':{k:datetime.fromisoformat(rows[0][k]).astimezone(seoul).isoformat() for k in ('opens_at','deadline','execution_time')},'final_deadline_kst':datetime.fromisoformat(json.loads((kit/'competition.json').read_text())['final_deadline']).astimezone(seoul).isoformat()}
Path('work/starter_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
print(json.dumps({k:v for k,v in result.items() if k!='manifest'},ensure_ascii=False,indent=2))
