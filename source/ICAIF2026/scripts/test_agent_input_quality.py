"""Bounded synthetic validation tests; no market strategy or performance runs."""
import argparse,copy,json,sys,tempfile,subprocess,hashlib
from datetime import datetime,timedelta,timezone
from pathlib import Path
from prepare_agent_inputs import validate_agent_input,validate_weights,strict_json,InputError,POLICIES

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 root=Path(__file__).resolve().parents[1];universe=json.loads((root/'vendor/starter-kit/universe.json').read_text())['sectors'];symbols=sorted(s for v in universe.values() for s in v)
 start=datetime(2025,10,1,9,tzinfo=timezone.utc);grid=[(start+timedelta(hours=i)).isoformat() for i in range(6)]
 # These times are invented fixture declarations; never mapped from raw labels.
 cutoff=(start+timedelta(hours=5,minutes=2)).isoformat()
 base={'observations':{s:[{'timestamp':t,'available_at':(datetime.fromisoformat(t)+timedelta(seconds=30)).isoformat(),'close':100.+i} for i,t in enumerate(grid)] for s in symbols}}
 policy={k:{'confirmed':True,'value':'synthetic fixture only','evidence':'invented test data, not organizer evidence'} for k in POLICIES};results=[]
 def validate(x,pol=policy,gr=grid,cut=cutoff,age=300):return validate_agent_input(x,symbols,cut,pol,gr,age)
 def check(name,condition):
  results.append({'test':name,'passed':bool(condition)});assert condition,name
 def codes(result):return {e['code'] for e in result['errors']}
 healthy=validate(base);check('complete 30-symbol synthetic contract ready',healthy['status']=='READY_FOR_DECLARED_INPUT_CONTRACT')
 shuffled=copy.deepcopy(base)
 for rows in shuffled['observations'].values():rows.reverse()
 check('unsorted input normalized deterministically',validate(shuffled)['eligible_observations']==healthy['eligible_observations'])
 future=copy.deepcopy(base);future['observations']['AAPL'].append({'timestamp':(start+timedelta(hours=6)).isoformat(),'available_at':(start+timedelta(hours=6,seconds=30)).isoformat(),'close':99999.})
 check('future records do not change selected earlier observations',validate(future)['eligible_observations']==healthy['eligible_observations'])
 future['observations']['AAPL'][-1]['close']=.0001
 check('future value perturbation leaves earlier selection unchanged',validate(future)['eligible_observations']==healthy['eligible_observations'])
 cases=[('missing symbol','MISSING_SYMBOL',lambda x:x['observations'].pop('AAPL')),('short history','INSUFFICIENT_HISTORY',lambda x:x['observations']['AAPL'].pop()),('history gap despite six rows','EXPECTED_HISTORY_GAP_OR_MISMATCH',lambda x:x['observations']['AAPL'][0].update(timestamp=(start-timedelta(hours=1)).isoformat(),available_at=(start-timedelta(hours=1)+timedelta(seconds=30)).isoformat())),('duplicate market instant','DUPLICATE_MARKET_TIMESTAMP',lambda x:x['observations']['AAPL'].append(x['observations']['AAPL'][0].copy())),('unknown ticker','UNKNOWN_SYMBOL',lambda x:x['observations'].update(UNKNOWN=[])),('naive timestamp','TIMEZONE_REQUIRED',lambda x:x['observations']['AAPL'][0].update(timestamp='2025-10-01T09:00:00')),('availability before completion','AVAILABILITY_BEFORE_COMPLETION',lambda x:x['observations']['AAPL'][0].update(available_at=(start-timedelta(seconds=1)).isoformat())),('delayed latest observation','INSUFFICIENT_HISTORY',lambda x:x['observations']['AAPL'][-1].update(available_at=(start+timedelta(hours=6)).isoformat())),('numeric string close','INVALID_CLOSE',lambda x:x['observations']['AAPL'][0].update(close='100')),('bool close','INVALID_CLOSE',lambda x:x['observations']['AAPL'][0].update(close=True)),('negative close','INVALID_CLOSE',lambda x:x['observations']['AAPL'][0].update(close=-1)),('nonfinite close','INVALID_CLOSE',lambda x:x['observations']['AAPL'][0].update(close=float('inf'))),('malformed future row also rejected','INVALID_CLOSE',lambda x:x['observations']['AAPL'].append({'timestamp':(start+timedelta(hours=6)).isoformat(),'available_at':(start+timedelta(hours=6)).isoformat(),'close':0}))]
 for name,code,mutate in cases:
  x=copy.deepcopy(base);mutate(x);r=validate(x);check(name,code in codes(r) and r['eligible_observations'] is None and r['action']=='DO_NOT_CALL_AGENT')
 check('stale history blocked','STALE_HISTORY' in codes(validate(base,cut=(start+timedelta(hours=6)).isoformat())))
 check('cutoff timezone required','TIMEZONE_REQUIRED' in codes(validate(base,cut='2025-10-01T14:02:00')))
 check('unconfirmed price policy blocks otherwise healthy fixture','UNCONFIRMED_PRICE_CONVENTION' in codes(validate(base,pol={k:v for k,v in policy.items() if k!='price_convention'})))
 check('no implicit expected grid','EXPECTED_COMPLETED_GRID_REQUIRED' in codes(validate(base,gr=None)))
 check('no implicit freshness threshold','EXPLICIT_FRESHNESS_THRESHOLD_REQUIRED' in codes(validate(base,age=None)))
 check('future expected grid blocked','INVALID_EXPECTED_GRID' in codes(validate(base,gr=grid+[(start+timedelta(hours=6)).isoformat()])))
 for name,text in [('duplicate JSON keys','{"observations":{},"observations":{}}'),('NaN literal','{"observations":{"AAPL":[{"close":NaN}]}}')]:
  try:strict_json(text);rejected=False
  except InputError:rejected=True
  check(name,rejected)
 check('complete zero weight fixture format valid',not validate_weights(dict.fromkeys(symbols,0.),symbols))
 x=dict.fromkeys(symbols,0.);x['AAPL']=.31;check('weight cap rejected',validate_weights(x,symbols)==['INVALID_WEIGHT'])
 x=dict.fromkeys(symbols,.1);check('sum above one rejected',validate_weights(x,symbols)==['TOTAL_WEIGHT_EXCEEDS_ONE'])
 x=dict.fromkeys(symbols,0.);x.pop('AAPL');check('weight universe rejected',validate_weights(x,symbols)==['WEIGHT_UNIVERSE_MISMATCH'])
 x=dict.fromkeys(symbols,0.);x['AAPL']=True;check('bool weight rejected',validate_weights(x,symbols)==['INVALID_WEIGHT'])
 with tempfile.TemporaryDirectory(prefix='icaif-input-contract-') as td:
  d=Path(td)
  for n,v in [('input.json',base),('grid.json',grid),('policy.json',{})]:(d/n).write_text(json.dumps(v))
  cmd=[sys.executable,str(root/'scripts/prepare_agent_inputs.py'),'validate','--input',str(d/'input.json'),'--policy',str(d/'policy.json'),'--expected-grid',str(d/'grid.json'),'--cutoff',cutoff,'--max-age-seconds','300','--output',str(d/'result.json')]
  proc=subprocess.run(cmd,capture_output=True,text=True);r=json.loads((d/'result.json').read_text())
  check('CLI blocked input exit code 2 and no usable observations',proc.returncode==2 and r['eligible_observations'] is None)
 summary={'context':'synthetic unit/CLI quality validation only; no raw timestamp policy scenario, strategy, or performance experiment','python':sys.version,'executable':sys.executable,'test_count':len(results),'passed':sum(t['passed'] for t in results),'tests':results,'no_decision_generated':True,'code_sha256':hashlib.sha256((root/'scripts/prepare_agent_inputs.py').read_bytes()).hexdigest()}
 with a.output.open('x') as f:json.dump(summary,f,indent=2,ensure_ascii=False)
 print(json.dumps({'tests':len(results),'passed':summary['passed'],'market_strategy_runs':0}))
if __name__=='__main__':main()
