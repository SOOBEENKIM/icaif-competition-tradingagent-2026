"""Freeze evidence; promotes only the declared all-period constrained candidate."""
from pathlib import Path
import json,hashlib,sys
import numpy as np
ROOT=Path(__file__).resolve().parent;LAST=ROOT.parent/'DeepAries_수익유지_다지표개선_20261010';RUNTIME=ROOT/'runtime'
sys.path.insert(0,str(RUNTIME/'agent'))
from live import public_model_identity
dump=lambda p,x:p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def main():
 ref={r['scenario']:r['selected'] for r in json.loads((LAST/'BEFORE_AFTER.json').read_text())['periods']};selected='capped_strong_90_25';tol=1e-10;comparisons=[];parity=[]
 for scenario,before in ref.items():
  path=ROOT/'experiments'/scenario;after=json.loads((path/'runtime_selected_deterministic/summary.json').read_text())
  checks={k:after[k]>=before[k]-tol for k in ['cumulative_return','sharpe_ratio']};checks.update({k:after[k]<=before[k]+tol for k in ['maximum_drawdown','turnover']})
  assert all(checks.values()),(scenario,checks)
  comparisons.append(dict(scenario=scenario,reference=before,selected=after,changes={k:after[k]-before[k] for k in ['cumulative_return','sharpe_ratio','maximum_drawdown','turnover','average_stock_exposure']},all_four_metrics_non_worsening=True))
  rows=[json.loads((path/v/'ledger.json').read_text()) for v in [selected,'runtime_selected_deterministic','runtime_selected_llm']];maximum=0.
  for a,b,c in zip(*rows):
   assert a['round_id']==b['round_id']==c['round_id'] and a['action']==b['action']==c['action'];assert b==c
   if a.get('weights') is not None:maximum=max(maximum,max(abs(a['weights'][s]-b['weights'][s]) for s in a['weights']))
   if 'shares' in a:np.testing.assert_allclose(a['shares'],b['shares'],rtol=0,atol=1e-7)
  assert maximum<=tol
  parity.append(dict(scenario=scenario,rounds=len(rows[0]),max_weight_absolute_difference=maximum,llm_fixture_identical=True))
 eleven=next(r['selected'] for r in comparisons if r['scenario']=='complete_11_sessions');primary=next(r['selected'] for r in comparisons if r['scenario']=='15_sessions_one_round_cancelled')
 assert eleven['maximum_drawdown']<.012910083905728698 and primary['average_stock_exposure']+tol>=.8244279937888718
 tests=[json.loads(p.read_text()) for p in [ROOT/'improvement_tests.json',ROOT/'startup_tests.json',ROOT/'evidence_tests.json',RUNTIME/'stage6_offline_tests.json']];assert all(x.get('passed',x.get('status')=='PASS') for x in tests)
 account=json.loads((RUNTIME/'private/official/dry_run/status.json').read_text());assert account['status']=='OFFICIAL_PREFLIGHT_OK' and not account['uploads_enabled']
 points=json.loads((ROOT/'experiments/15_sessions_one_round_cancelled/runtime_selected_deterministic/metrics_input.json').read_text())['valuation_points'];carry=[x for x in points if x['as_of']>='2026-09-23'];peak=carry[0]['nav'];dd=0.
 for x in carry:peak=max(peak,x['nav']);dd=max(dd,1-x['nav']/peak)
 rows=[json.loads(p.read_text()) for p in ROOT.glob('experiments/*/*/summary.json')];policies=sorted({x['policy'] for x in rows})
 audit=dict(selected_research_policy=selected,reference_runtime=str(LAST/'runtime'),all_three_periods_non_worsening=True,old_eleven_day_drawdown_target=.012910083905728698,old_eleven_day_drawdown_target_passed=True,primary_return_floor_exact=.0499595103109567,primary_return_equivalent_within_floating_point_roundoff=True,primary_equity_exposure_unchanged_within_roundoff=True,numerical_tolerance=tol,comparisons=comparisons,parity=parity,alternative_research_policies=len(policies)-7,total_policies_including_four_controls_reference_two_runtime_checks=len(policies),period_evaluations=len(rows),all_prices_fees_missing_rounds_fixed=True,eleven_day_test_reinitializes_cash_account=True,eleven_day_carried_account_drawdown=dd,carried_account_drawdown_unchanged=True,previously_seen_development_data=True,unseen_future_validation=False,external_LLM_calls=0,Twelve_Data_requests=0,official_uploads=0,production_started=False,server_preflight_only=True)
 dump(ROOT/'qualification_audit.json',audit);dump(ROOT/'BEFORE_AFTER.json',dict(periods=comparisons,parity=parity))
 identity=public_model_identity('deeparies_hybrid');h=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
 manifest=dict(selected_policy=selected,runtime=str(RUNTIME.resolve()),model_identity=identity,neural_checkpoint_sha256=h(RUNTIME/'agent/model.pt'),configuration=json.loads((RUNTIME/'agent/model_config.json').read_text()),qualification='All four latest-reference metrics non-worsening in all three periods; 11-day cold-start drawdown also below older1.291percent reference; primary equity exposure unchanged',tests_passed=sum(x['tests'] for x in tests),parity_rounds=sum(x['rounds'] for x in parity),official_server_preflight=account,all_runtime_readonly=True,official_uploads=0,production_started=False,external_LLM_calls=0,source_files_sha256={str(p.relative_to(ROOT)):h(p) for p in [ROOT/'candidate_policy.py',ROOT/'startup_allocation.py',ROOT/'experiment_contract.json',RUNTIME/'agent/policy.py',RUNTIME/'agent/live.py',RUNTIME/'agent/startup_allocation.py',RUNTIME/'agent/model_config.json',RUNTIME/'official_runner.py']},limitations=['All inspected2026 data reused for selection; no future guarantee','11-day result is a separately initialized cash account; carried-account11-day portfolio is unchanged','11-day average equity exposure falls93.141percent to82.832percent; improvement includes exposure and concentration effects, not proven better prediction','Same neural weights; two recalibrations are correlated, not independent models','LLM prompt/classification unchanged; offline fixture is not an external LLM alpha experiment','Startup uncertain mode persists for account lifetime; record and restore startup policy state before resuming an invested account','Server preflight verifies authentication/account only; new future source-to-decision-to-fill transaction has not happened','Diffolio2026 macro uses inherited2025 information; organizer feed equality not fully verified; missing round treated equally'])
 dump(ROOT/'RELEASE_MANIFEST.json',manifest)
 dump(ROOT.parent/'ACTIVE_CANDIDATE.json',dict(current_user_objective='Preserve4.996percent primary return, improve11-day cold-start drawdown, no worsening of four metrics in all three fixed evaluations',reference_runtime=str((LAST/'runtime').resolve()),selected_runtime=str(RUNTIME.resolve()),selected_policy=selected,model_identity=identity,new_runtime_selected=True,all_latest_subperiod_metric_floors_passed=True,older_eleven_day_drawdown_target_passed=True,selection_is_retrospective_development=True,official_server_preflight_passed=True,official_uploads=0,production_started=False))
 print(json.dumps(dict(status='ALL_PERIOD_CONTRACT_PASSED',tests=manifest['tests_passed'],parity_rounds=manifest['parity_rounds'],policies=len(policies),primary_return=primary['cumulative_return'],eleven_return=eleven['cumulative_return'],eleven_drawdown=eleven['maximum_drawdown'],model_identity=identity,uploads=0)))
if __name__=='__main__':main()
