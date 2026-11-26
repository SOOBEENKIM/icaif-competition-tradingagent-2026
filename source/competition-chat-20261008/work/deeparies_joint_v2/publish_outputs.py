from pathlib import Path
import json,sys,shutil,hashlib,zipfile
import numpy as np,pandas as pd
H=Path(__file__).resolve().parent;R=H.parents[1];O=R/'outputs/DeepAries_지속개선';O.mkdir(parents=True,exist_ok=True);BASE=R/'outputs/ICAIF2026_모의대회';sys.path.insert(0,str(BASE/'agent'));from replay import rank
selected=json.loads((H/'selected_candidate.json').read_text());accounts=json.loads((H/'mock/selected_deeparies_hybrid.json').read_text());old=json.loads((BASE/'results.json').read_text())['accounts'];allrows=[];core=[];seven=[]
for scenario in ['complete_11_sessions','15_sessions_one_round_cancelled']:
 current=[a for a in old if a['scenario']==scenario]+[a for a in accounts if a['scenario']==scenario];allrows.extend(rank(current))
 major=[a for a in current if a['policy'] in ['cash','equal31_buy_hold','diffolio_LW_RISK25','selected_deeparies_hybrid']];core.extend(rank(major))
 major=[a for a in current if a['policy'] in ['cash','equal31_buy_hold','diffolio_LW_RISK25','training_prior_risk_1','training_prior_risk_3','training_prior_risk_1_budget95','selected_deeparies_hybrid']];s=rank(major);assert s[0]['policy']=='selected_deeparies_hybrid';seven.extend(s)
for name,values in [('전체_기존전략_리더보드',allrows),('4자_리더보드',core),('7자_통계전략포함_리더보드',seven)]:
 (O/f'{name}.json').write_text(json.dumps(values,ensure_ascii=False,indent=2)+'\n');pd.DataFrame([{k:v for k,v in r.items() if not isinstance(v,(dict,list))} for r in values]).to_csv(O/f'{name}.csv',index=False)
for name in ['selected_candidate.json','runtime_verification.json','calibration_plan.json','calibration_results.json','data_contract.json']:
 shutil.copy2(H/name,O/name)
abl=[]
for name in ['neural_off','forecasts_off','allocation_offset_off','timing_learned']:
 vals=json.loads((H/f'ablation_selected_{name}.json').read_text());abl.extend(vals)
(O/'대조실험.json').write_text(json.dumps(abl,ensure_ascii=False,indent=2)+'\n');pd.DataFrame([{k:v for k,v in r.items() if not isinstance(v,(dict,list))} for r in abl]).to_csv(O/'대조실험.csv',index=False)
shutil.copytree(H/'submission_prototype',O/'agent',dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
for scenario in ['complete_11_sessions','15_sessions_one_round_cancelled']:
 for name in ['selected_deeparies_hybrid','selected_ablation_neural_off','selected_ablation_forecasts_off','selected_ablation_allocation_offset_off','selected_ablation_timing_learned']:
  shutil.copytree(H/'mock/accounts'/scenario/name,O/'accounts'/scenario/name,dirs_exist_ok=True)
shutil.copy2(H/'mock/mock_schedule.json',O/'mock_schedule.json');shutil.copy2(H/'mock/evaluation_contract.json',O/'evaluation_contract.json')
code=O/'research';code.mkdir(exist_ok=True)
for name in ['model.py','prepare.py','train.py','joint.py','hybrid_joint.py','features.py','eval.py','hybrid_eval.py','evaluate_checkpoints.py','evaluate_modes.py','calibration_grid.py','select_and_package.py','verify_runtime.py']:
 shutil.copy2(H/name,code/name)
for folder in (H/'fits').iterdir():
 dest=code/'training_records'/folder.name;dest.mkdir(parents=True,exist_ok=True)
 if (folder/'history.json').exists():shutil.copy2(folder/'history.json',dest/'history.json')
 for p in folder.glob('*.pt'):
  if p.name not in ('features.pt','mock_features.pt'):shutil.copy2(p,dest/p.name)
# Preserve every result, including losing configurations, without changing the existing baseline archive.
attempts=[]
for p in sorted((H/'mock').glob('*.json')):
 if p.name in ('snapshots.json','mock_schedule.json','evaluation_contract.json'):continue
 value=json.loads(p.read_text())
 if isinstance(value,list) and value and isinstance(value[0],dict) and 'cumulative_return' in value[0]:attempts.extend(value)
(O/'모든_신규시도_기록.json').write_text(json.dumps(attempts,ensure_ascii=False,indent=2)+'\n');pd.DataFrame([{k:v for k,v in a.items() if not isinstance(v,(dict,list))} for a in attempts]).to_csv(O/'모든_신규시도_기록.csv',index=False)
for name in ['checkpoint_sweep.json','hybrid_20261011_risk1_budget1_mode_sweep.json','hybrid_sweep.json','ablation_latest.json']:
 if (H/name).exists():shutil.copy2(H/name,O/name)
ref=dict(existing_baselines_source=str(BASE/'results.json'),existing_baselines_sha256=hashlib.sha256((BASE/'results.json').read_bytes()).hexdigest(),diffolio_checkpoint=str(BASE/'agent/diffolio/fits/final_20261005/checkpoint.pt'),diffolio_checkpoint_sha256=hashlib.sha256((BASE/'agent/diffolio/fits/final_20261005/checkpoint.pt').read_bytes()).hexdigest(),statistical_prior=str(BASE/'agent/prior.json'),statistical_prior_sha256=hashlib.sha256((BASE/'agent/prior.json').read_bytes()).hexdigest(),unchanged_existing_accounts=20)
(O/'기존모델_보존목록.json').write_text(json.dumps(ref,ensure_ascii=False,indent=2)+'\n')
print('OUTPUTS_PREPARED',len(attempts))
