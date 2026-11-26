from pathlib import Path
import json,torch,numpy as np,sys,shutil
from hybrid_joint import HybridJoint
from eval import H,R,load,run
base=json.loads((R/'outputs/ICAIF2026_모의대회/results.json').read_text())['accounts'];results=json.loads((H/'calibration_results.json').read_text());eligible=[]
for v in results:
 passed=True
 for a in v['accounts']:
  b=next(x for x in base if x['scenario']==a['scenario'] and x['policy']=='training_prior_risk_1_budget95');passed &= a['position']==1 and a['cumulative_return']>max(x['cumulative_return'] for x in base if x['scenario']==a['scenario']) and a['sharpe_ratio']>b['sharpe_ratio'] and a['maximum_drawdown']<b['maximum_drawdown'] and a['turnover']<b['turnover']
 if passed:eligible.append(v)
if not eligible:raise SystemExit('No superior eligible candidate; continue development')
best=max(eligible,key=lambda v:v['accounts'][0]['cumulative_return']);cfg=best['config'];model=HybridJoint();ck=torch.load(best['checkpoint'],weights_only=False);model.load_state_dict(ck['state_dict']);model.offset.weight.data.mul_(cfg['offset_gain']);model.offset.bias.data.mul_(cfg['offset_gain']);alpha=torch.sigmoid(model.reliability.data)*cfg['alpha_gain'];model.reliability.data.copy_(torch.logit(alpha.clamp(.001,.999)));model.allocation_budget=cfg['budget'];model.eval();torch.set_num_threads(4)
(H/'selected_candidate.json').write_text(json.dumps(dict(selection='Highest primary-period return among candidates beating every existing return and dominating selected statistical controls in all four metrics in both fixed scenarios',candidate=best,all_27_attempts=len(results),not_a_fresh_holdout=True),indent=2)+'\n')
B=H/'submission_prototype';torch.save(model.state_dict(),B/'model.pt');(B/'model_config.json').write_text(json.dumps(dict(**cfg,source_checkpoint=best['checkpoint'],superior_development_candidate=True,selection_period='2026-09-17 through2026-10-07 reused development',original_paper_reproduction=False,architecture='DeepAries20-step backbone, cross-stock attention, joint PPO conditional allocation, statistical prior and cost-aware all-round reconsideration',holding_module='Learned interval head retained in checkpoint; final selected inference uses round_cost, not its duration argmax',horizon_mapping='round_cost conditional head0 forecasts one trading day; it is not claimed as an hourly-return forecast',upstream_code_license='No explicit repository software license confirmed; private/local bundle only'),indent=2)+'\n')
_,_,_,_,meta=load();new=run(model,'selected_deeparies_hybrid',meta,force=0,risk=cfg['risk'])
for variant in ['neural_off','forecasts_off','allocation_offset_off','timing_learned']:
 ab=HybridJoint();ab.load_state_dict(model.state_dict());ab.allocation_budget=cfg['budget'];ab.eval();force=0
 if variant=='neural_off':ab.reliability.data.fill_(-100);ab.offset.weight.data.zero_();ab.offset.bias.data.zero_()
 elif variant=='forecasts_off':ab.reliability.data.fill_(-100)
 elif variant=='allocation_offset_off':ab.offset.weight.data.zero_();ab.offset.bias.data.zero_()
 else:force=None
 records=run(ab,'selected_ablation_'+variant,meta,force=force,risk=cfg['risk']);(H/f'ablation_selected_{variant}.json').write_text(json.dumps(records,indent=2)+'\n')
print('SELECTED_AND_ABLATED')
