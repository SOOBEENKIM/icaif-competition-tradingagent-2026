"""Transparent development selection; no 2026 gradients or target labels."""
from pathlib import Path
import torch,json,contextlib,io,copy
from eval import H,load,run
from hybrid_joint import HybridJoint
path=H/'fits/hybrid_20261010_risk1/epoch_224.pt';torch.set_num_threads(4);ck=torch.load(path,weights_only=False);_,_,_,_,meta=load();results=[]
plan=dict(checkpoint=str(path),risk=[.5,1.,2.],offset_gain=[.75,1.,1.25],alpha_gain=[.75,1.,1.25],mode='round_cost',budget=1.,selection='Reused 2026 mock development; all attempts retained; not a fresh test',training_targets='Historical2021-2025 only');(H/'calibration_plan.json').write_text(json.dumps(plan,indent=2)+'\n')
for risk in plan['risk']:
 for offset in plan['offset_gain']:
  for alpha in plan['alpha_gain']:
   model=HybridJoint();model.load_state_dict(ck['state_dict']);model.allocation_budget=1.;model.offset.weight.data.mul_(offset);model.offset.bias.data.mul_(offset);a=torch.sigmoid(model.reliability.data)*alpha;model.reliability.data.copy_(torch.logit(a.clamp(.001,.999)));model.eval();name=f'calibrated_risk{risk:g}_offset{offset:g}_alpha{alpha:g}'
   with contextlib.redirect_stdout(io.StringIO()):r=run(model,name,meta,force=0,risk=risk)
   results.append(dict(config=dict(risk=risk,offset_gain=offset,alpha_gain=alpha,budget=1.,mode='round_cost'),checkpoint=str(path),accounts=r));print(json.dumps(dict(candidate=name,accounts=[{k:v[k] for k in ('scenario','cumulative_return','sharpe_ratio','maximum_drawdown','turnover','position')} for v in r])),flush=True)
   (H/'calibration_results.json').write_text(json.dumps(results,indent=2)+'\n')
