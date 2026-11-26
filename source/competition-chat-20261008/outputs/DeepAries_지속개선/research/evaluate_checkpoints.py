import torch,json,contextlib,io
from pathlib import Path
from eval import H,load,run
from hybrid_joint import HybridJoint
if __name__=='__main__':
 torch.set_num_threads(4);_,_,_,_,meta=load();results=[]
 for path in sorted((H/'fits/hybrid_20261010_risk1').glob('epoch_*.pt'),key=lambda p:int(p.stem.split('_')[-1])):
  if int(path.stem.split('_')[-1])%32:continue
  model=HybridJoint();model.load_state_dict(torch.load(path,weights_only=False)['state_dict']);model.eval();name='hybrid_joint_'+path.stem
  with contextlib.redirect_stdout(io.StringIO()):r=run(model,name,meta)
  results.append(dict(checkpoint=str(path),accounts=r));print(json.dumps(dict(checkpoint=path.name,accounts=[{k:v[k] for k in ('scenario','cumulative_return','sharpe_ratio','maximum_drawdown','turnover','position','trade_rounds')} for v in r])),flush=True)
 (H/'checkpoint_sweep.json').write_text(json.dumps(results,indent=2)+'\n')
