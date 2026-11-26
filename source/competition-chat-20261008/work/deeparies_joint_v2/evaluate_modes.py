import argparse,torch,json,contextlib,io
from pathlib import Path
from eval import H,load,run
from hybrid_joint import HybridJoint
p=argparse.ArgumentParser();p.add_argument('folder');args=p.parse_args();torch.set_num_threads(4);_,_,_,_,meta=load();results=[]
for path in sorted(Path(args.folder).glob('epoch_*.pt'),key=lambda p:int(p.stem.split('_')[-1])):
 if int(path.stem.split('_')[-1])%32:continue
 ck=torch.load(path,weights_only=False);model=HybridJoint();model.load_state_dict(ck['state_dict']);model.allocation_budget=ck.get('budget',.95);model.eval()
 for mode,force in [('learned',None),('round_cost',0)]:
  name=Path(args.folder).name+'_'+path.stem+'_'+mode
  with contextlib.redirect_stdout(io.StringIO()):r=run(model,name,meta,force=force)
  results.append(dict(checkpoint=str(path),mode=mode,accounts=r));print(json.dumps(dict(checkpoint=path.name,mode=mode,accounts=[{k:v[k] for k in ('scenario','cumulative_return','sharpe_ratio','maximum_drawdown','turnover','position','trade_rounds')} for v in r])),flush=True)
(H/(Path(args.folder).name+'_mode_sweep.json')).write_text(json.dumps(results,indent=2)+'\n')
