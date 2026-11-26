import argparse,json,torch,contextlib,io
from eval import load,run,H
from hybrid_joint import HybridJoint
p=argparse.ArgumentParser();p.add_argument('checkpoint');args=p.parse_args();torch.set_num_threads(4);_,_,_,_,meta=load();records=[]
for variant in ['full','neural_off','timing_1round','timing_1day','timing_5days','timing_20days']:
 ck=torch.load(args.checkpoint,weights_only=False);model=HybridJoint();model.load_state_dict(ck['state_dict']);model.allocation_budget=ck.get('budget',.95);model.eval();force=0 if ck.get('round_cost') else None
 if variant=='neural_off':model.reliability.data.fill_(-100);model.offset.weight.data.zero_();model.offset.bias.data.zero_()
 elif variant.startswith('timing_'):force={'timing_1round':0,'timing_1day':1,'timing_5days':2,'timing_20days':3}[variant]
 with contextlib.redirect_stdout(io.StringIO()):r=run(model,'ablation_'+variant+'_'+__import__('pathlib').Path(args.checkpoint).stem,meta,force=force)
 records.append(dict(variant=variant,accounts=r));print(json.dumps(dict(variant=variant,accounts=[{k:v[k] for k in ('scenario','cumulative_return','sharpe_ratio','maximum_drawdown','turnover','position')} for v in r])),flush=True)
(H/'ablation_latest.json').write_text(json.dumps(records,indent=2)+'\n')
