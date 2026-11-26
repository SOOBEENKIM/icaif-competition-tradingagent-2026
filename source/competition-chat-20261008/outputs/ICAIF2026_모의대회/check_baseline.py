from pathlib import Path
import importlib.util,sys,json,numpy as np,torch
R=Path.cwd();O=R/'outputs/ICAIF2026_모의대회';sys.path.insert(0,str(O/'agent'))
from policy import Agent
A=Agent('diffolio_LW_RISK25');torch.set_num_threads(4)
old=Path('/Users/soobeenkim/Documents/Codex/2026-10-02/codex-thread-01a0f7fc-406d-7d13-9040/work/div_rank_risk_budget_v26_20261008')
sys.modules.pop('policy',None);sys.path.insert(0,str(old));spec=importlib.util.spec_from_file_location('preserved_policy_verification',old/'policy.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
errors=[]
for day in ['2026-09-24','2026-09-25','2026-09-29']:
 trace=json.loads((O/'accounts/complete_11_sessions/diffolio_LW_RISK25/agent_trace'/f'mock-{day}-r1.json').read_text());obs=trace['observation'];answer=A.decide(obs)
 px=np.array(obs['diffolio_lastclose']);q=np.array(obs['shares']);nav=obs['cash']+q@px;current=q*px/nav;S=A.cache[day]
 w,d=module.target('LW_RISK25',S,current,obs['diffolio_signal'],np.array(obs['diffolio_asset'])[:,:,0],0,None,nav)
 assert (w is None)==(answer['action']=='HOLD')
 error=0. if w is None else float(abs(w-np.array(list(answer['weights'].values()))).max())
 print(day,error,flush=True);assert error<=2.1e-12;errors.append(dict(day=day,maximum_weight_error=error))
p=O/'검증.json';z=json.loads(p.read_text());z['preserved_Diffolio_policy_numeric_match']=errors;p.write_text(json.dumps(z,ensure_ascii=False,indent=2)+'\n');print(json.dumps(errors))
