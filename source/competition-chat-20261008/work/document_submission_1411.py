from pathlib import Path
import sys,json,hashlib
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
B=ROOT/'outputs/DeepAries_지속개선'
A=B/'agent'
sys.path.insert(0,str(A))
from policy import Agent
from joint_model import HD
from base_optimizer import SYMBOLS
trace=json.loads((A/'manual_private/validation/rounds/validation-2026-10-08-r1/trace.json').read_text())
o=trace['observation']; recorded=trace['answer']
agent=Agent(); m=agent.model
torch.set_num_threads(4)
arrays={}
def keep(k,v):
 arrays[k]=v.detach().cpu().numpy() if isinstance(v,torch.Tensor) else np.asarray(v)
 return v
with torch.inference_mode():
 x=keep('daily_X',torch.tensor(o['deep_X'],dtype=torch.float32)[None])
 meta=keep('metadata',torch.tensor(o['joint_metadata'],dtype=torch.float32)[None])
 extra=keep('intraday',torch.tensor(o['hourly_intraday'],dtype=torch.float32)[None])
 stock_x=keep('stock_X',x[:,:30].reshape(30,20,6))
 core=keep('itransformer_projected',m.encoder.core.model(stock_x,None,None,None))
 temporal=keep('temporal_attention',m.encoder.core.Temporal(core))
 shared=keep('shared_representation',m.encoder.core.shared_rep(temporal).reshape(1,30,128))
 pre=keep('stock_embedding_before_cross',shared+m.encoder.asset_id(torch.arange(30))[None]+m.encoder.metadata(meta))
 cross,_=m.encoder.cross(pre,pre,pre,need_weights=False)
 keep('cross_attention',cross)
 z=keep('stock_embedding',m.encoder.norm(pre+cross))
 pred=keep('forecast',m.encoder.forecast(z)+m.encoder.prior[None])
 f=keep('joint_feature',torch.zeros(1,31,147));f[:,:30,:128]=z;f[:,:30,128:131]=pred;f[:,:30,131:141]=meta;f[:,:,141:]=extra
 px=np.array(o['known_prices']);q=np.array(o['shares']);cash=float(o['cash']);nav=cash+px@q;current=q*px/nav
 st=keep('state',torch.tensor(np.column_stack([np.r_[current,cash/nav],np.full(31,cash/nav),np.full(31,1-nav/max(1e6,nav)),np.full(31,np.log(nav/1e6))]),dtype=torch.float32)[None])
 local=keep('local',m.local(torch.cat([f,st],-1)))
 context=keep('global_context',torch.stack([st[:,30,0],st[:,0,2],f[:,0,-1]],-1))
 global_z=keep('global_representation',m.pooled(torch.cat([local.mean(1),context],-1)))
 logits=keep('duration_logits',m.duration(global_z));values=keep('value',m.value(global_z));a=torch.zeros(1,dtype=torch.long)
 alpha=float(torch.sigmoid(m.reliability[0]));stat=keep('statistical_daily_term',m.statistical_prior[None]/20)
 forecast_term=keep('forecast_residual_term',alpha*(pred[:,:,0]-m.encoder.prior[None,:,0]))
 offset_term=keep('allocation_offset_term',.002*torch.tanh(m.offset(local[:,:30]+m.condition(a)[:,None]).squeeze(-1)))
 _,_,mu,sd=m.heads(f,st,a);keep('allocation_mu',mu);keep('ppo_sd',sd);cov=keep('allocation_covariance',m.statistical_cov.numpy()/20)
 answer=agent.decide(o)
weights=np.array([answer['weights'][s] for s in SYMBOLS]);keep('final_weights',weights)
assert answer['action']==recorded['action']
assert answer['weights']==recorded['weights']
assert np.array_equal(mu[0].numpy(),np.array(recorded['detail']['predicted_returns'],np.float32))
total=sum(p.numel() for p in m.parameters())
unused_prefixes=['encoder.core.horizon_head.','encoder.core.portfolio_head.','encoder.core.layer_','encoder.core.model.Temporal.','encoder.core.model.projection.']
unused=sum(p.numel() for n,p in m.named_parameters() if any(n.startswith(v) for v in unused_prefixes))
groups={}
for n,p in m.named_parameters():
 key='.'.join(n.split('.')[:3]) if n.startswith('encoder.core.') else '.'.join(n.split('.')[:2]) if n.startswith('encoder.') else n.split('.')[0]
 groups[key]=groups.get(key,0)+p.numel()
summary={k:dict(shape=list(v.shape),min=float(v.min()),max=float(v.max()),mean=float(v.mean()),std=float(v.std())) for k,v in arrays.items()}
facts=dict(description='Offline deterministic intermediate replay of saved submission 1411 input. No training, HTTP requests, uploads or credentials read.',model_sha256=hashlib.sha256((A/'model.pt').read_bytes()).hexdigest(),config_sha256=hashlib.sha256((A/'model_config.json').read_bytes()).hexdigest(),decision_sha256=hashlib.sha256((A/'manual_private/validation/rounds/validation-2026-10-08-r1/decision.json').read_bytes()).hexdigest(),total_parameters=total,unused_original_modules_parameters=unused,used_path_parameters=total-unused,parameter_groups=groups,tensors=summary,replay_exact_weights_match=True,replay_exact_mu_match=True,duration_logits=logits[0].tolist(),duration_probabilities=torch.softmax(logits,dim=-1)[0].tolist(),value_heads=values[0].tolist(),neural_alpha=alpha,utility=dict(return_term=float(mu[0].numpy().astype(float)@weights),risk_penalty=float(.5*.5*weights@cov@weights),fee_proxy=float(.001*np.abs(weights-current).sum()),net_gain=answer['detail']['net_utility_gain']),per_symbol=[dict(symbol=s,input_price=float(px[i]),forecast_1=float(pred[0,i,0]),forecast_5=float(pred[0,i,1]),forecast_20=float(pred[0,i,2]),learned_prior_1=float(m.encoder.prior[i,0]),statistical_daily_term=float(stat[0,i]),forecast_residual_term=float(forecast_term[0,i]),allocation_offset_term=float(offset_term[0,i]),mu=float(mu[0,i]),sd=float(sd[0,i]),weight=float(weights[i])) for i,s in enumerate(SYMBOLS)],answer=answer)
np.savez_compressed(B/'제출1411_중간출력검증.npz',**arrays)
(B/'제출1411_중간출력검증.json').write_text(json.dumps(facts,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({k:v for k,v in facts.items() if k not in ['per_symbol','answer']},ensure_ascii=False,indent=2))
print('NVDA/LLY decomposition',json.dumps([v for v in facts['per_symbol'] if v['symbol'] in ['NVDA','LLY']],ensure_ascii=False))
