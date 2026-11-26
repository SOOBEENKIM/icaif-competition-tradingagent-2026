"""STABLE-borrowed OHLCV joint conditional diffusion; not official reproduction."""
from common import *
import numpy as np
import torch
from torch import nn
from scipy.optimize import minimize
import engine
torch.set_num_threads(2)
STEPS=100;SAMPLE_STEPS=20;SAMPLES=64
AB=torch.cumprod(1-torch.linspace(.0001,.1,STEPS),0)
class JointDenoiser(nn.Module):
 def __init__(self):
  super().__init__()
  self.shared=nn.Sequential(nn.Linear(60+3+2,96),nn.SiLU(),nn.Linear(96,96),nn.SiLU(),nn.Linear(96,60))
  self.full=nn.Sequential(nn.Linear(60+300+3+2,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,60))
  self.gate=nn.Sequential(nn.Linear(303,60),nn.Sigmoid())
 def forward(self,x,t,c):
  ts=torch.stack([t.float()/99,torch.sin(t.float()/99*np.pi)],-1)
  shared=self.shared(torch.cat([x,c[:,-3:],ts],-1))
  full=self.full(torch.cat([x,c,ts],-1));gate=self.gate(c)
  return shared+gate*(full-shared)

def features(data,j):
 raw,valid,last,market=engine._build(data.r,data.daily[j:j+1])
 if not valid[0]:raise ValueError('Invalid completed 140-bar input')
 return np.r_[raw[0],market[0]]

def labels(data,j):
 """Two joint targets: daily open to next daily open / same-day final close."""
 if j+1>=len(data.daily):return None
 i=int(data.daily[j]);ni=int(data.daily[j+1]);end=ni-1
 p=data.r.values[i,:,0];pn=data.r.values[ni,:,0];pc=data.r.values[end,:,3]
 if not np.isfinite(np.r_[p,pn,pc]).all() or (np.r_[p,pn,pc]<=0).any():return None
 return np.r_[np.log(pn/p),np.log(pc/p)]

def prepare(data):
 rows=[]
 for j in np.flatnonzero(data.valid & (data.days<='2023-12-31')):
  y=labels(data,int(j))
  if y is None:continue
  rows.append((int(j),features(data,int(j)),y,str(data.days[j+1])))
 train=[x for x in rows if '2021-01-01'<=str(data.days[x[0]])<='2022-12-31' and x[3]<='2022-12-31']
 val=[x for x in rows if '2023-01-01'<=str(data.days[x[0]])<='2023-12-31' and x[3]<='2023-12-31']
 assert len(train)>300 and len(val)>200
 cx=np.array([x[1] for x in train]);yy=np.array([x[2] for x in train]);cm=cx.mean(0);cs=cx.std(0);cs[cs<1e-8]=1
 ym=yy.mean(0);ys=yy.std(0);ys[ys<1e-5]=1e-5
 def norm(group):
  return np.clip((np.array([x[1] for x in group])-cm)/cs,-10,10).astype('float32'),((np.array([x[2] for x in group])-ym)/ys).astype('float32')
 tc,ty=norm(train);vc,vy=norm(val)
 np.savez_compressed(HERE/'prepared_diffusion.npz',train_c=tc,train_y=ty,val_c=vc,val_y=vy,cm=cm,cs=cs,ym=ym,ys=ys,train_j=[x[0] for x in train],val_j=[x[0] for x in val])
 audit={'train_rows':len(train),'validation_rows':len(val),'train_last_origin':str(data.days[train[-1][0]]),'train_last_label_date':train[-1][3],'validation_last_label_date':val[-1][3],'normalizer_fit':'2021-2022 training only','input_shape':[303],'input_source':'300 stock summaries +3 market summaries derived from 140 completed OHLCV bars','output_shape':[64,2,30],'labels':'joint daily-open→next-daily-open and daily-open→same-day-close log returns; final-day horizon selected by registered calendar, no outcome selection','purged_boundary_labels':True,'no_2024_2025_normalization_fit':True}
 dump(HERE/'label_audit.json',audit);return audit

def fit(seed,budget):
 folder=HERE/f'models/D0_{seed}';assert not folder.exists(),'Preserve unfinished/completed fit, no replay'
 budget.use('fits');folder.mkdir(parents=True)
 torch.manual_seed(seed);z=np.load(HERE/'prepared_diffusion.npz');model=JointDenoiser();opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
 c=torch.tensor(z['train_c']);y=torch.tensor(z['train_y']);vc=torch.tensor(z['val_c']);vy=torch.tensor(z['val_y'])
 vg=torch.Generator().manual_seed(177);vt=torch.randint(0,STEPS,(len(vc),),generator=vg);ve=torch.randn(vy.shape,generator=vg);va=AB[vt,None];vn=va.sqrt()*vy+(1-va).sqrt()*ve
 best=float('inf');stale=0;start=time.monotonic();history=[];updates=0
 try:
  for step in range(1,6001):
   budget.sync();assert time.monotonic()-start<2700,'FIT_TIME_LIMIT'
   idx=torch.randint(0,len(c),(64,));t=torch.randint(0,STEPS,(64,));noise=torch.randn(64,60);a=AB[t,None]
   pred=model(a.sqrt()*y[idx]+(1-a).sqrt()*noise,t,c[idx]);loss=((pred-noise)**2).mean();assert torch.isfinite(loss)
   opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);opt.step();updates+=1
   if step%250==0:
    with torch.no_grad():vl=float(((model(vn,vt,vc)-ve)**2).mean())
    history.append({'step':step,'train_loss':float(loss),'validation_fixed_noise_MSE':vl});print('FIT',seed,step,round(vl,6),flush=True)
    if vl<best-1e-5:best=vl;stale=0;torch.save({'state':model.state_dict(),'step':step,'seed':seed},folder/'diffusion.pt')
    else:stale+=1
    if stale>=6:break
  meta={'seed':seed,'actual_optimizer_updates':updates,'training_minibatch_forwards':updates,'training_sample_presentations':updates*64,'validation_forwards':len(history),'best_validation_loss':best,'selected_step':torch.load(folder/'diffusion.pt',weights_only=True)['step'],'stopped':'patience_6' if stale>=6 else 'max_6000_updates','elapsed_seconds':time.monotonic()-start,'checkpoint_sha256':sha(folder/'diffusion.pt'),'code_sha256':sha(__file__),'normalizer_sha256':sha(HERE/'prepared_diffusion.npz'),'device':'cpu','train_label_cutoff':'2022-12-31','checkpoint_selection':'minimum fixed-noise validation MSE 2023, no financial outcome','fit_attempt':True}
  dump(folder/'metadata.json',meta);dump(folder/'loss_history.json',history);return meta
 except BaseException as e:dump(folder/'failure.json',{'error':repr(e),'elapsed_seconds':time.monotonic()-start,'updates':updates});raise

class Predictor:
 def __init__(self,data,seed,budget,version='D0'):
  self.data=data;self.seed=seed;self.budget=budget;self.version=version
  self.folder=HERE/f'models/{version}_{seed}';self.meta=read(self.folder/'metadata.json');assert sha(self.folder/'diffusion.pt')==self.meta['checkpoint_sha256']
  self.model=JointDenoiser();self.model.load_state_dict(torch.load(self.folder/'diffusion.pt',weights_only=True)['state']);self.model.eval()
  z=np.load(HERE/'prepared_diffusion.npz');self.cm=z['cm'];self.cs=z['cs'];self.ym=z['ym'];self.ys=z['ys'];self.denoising_calls=0;self.generated_samples=0
 def predict(self,j,cache=True):
  path=HERE/f'prediction_cache/{self.version}_{self.seed}/{str(self.data.days[j])}.npz'
  key={'data_sha256':read(HERE/'ICAIF2026_PPO_ReCAP_실험계약_v2_20261004.json')['source_sha256'],'checkpoint':self.meta['checkpoint_sha256'],'code':sha(__file__),'normalizer':sha(HERE/'prepared_diffusion.npz'),'date':str(self.data.days[j]),'clock':'140 completed bars; R1 09:09 ET; open-labelled+60min assumed','steps':SAMPLE_STEPS,'samples':SAMPLES,'seed':self.seed}
  if cache and path.exists():
   z=np.load(path);assert json.loads(str(z['key']))==key,'CACHE_MISMATCH';return z['returns']
  self.budget.use('origins',2) # each seed/date/horizon counts separately; one joint model forward chain
  c=np.clip((features(self.data,j)-self.cm)/self.cs,-10,10).astype('float32');ct=torch.tensor(c).expand(SAMPLES,-1)
  g=torch.Generator().manual_seed(self.seed*10000+int(str(self.data.days[j]).replace('-','')));x=torch.randn(SAMPLES,60,generator=g)
  steps=np.unique(np.linspace(99,0,SAMPLE_STEPS).astype(int))[::-1]
  with torch.no_grad():
   for pos,t in enumerate(steps):
    eps=self.model(x,torch.full((SAMPLES,),int(t)),ct);a=AB[t];prev=AB[steps[pos+1]] if pos+1<len(steps) else torch.tensor(1.)
    x0=(x-(1-a).sqrt()*eps)/a.sqrt();x=prev.sqrt()*x0+(1-prev).sqrt()*eps;self.denoising_calls+=1
  logret=np.clip(x.numpy()*self.ys+self.ym,-.5,.5);ret=np.expm1(logret).reshape(SAMPLES,2,30);assert np.isfinite(ret).all();self.generated_samples+=SAMPLES*2
  if cache:path.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(path,returns=ret,key=json.dumps(key,sort_keys=True))
  return ret

def empirical(data,j,horizon):
 """Joint historical holding-return rows with BOTH label endpoints already observable."""
 cutoff=data.r.labels[data.daily[j]].normalize()+__import__('pandas').Timedelta(hours=9,minutes=9)
 h=engine._past(data.r,int(data.daily[j]));lo=data.r.labels[h[0]] if len(h) else cutoff
 returns=[]
 for k in range(max(0,j-30),j):
  if data.r.labels[data.daily[k]]<lo:continue
  end=int(data.daily[k+1]) if horizon==0 else int(data.daily[k+1]-1)
  ts=data.r.labels[end] if horizon==0 else data.r.completions[end]
  if ts>cutoff:continue
  p=data.r.values[int(data.daily[k]),:,0];q=data.r.values[end,:,0 if horizon==0 else 3]
  if np.isfinite(np.r_[p,q]).all() and (np.r_[p,q]>0).all():returns.append(q/p-1)
 if len(returns)<5:raise ValueError('Insufficient permitted prior holding returns')
 return np.asarray(returns)

def shrink_cov(samples):
 cov=np.cov(samples,rowvar=False,ddof=1);return .8*cov+.2*np.diag(np.diag(cov))+np.eye(30)*1e-6
def allocate(samples,prior,current):
 # predictive covariance ≠ epistemic covariance of mean; no division by sample count.
 pc=shrink_cov(prior);vc=shrink_cov(samples);risk=.5*pc+.5*vc
 pm=pc@np.full(30,1/30);vm=samples.mean(0)
 pp=np.linalg.inv(pc);vp=np.linalg.inv(vc);post=np.linalg.solve(pp+vp,pp@pm+vp@vm)
 cur=np.asarray(current,dtype=float).copy();cur=np.clip(cur,0,.3)
 if cur.sum()>1:cur/=cur.sum()
 # fee model approximates 0.1% one-way cost on 25% target move, own pre-submission account.
 def objective(w):return float(2.5*w@risk@w-post@w+.001*.25*np.sqrt((w-cur)**2+1e-10).sum())
 def grad(w):return 5*risk@w-post+.00025*(w-cur)/np.sqrt((w-cur)**2+1e-10)
 result=minimize(objective,cur,jac=grad,method='SLSQP',bounds=[(0,.3)]*30,constraints=[{'type':'ineq','fun':lambda w:1-w.sum(),'jac':lambda w:-np.ones(30)}],options={'maxiter':100,'ftol':1e-10})
 if not result.success or not np.isfinite(result.x).all():return None,{'status':'OPTIMIZATION_FAILED_HOLD','reason':result.message}
 raw=np.clip(result.x,0,.3)
 if raw.sum()>1:raw/=raw.sum()
 return raw,{'status':'SOLVED','iterations':int(result.nit),'predicted_mean':vm.tolist(),'posterior_mean':post.tolist(),'prior_rows':len(prior),'view_cov_min_eigenvalue':float(np.linalg.eigvalsh(vc).min()),'risk_cov_min_eigenvalue':float(np.linalg.eigvalsh(risk).min()),'posterior_cov_is_not_used_as_realized_risk':True}

def blend(current,raw):
 cur=np.maximum(np.asarray(current,dtype=float),0)
 if cur.sum()>1:cur/=cur.sum()
 return engine._target(np.minimum(.75*cur+.25*np.asarray(raw,dtype=float),.3))

class DiffusionPolicy:
 forward_cost=0 # predictor counts each date/horizon before real sampling; cached origin costs 0
 def __init__(self,data,predictor,days,empirical_only=False):self.data=data;self.predictor=predictor;self.days=list(days);self.pos=0;self.trace=[];self.empirical_only=empirical_only
 def target(self,obs,market_scaled):
  j=self.decision_j;day=str(self.data.days[j]);h=1 if day==self.days[-1] else 0
  prior=empirical(self.data,j,h);samples=prior if self.empirical_only else self.predictor.predict(j)[:,h]
  raw,info=allocate(samples,prior,obs[301:])
  # engine expects target; own-weight target would trade due open drift, so HOLD must be raised explicitly.
  if raw is None:raise engine.PolicyHold(info)
  target=blend(obs[301:],raw);self.trace.append({'date':day,'horizon':h,'raw_target':raw.tolist(),'past_account_weights':obs[301:].tolist(),'submitted_target':target.tolist(),'allocator':info});return target
