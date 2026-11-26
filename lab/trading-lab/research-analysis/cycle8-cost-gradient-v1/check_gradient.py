"""동결 CPU 그래프와 독립 math.fsum 계좌로 훈련 비용 진단을 검산한다."""
import json, math, hashlib, datetime as dt, io
from zoneinfo import ZoneInfo
from pathlib import Path
import numpy as np
import torch
ROOT=Path('/home/ssd-990/soobeenkim/icaif_competition_tradingagent_2026')
RUN='20261011T074749Z-8'
torch.set_num_threads(2)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def project(w):
 s=[min(.3,max(0.,float(v))) for v in w[:30]];den=max(1.,math.fsum(s));s=[v/den for v in s];return s+[1-math.fsum(s)]

def analytic_gradient(frozen,returns,prices):
 # 실제 손실함수의 자동미분 호출 없이 Jacobian을 전개한다.
 y=torch.tensor(returns,dtype=torch.float32);prices=torch.tensor(prices,dtype=torch.float32)
 prev=torch.cat((torch.zeros_like(frozen[:1,:30]),frozen[:-1,:30]));cash=torch.cat((torch.ones_like(frozen[:1,30:]),frozen[:-1,30:]))
 rel=torch.ones_like(prices);rel[1:]=prices[1:]/prices[:-1];marks=prev*rel;z=(cash+marks.sum(-1,keepdim=True)).clamp(min=1e-6);before=marks/z
 turn=(frozen[:,:30]-before).abs().sum(-1);net=(frozen[:,:30]*y).sum(-1)-.001*turn
 loss=-(net.mean()-2.5*net.var(unbiased=False)-.001*turn.mean())*10000.
 n=net.tolist();mu=math.fsum(n)/len(n);gn=np.array([-10000./len(n)*(1-5*(v-mu)) for v in n]);k=-.001*gn+10./len(n)
 sign=np.sign((frozen[:,:30]-before).numpy());u=before.numpy().astype(float);rel=rel.numpy().astype(float);den=z.numpy().ravel().astype(float)
 fixed=gn[:,None]*y.numpy()+k[:,None]*sign;full=fixed.copy();cf=np.zeros(len(n));tf=sign/len(n);to=tf.copy();tc=np.zeros(len(n))
 for i in range(1,len(n)):
  signed=math.fsum(sign[i,j]*u[i,j] for j in range(30));jac=rel[i]/den[i]*(sign[i]-signed)
  full[i-1]-=k[i]*jac;cf[i-1]+=k[i]*signed/den[i]
  to[i-1]-=jac/len(n);tc[i-1]+=signed/den[i]/len(n)
 def measure(a,b):
  av=a.ravel().tolist();bv=b.ravel().tolist();diff=[x-y for x,y in zip(av,bv)];an=math.sqrt(math.fsum(v*v for v in av));bn=math.sqrt(math.fsum(v*v for v in bv));dn=math.sqrt(math.fsum(v*v for v in diff))
  return {'norm_original':an,'norm_detached':bn,'norm_difference':dn,'relative_l2_difference':dn/an,'cosine':math.fsum(x*y for x,y in zip(av,bv))/(an*bn),'sign_change_fraction':sum(x*y<0 for x,y in zip(av,bv))/len(av),'max_abs_difference':max(map(abs,diff))}
 return {'loss_value':float(loss),'total_output_gradient':measure(full,fixed),'turnover_output_gradient':measure(to,tf),'cash_gradient_original_l2':math.sqrt(math.fsum(v*v for v in cf)),'cash_gradient_detached_l2':0.}

def main():
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--input');args=p.parse_args()
 raw_input=globals().get('INPUT_BYTES')
 if raw_input is None:raw_input=(ROOT/args.input).read_bytes()
 data=dict(np.load(io.BytesIO(raw_input),allow_pickle=False))
 assert len(data['X'])==708
 for key in ('decision_time','target_end','source_end'):assert all(str(v)<'2024-01-01' for v in data[key])
 assert all(str(v)<'2024-01-01' for v in data['calendar_dates'])
 out=[]
 for job in sorted((ROOT/'runs/remote'/RUN/'workers').iterdir()):
  result=json.loads((job/'results.json').read_text());audit=json.loads((job/'independent-audit.json').read_text());scaler=json.loads((job/'savedscaler.json').read_text())
  for name in ('model_cpu.pt2','model.pt','savedscaler.json','results.json'):assert sha(job/name)==audit['input_sha256'][name]
  assert result['test_evaluations']==0 and audit['status']=='PASS'
  graph=torch.export.load(job/'model_cpu.pt2').module()
  x=data['X'].astype('float32').copy();x-=np.asarray(scaler['mean']);x/=np.asarray(scaler['scale']);x=np.clip(x,-8,8)
  q=[0.]*30;cash=1e6;last=[math.nan]*30;times=['']*30;days=[];raws=[];states=[]
  indices={int(j):i for i,j in enumerate(data['calendar_index'])};start=int(data['calendar_index'][0]);end=int(data['calendar_index'][-1])+1
  def mark(values,clock):
   for i,v in enumerate(values):
    if math.isfinite(float(v)) and v>0:last[i]=float(v);times[i]=str(clock)
  for j in range(start):
   mark(data['calendar_open'][j],(dt.datetime.fromisoformat(str(data['calendar_dates'][j])+'T09:30:00').replace(tzinfo=ZoneInfo('America/New_York'))).isoformat());mark(data['calendar_last_close'][j],data['calendar_last_close_time'][j])
  for j in range(start,end):
   k=indices.get(j);raw=None
   if k is not None:
    nav=cash+math.fsum(v*p for v,p in zip(q,last));state=[v*p/nav for v,p in zip(q,last)]+[cash/nav]
    # 현재open을 보기 전에 모델을 결정한다. last에는 직전 세션 관측만 있다.
    decision=dt.datetime.fromisoformat(str(data['decision_time'][k]));assert all(dt.datetime.fromisoformat(t)<decision for t in times)
    given=state if result['state_mode']=='real' else [0.]*31
    with torch.no_grad():raw=graph(torch.tensor(x[k:k+1]),torch.tensor([given],dtype=torch.float32))[0].tolist()
    target=project(raw);raws.append(raw);states.append(state)
   mark(data['calendar_open'][j],(dt.datetime.fromisoformat(str(data['calendar_dates'][j])+'T09:30:00').replace(tzinfo=ZoneInfo('America/New_York'))).isoformat());nav=cash+math.fsum(v*p for v,p in zip(q,last))
   if k is not None:
    before=[v*p/nav for v,p in zip(q,last)];c=math.fsum(abs(target[i]-before[i]) for i in range(30));gross=0.
    missing=not all(math.isfinite(float(v)) and v>0 for v in data['calendar_open'][j])
    if not missing:
     lo,hi=0.,nav
     for _ in range(60):
      mid=(lo+hi)/2;charge=.001*math.fsum(abs(target[i]*mid-q[i]*last[i]) for i in range(30))
      if mid+charge>nav:hi=mid
      else:lo=mid
     post=(lo+hi)/2;new=[target[i]*post/last[i] for i in range(30)];gross=math.fsum(abs((new[i]-q[i])*last[i]) for i in range(30));fee=.001*gross
     cash-=math.fsum((new[i]-q[i])*last[i] for i in range(30))+fee;q=new;assert cash>=-1e-7;cash=max(0.,cash)
    days.append({'turn_c_actual_holdings':c,'turn_d_exact_execution':gross/nav,'decision_vs_execution_weight_l1':math.fsum(abs(state[i]-before[i]) for i in range(30)),'global_cancel_missing_open':missing})
   mark(data['calendar_last_close'][j],data['calendar_last_close_time'][j])
  weights=torch.tensor(raws,dtype=torch.float32);prices=torch.tensor(data['current_open'],dtype=torch.float32)
  prev=torch.cat((torch.zeros_like(weights[:1,:30]),weights[:-1,:30]));pc=torch.cat((torch.ones_like(weights[:1,30:]),weights[:-1,30:]));rel=torch.ones_like(prices);rel[1:]=prices[1:]/prices[:-1]
  marked=prev*rel;beforea=marked/(pc+marked.sum(-1,keepdim=True)).clamp(min=1e-6);a=(weights[:,:30]-beforea).abs().sum(-1).tolist()
  for k,day in enumerate(days):
   prev=raws[k-1] if k else [0.]*30+[1.];relative=[float(data['current_open'][k,i])/float(data['current_open'][k-1,i]) if k else 1. for i in range(30)]
   marked=[prev[i]*relative[i] for i in range(30)];den=max(1e-6,prev[30]+math.fsum(marked));beforeb=[v/den for v in marked]
   day.update({'turn_a_float32':a[k],'turn_b_float64':math.fsum(abs(raws[k][i]-beforeb[i]) for i in range(30)),'turn_b_projected':math.fsum(abs(project(raws[k])[i]-beforeb[i]) for i in range(30)),'actual_before_weight_l1_vs_approx':None})
  with torch.no_grad():frozen=graph(torch.tensor(x),torch.tensor(np.asarray(states) if result['state_mode']=='real' else np.zeros((708,31)),dtype=torch.float32))
  out.append({'job_id':job.name,'gradient':analytic_gradient(frozen,data['returns'],data['current_open']),'artifact_sha256':{n:sha(job/n) for n in ('model_cpu.pt2','results.json','independent-audit.json')}})
 print(json.dumps({'status':'PASS','input_path':args.input or '표준입력으로 전달한 훈련 전용 NPZ','input_sha256':hashlib.sha256(raw_input).hexdigest(),'models':out,'gpu_training':False,'closed_test_evaluations':0,'paid_api_krw':0},ensure_ascii=False,allow_nan=False))
if __name__=='__main__':main()
