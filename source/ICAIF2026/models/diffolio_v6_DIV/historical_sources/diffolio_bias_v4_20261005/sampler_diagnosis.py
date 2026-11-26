import numpy as np,torch,pandas as pd,time
from common import H,PARENT,Budget,read,write,sha
from diffolio import Diffolio,transform_features,schedule

@torch.inference_mode()
def sample_steps(model,A,M,mean,sd,seed,steps,k=100):
    torch.manual_seed(seed);b=torch.randn((k//2,30),device=A.device);x=torch.cat([b,-b]);times=np.unique(np.linspace(999,0,steps).astype(int))[::-1];ab=schedule('D',A.device);model.eval();ctx=model.context(A,M)
    for pos,t in enumerate(times):
        v,_=model(x,torch.full((k,),int(t),device=A.device),context=ctx);alpha,sigma=ab[t].sqrt(),(1-ab[t]).sqrt();clean=alpha*x-sigma*v;eps=sigma*x+alpha*v
        x=clean if pos==len(times)-1 else ab[times[pos+1]].sqrt()*clean+(1-ab[times[pos+1]]).sqrt()*eps
    return np.expm1(x.cpu().numpy().astype(float)*sd+mean)

def main():
    if (H/'sampler_diagnosis_done.json').exists():raise FileExistsError('Already completed, do not rerun')
    reg=read('preregistration.json');assert all(sha(H/n)==h for n,h in reg['source_hashes'].items())
    if not torch.backends.mps.is_available():raise RuntimeError('MPS required to match original model backend')
    torch.set_num_threads(4);torch.mps.set_per_process_memory_fraction(.4);device=torch.device('mps');z=np.load(H/'features_factor_asof.npz');days=z['days'];ends=np.concatenate([days[1:],['9999-12-31']]);valid=z['valid'];y=np.load(H/'labels.npz')['target1'];rows=[];teacher=[];started=time.monotonic()
    for seed in [20261004,20261005]:
        ck=torch.load(PARENT/'fits'/f'development_{seed}'/'checkpoint.pt',map_location='cpu',weights_only=False);model=Diffolio().to(device);model.load_state_dict(ck['model']);model.eval();A,M,_=transform_features(z,scaler=ck['scale']);tm=np.asarray(ck['scale']['target_mean']);ts=np.asarray(ck['scale']['target_std'])
        for group,mask in [('train',(days>='2021-01-01')&(ends<='2023-09-29')),('validation',(days>='2023-10-01')&(ends<='2023-12-31'))]:
            ids=np.flatnonzero(mask&valid&np.isfinite(y).all(axis=1));ids=ids[np.unique(np.linspace(0,len(ids)-1,12).astype(int))]
            for j in ids:
                ac=torch.from_numpy(A[j:j+1]).to(device);mc=torch.from_numpy(M[j:j+1]).to(device)
                for steps in [50,200]:
                    Budget().use('origins',identity=f'diagnose_{seed}_{days[j]}_DDIM{steps}');s=sample_steps(model,ac,mc,tm,ts,seed+777,steps);assert np.isfinite(s).all() and (s>-1).all()
                    rows.append({'seed':seed,'group':group,'date':str(days[j]),'steps':steps,'prediction_mean':float(s.mean()),'realized_mean':float(y[j].mean()),'bias':float(s.mean()-y[j].mean()),'mean_MSE':float(((s.mean(axis=0)-y[j])**2).mean()),'sample_std':float(s.std(axis=0).mean())})
                Budget().use('origins',identity=f'teacher_diagnose_{seed}_{days[j]}');x0=torch.tensor((np.log1p(y[j])-tm)/ts,dtype=torch.float32,device=device).repeat(100,1);torch.manual_seed(seed+999);e=torch.randn(50,30,device=device);eps=torch.cat([e,-e]);ab=schedule('D',device);ctx=model.context(ac,mc)
                with torch.inference_mode():
                    for t in [0,50,500,950,999]:
                        a=ab[t].sqrt();b=(1-ab[t]).sqrt();xt=a*x0+b*eps;v,_=model(xt,torch.full((100,),t,device=device),context=ctx);clean=a*xt-b*v;pred=np.expm1(clean.cpu().numpy().astype(float)*ts+tm)
                        teacher.append({'seed':seed,'group':group,'date':str(days[j]),'t':t,'teacher_clean_mean':float(pred.mean()),'realized_mean':float(y[j].mean()),'teacher_bias':float(pred.mean()-y[j].mean()),'MSE_mean':float(((pred.mean(axis=0)-y[j])**2).mean())})
                print('DIAGNOSE',seed,group,days[j],flush=True)
        del model;torch.mps.empty_cache()
    pd.DataFrame(rows).to_csv(H/'sampler_diagnosis.csv',index=False);pd.DataFrame(rows).groupby(['seed','group','steps']).mean(numeric_only=True).reset_index().to_csv(H/'sampler_diagnosis_means.csv',index=False);pd.DataFrame(teacher).to_csv(H/'teacher_diagnosis.csv',index=False);pd.DataFrame(teacher).groupby(['seed','group','t']).mean(numeric_only=True).reset_index().to_csv(H/'teacher_diagnosis_means.csv',index=False)
    Budget().duration('sampler_diagnosis',time.monotonic()-started,'both_seeds');write('sampler_diagnosis_done.json',{'passed':True,'seconds':time.monotonic()-started,'actual':read('execution_ledger.json')['actual'],'label_injection_only_teacher_diagnostic':True,'correction_not_yet_selected':True});print('SAMPLER_DIAGNOSIS_DONE',flush=True)
if __name__=='__main__':main()
