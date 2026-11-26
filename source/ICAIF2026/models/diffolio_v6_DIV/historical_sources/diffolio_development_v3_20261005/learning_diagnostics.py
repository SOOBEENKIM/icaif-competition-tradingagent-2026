"""Fixed held-out denoising checks, not checkpoint or strategy selection."""
import numpy as np
import torch
import pandas as pd
from common import H,OLD,Budget,write,sha
from diffolio import Diffolio,transform_features,schedule

def main():
    if (H/'learning_diagnostics.csv').exists():return
    if not torch.backends.mps.is_available():raise RuntimeError('MPS required')
    device=torch.device('mps');rows=[]
    y=np.load(H/'labels.npz')['target1'];days=np.load(H/'features.npz')['days'];end=np.concatenate([days[1:],['9999-12-31']])
    ids=np.flatnonzero((days>='2023-10-01')&(end<='2023-12-31')&np.isfinite(y).all(axis=1));ids=ids[np.unique(np.linspace(0,len(ids)-1,5).astype(int))]
    for family,root in [('F0',OLD),('F1',H)]:
        for seed in [20261004,20261005]:
            checkpoint=root/'fits'/f'development_{seed}'/'checkpoint.pt';ck=torch.load(checkpoint,map_location='cpu',weights_only=False)
            z=np.load(root/'features_factor_asof.npz');A,M,_=transform_features(z,scaler=ck['scale']);z.close();model=Diffolio().to(device);model.load_state_dict(ck['model']);model.eval();ab=schedule('D',device)
            for j in ids:
                ctx=model.context(torch.from_numpy(A[j:j+1]).to(device),torch.from_numpy(M[j:j+1]).to(device))
                x0=torch.tensor((np.log1p(y[j])-np.asarray(ck['scale']['target_mean']))/np.asarray(ck['scale']['target_std']),dtype=torch.float32,device=device).repeat(32,1)
                for t in [50,500,950]:
                    Budget().use('origins',identity=f'heldout_velocity_forward_{family}_{seed}_{days[j]}_t{t}')
                    torch.manual_seed(173);noise=torch.randn_like(x0);alpha=ab[t].sqrt();sigma=(1-ab[t]).sqrt();xt=alpha*x0+sigma*noise;truth=alpha*noise-sigma*x0
                    with torch.inference_mode():pred,_=model(xt,torch.full((32,),t,device=device),context=ctx)
                    zero=float(truth.square().mean().cpu());mse=float((pred-truth).square().mean().cpu())
                    rows.append({'family':family,'seed':seed,'date':str(days[j]),'t':t,'model_velocity_MSE':mse,'zero_velocity_MSE':zero,'improvement_vs_zero':zero-mse,'checkpoint':sha(checkpoint)})
            del model;torch.mps.empty_cache()
    df=pd.DataFrame(rows);df.to_csv(H/'learning_diagnostics.csv',index=False);df.groupby(['family','seed','t']).mean(numeric_only=True).reset_index().to_csv(H/'learning_diagnostics_summary.csv',index=False)
    write('learning_diagnostics_scope.json',{'heldout_days':days[ids].tolist(),'new_fit':0,'forward_origins':len(rows),'not_used_for_checkpoint_selection':True,'not_a_forecast_financial_trial':True})
    print('LEARNING_DIAGNOSTICS_DONE',len(rows),flush=True)
if __name__=='__main__':main()
