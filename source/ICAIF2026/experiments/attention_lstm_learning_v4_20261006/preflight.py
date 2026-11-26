"""Meaningful numerical checks on the changed CVaR, before any neural fit."""
import json
import numpy as np,torch
from common import H,read,write
from train_compare import loss_terms,fixed_scale

def main():
    assert not (H/'preflight.json').exists(),'No unnecessary repeat'
    torch.set_num_threads(2);z=np.load(H/'data.npz');ref=fixed_scale(z);checks=[]
    for horizon in [60,15]:
        ids=z['val'][:8];y=torch.tensor(np.stack([z['returns'][i:i+horizon] for i in ids]),dtype=torch.float64)
        w=torch.full((len(ids),30),1/30,dtype=torch.float64,requires_grad=True)
        value=loss_terms(w,y,'empirical_fixed_scale',ref);gradient=torch.autograd.grad(value,w)[0]
        direction=torch.zeros_like(w);direction[:,0]=.5;direction[:,5]=-.5
        step=1e-5
        numeric=float((loss_terms(w+step*direction,y,'empirical_fixed_scale',ref)-loss_terms(w-step*direction,y,'empirical_fixed_scale',ref))/(2*step))
        analytic=float((gradient*direction).sum());error=abs(numeric-analytic)
        assert error<1e-7,(horizon,error,numeric,analytic)
        p=y.mean(-1);tail=torch.topk(-p,k=max(1,int(np.ceil(.05*horizon))),dim=1).values.mean()/ref
        array=p.detach().numpy();k=max(1,int(np.ceil(.05*horizon)));np_tail=float(np.sort(-array,axis=1)[:,-k:].mean()/ref)
        assert abs(float(tail)-np_tail)<1e-10
        scales=[]
        for scale in [.5,1.,2.]:
            pp=p.mean(-1,keepdim=True)+scale*(p-p.mean(-1,keepdim=True))
            scores=float(torch.topk(-pp,k=k,dim=1).values.mean()/ref);scales.append(scores)
        assert scales[0]<scales[1]<scales[2]
        checks.append({'horizon':horizon,'tail_days':k,'loss_gradient_finite_difference_error':error,
                       'tail_against_numpy_error':abs(float(tail)-np_tail),'corrected_risk_under_volatility_scaling':scales})
    write('preflight.json',{'passed':True,'fixed_train_reference_sd':ref,'changed_cvar_gradient_checks':checks,'new_fit':0,'new_accounts':0,'new_neural_forward':0})
    print(json.dumps(read('preflight.json'),indent=2))

if __name__=='__main__':main()
