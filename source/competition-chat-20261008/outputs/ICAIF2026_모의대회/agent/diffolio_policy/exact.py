import numpy as np
from scipy.optimize import minimize,LinearConstraint
def VALIDATE(w):
    w=np.asarray(w,float)
    if w.shape!=(30,) or not np.isfinite(w).all() or w.min()<-1e-10 or w.max()>.3+1e-10 or w.sum()>1+1e-10:raise ValueError('Material weight error')
    # Only snap multiplication error around an exact serialized decimal tick.
    ticks=np.floor(np.clip(w,0,.3)*1e12+1e-4).astype(np.int64)
    excess=int(ticks.sum()-10**12)
    if excess>0:
        if excess>102:raise ValueError('Material sum error')
        ticks[np.argmax(ticks)]-=excess
    out=ticks.astype(float)/1e12
    assert out.min()>=0 and out.max()<=.3 and out.sum()<=1+1e-14
    return out
def exact_gop(S,old):
    if not np.isfinite(S).all() or (S<=-1).any():return None,{'failure':'invalid sample'}
    start=np.minimum(old,.3);start/=max(1,start.sum());x=np.r_[start,np.abs(start-old)]
    A=np.zeros((61,60));b=np.empty(61)
    for i in range(30):
        A[2*i,i]=1;A[2*i,30+i]=-1;b[2*i]=old[i]
        A[2*i+1,i]=-1;A[2*i+1,30+i]=-1;b[2*i+1]=-old[i]
    A[60,:30]=1;b[60]=1
    def objective(x):
        gross=1+S@x[:30]-.001*x[30:].sum()
        if gross.min()<=0:return 1e10,np.zeros(60)
        value=-100*np.log(gross).mean()
        grad=np.r_[-100*(S/gross[:,None]).mean(0),np.full(30,.1*np.mean(1/gross))]
        return float(value),grad
    f=minimize(objective,x,jac=True,method='SLSQP',bounds=[(0,.3)]*30+[(0,1)]*30,
       constraints=[LinearConstraint(A,-np.inf,b)],options={'maxiter':500,'ftol':1e-9})
    d={'exact_L1_epigraph':True,'iterations':int(f.nit),'objective_positive_scale':100,'objective_financial_units':float(f.fun/100)}
    if not f.success or np.max(A@f.x-b)>1e-8:return None,dict(d,failure='GOPsolver',message=str(f.message))
    return VALIDATE(f.x[:30]),dict(d,status='SOLVED')
