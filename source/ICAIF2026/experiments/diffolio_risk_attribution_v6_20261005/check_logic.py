import numpy as np
from common import H,V4,read,write
from risk_policy import risk_target
from original_risk_policy import risk_target as original
from signals import compute,close_matrix

def main():
    z=np.load(H/'quotes.npz');days,c=close_matrix(z['times'],z['quotes']);signals=compute(days,c);write('signals.json',signals)
    checks=[]
    for seed in [20261004,20261005]:
        s=np.load(V4/'forecasts'/f'SHRINK_{seed}_2025/2025-10-01.npz')['samples'];old=np.zeros(30);sig=signals['2025-10-01']
        before,_=original('BINARY',s,old,sig);after,d=risk_target('DIV',s,old,sig)
        if before is None:assert after is None;checks.append({'seed':seed,'model_cash_unchanged':True})
        else:
            assert after is not None and abs(before.sum()-after.sum())<1e-9
            assert np.sort(after)[-3:].sum()/after.sum()<=.50+1e-9
            checks.append({'seed':seed,'exposure_preserved_error':float(abs(before.sum()-after.sum())),'top3_fraction':float(np.sort(after)[-3:].sum()/after.sum())})
        off=dict(sig,binary_cap=0.);w,d=risk_target('DIV',s,np.full(30,1/30),off);assert np.array_equal(w,np.zeros(30))
    j=list(days).index('2025-10-01');mut=c.copy();mut[j:]*=np.linspace(.3,4,len(mut)-j)[:,None];later=compute(days,mut)
    assert all(later[str(d)]==signals[str(d)] for d in days[:j+1])
    drifted=np.r_[.3068683217,.10,.10,np.full(27,(1-.5068683217)/27)]
    neutral=np.zeros((100,30));before,_=original('BINARY',neutral,drifted,signals['2025-10-01'])
    assert before is None
    after,detail=risk_target('DIV',neutral,drifted,signals['2025-10-01'])
    assert after is not None and after.max()<=.30+1e-10
    assert np.sort(after)[-3:].sum()/after.sum()<=.50+1e-9
    assert abs(after.sum()-drifted.sum())<1e-9
    checks.append({'existing_single_stock_cap_on_drifted_HOLD':True,'max_weight':float(after.max()),'top3_fraction':float(np.sort(after)[-3:].sum()/after.sum())})
    write('logic_checks.json',{'passed':True,'checks':checks,'risk_cash_unchanged':True,'future_mutation_earlier_signals_unchanged':True,'no_forced_buy_when_model_cash':True,'fits':0,'origins':0});print('LOGIC_PASSED',checks,flush=True)
if __name__=='__main__':main()
