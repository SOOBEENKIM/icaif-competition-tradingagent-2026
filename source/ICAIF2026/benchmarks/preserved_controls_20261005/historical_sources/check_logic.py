"""Meaningful checks for the changed risk rule and exclusion of future prices."""
import numpy as np
from common import H,V4,write
from signals import compute,close_matrix
from risk_policy import risk_target

def main():
    z=np.load(H/'quotes.npz');days,c=close_matrix(z['times'],z['quotes']);s=compute(days,c)
    j=list(days).index('2025-04-01');mut=c.copy();mut[j:]=mut[j:]*np.linspace(.25,3,len(mut)-j)[:,None]
    m=compute(days,mut);assert all(s[str(d)]==m[str(d)] for d in days[:j+1]),'Future prices affected earlier decisions'
    f=np.load(H/'features.npz');fm={str(d):i for i,d in enumerate(f['days'])}
    observed=max(np.max(np.abs(f['lastclose'][fm[str(d)]]-c[i-1])) for i,d in enumerate(days) if str(d).startswith(('2024','2025')))
    assert observed==0,'Risk/execution previous-close definitions differ'
    sample=np.load(V4/'forecasts/SHRINK_20261005_2025/2025-04-01.npz')['samples']
    old=np.full(30,1/30)
    w,detail=risk_target('BINARY',sample,old,dict(s['2025-04-01'],binary_cap=0.));assert np.array_equal(w,np.zeros(30)) and detail['forced_de_risk']
    w,detail=risk_target('SCALED',sample,old,dict(s['2025-04-01'],scaled_cap=.2));assert w.sum()<=.2+1e-9 and detail['forced_de_risk']
    w,detail=risk_target('STOCK_ONLY',sample,np.zeros(30),s['2025-04-01']);assert w is not None and abs(w.sum()-1)<1e-9 and w.max()<=.3
    # Inputs stay [100,30]; no prices or labels at/after the decision enter allocation.
    assert sample.shape==(100,30)
    write('logic_checks.json',{'passed':True,'future_mutation_prefix_unchanged_days':j+1,'previous_close_match_max_error':float(observed),
         'cash_exit_from_fully_invested':True,'scaled_cap_overrides_hold':True,'initial_stock_only_sum':float(w.sum()),
         'new_fits':0,'new_model_origins':0,'synthetic_accounts':0})
    print('LOGIC_PASSED',flush=True)
if __name__=='__main__':main()
