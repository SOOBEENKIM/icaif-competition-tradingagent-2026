"""Ex-ante cash-start upper bound; no fits, forecasts or virtual accounts.

Expected log utility <= log(1 + expected net simple return) by Jensen.
If the maximum net expected simple return over all feasible weights is zero,
no constrained allocation from cash can have positive expected log utility
under this model and this one-period fee approximation.
"""
import json
import numpy as np,pandas as pd
from scipy.optimize import linprog
from common import H,BUNDLE,V6,write,sha,now
def main():
    write('edge_bound_registration.json',{'utc':now().isoformat(),'source_hash':sha(__file__),
      'scope':'1004 frozen daily forecast states; exact cash-start linear net-return upper bound under existing constraints',
      'account_fits_neural_origins':0,'max_LP_solves_this_numerical_refinement':1004,'no_realized_return_input':True,
      'prior_pass_LP_solves':1004,'refinement':'Tighter solver tolerances and an explicit dual upper-bound certificate; financial experiments unchanged.',
      'interpretation':'Cash-start opportunity bound; not an upper bound on realized P&L or existing-position rebalance benefit'})
    # x=[w30,u1,z30], sum of top3(w)=min_u(3u+sum(max(w-u,0))).
    a=np.zeros((32,61));b=np.zeros(32)
    a[0,:30]=1;b[0]=1
    a[1,:30]=-.5;a[1,30]=3;a[1,31:]=1
    for i in range(30):a[i+2,i]=1;a[i+2,30]=-1;a[i+2,31+i]=-1
    signal=json.loads((V6/'signals.json').read_text());rows=[]
    for year in [2024,2025]:
      for seed in [20261004,20261005]:
        for p in sorted((BUNDLE/'forecasts'/f'SHRINK_{seed}_{year}').glob('*.npz')):
            d=p.stem
            with np.load(p) as z:mu=z['samples'].mean(0)
            cost=np.r_[-mu+.001,np.zeros(31)]
            fit=linprog(cost,A_ub=a,b_ub=b,bounds=[(0,.3)]*61,method='highs',
              options={'dual_feasibility_tolerance':1e-9,'primal_feasibility_tolerance':1e-9})
            assert fit.success,fit.message
            w=fit.x[:30];net=float(mu@w-.001*w.sum());ex=w.sum()
            assert ex<=1+1e-9 and w.max()<=.3+1e-9 and np.sort(w)[-3:].sum()<=.5*ex+1e-9
            assert abs(net+fit.fun)<1e-12 and net>=-1e-10
            # Feasible dual multipliers bound every admissible portfolio, even
            # if floating arithmetic leaves a tiny reduced-cost residual.
            dual=fit.ineqlin.marginals;upper=fit.upper.marginals
            assert dual.max()<=1e-12 and upper.max()<=1e-12
            reduced=cost-a.T@dual-upper
            lower=float(b@dual+.3*upper.sum()+.3*np.minimum(reduced,0).sum())
            net_upper=-lower;assert net_upper>=net-1e-10 and net_upper-net<1e-8
            rows.append({'year':year,'seed':seed,'date':d,'risk_cap':signal[d]['binary_cap'],
              'maximum_cash_start_expected_net_return':net,'certified_net_return_upper_bound':net_upper,
              'no_positive_expected_log_opportunity':net_upper<=1e-10,
              'bound_optimal_exposure':ex,'mean_predicted_return':float(mu.mean())})
    df=pd.DataFrame(rows);df.to_csv(H/'cash_start_expected_edge_bound.csv',index=False)
    available=df[df.risk_cap==1]
    summary=available.groupby(['year','seed']).agg(risk_allowed_days=('date','size'),
      no_profitable_feasible_allocation_days=('no_positive_expected_log_opportunity','sum'),
      mean_maximum_net_edge=('maximum_cash_start_expected_net_return','mean')).reset_index()
    summary['no_opportunity_fraction']=summary.no_profitable_feasible_allocation_days/summary.risk_allowed_days
    summary.to_csv(H/'cash_start_edge_totals.csv',index=False)
    write('edge_bound_check.json',{'passed':True,'LP_solves_final_pass':len(df),'LP_solves_including_initial_precision_check':2*len(df),'new_accounts':0,'fits':0,'new_neural_inferences':0,
      'no_outcome_based_search':True,'scope':'Bound applies only to cash-start decision and modeled one-period returns'})
    print(summary.to_string(index=False))
if __name__=='__main__':main()
