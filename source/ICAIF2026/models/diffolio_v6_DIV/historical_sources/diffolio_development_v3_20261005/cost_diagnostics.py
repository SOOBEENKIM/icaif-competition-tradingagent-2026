"""True L1 anticipated fees and economically negligible exposure diagnostics."""
import json
import numpy as np
import pandas as pd
from common import H,write

def main():
    z=np.load(H/'features.npz');lookup={str(d):j for j,d in enumerate(z['days'])};pc=z['lastclose'];z.close();rows=[];windows=[]
    for p in sorted((H/'accounts').glob('F1_P*/rounds.json')):
        name=p.parent.name;seed=int(name.split('_')[2]);year=int(name.split('_')[3]);stage='development' if year==2024 else 'final'
        q=json.loads(p.read_text());stock=[]
        for r in q:
            held=np.asarray(r['shares']);prices=np.asarray(r['prices_used'],float);stock.append(float(held[held!=0]@prices[held!=0]))
            if r['target_weights'] is None:continue
            d=r['time'][:10];j=lookup[d];s=np.load(H/'forecasts'/f'{stage}_{seed}_{year}'/(d+'.npz'))['samples']
            prior=np.asarray(r['shares_before']);ok=prior!=0;den=r['cash_before']+prior[ok]@pc[j,ok];old=prior*np.nan_to_num(pc[j])/den;w=np.asarray(r['target_weights'])
            true_fee=.001*np.abs(w-old).sum();smooth_fee=.001*np.sqrt((w-old)**2+1e-12).sum()
            hold=np.log1p(s@old).mean();gain=np.log1p(s@w-true_fee).mean()-hold
            rows.append({'account':name,'date':d,'year':year,'seed':seed,'policy':name.split('_')[1],'expected_log_gain_true_L1':gain,'true_fee_fraction':true_fee,'smooth_fee_fraction':smooth_fee,'max_smoothing_difference':smooth_fee-true_fee,'actual_gross':r['gross'],'actual_fee':r['fee'],'true_L1_nonpositive_gain':gain<=0})
        rr=np.asarray([r['return'] for r in q]);navgain=q[-1]['end_nav']-1e6
        windows.append({'account':name,'year':year,'seed':seed,'window':name.split('_')[4],'max_stock_notional':max(stock),'nav_gain_dollars':navgain,'return_std':float(rr.std(ddof=1)),'Sharpe':float(42*rr.mean()/rr.std(ddof=1)) if rr.std(ddof=1) else 0.,'economically_negligible_exposure':max(stock)<1.})
    pd.DataFrame(rows).to_csv(H/'true_cost_diagnostics.csv',index=False);pd.DataFrame(windows).to_csv(H/'negligible_exposure_diagnostics.csv',index=False)
    write('cost_diagnostics_scope.json',{'no_new_fit_inference_account':True,'cashlike_threshold_dollars':1.,'threshold_use':'descriptive sensitivity only; no overwrite of raw4metrics or previously frozen2024 policy','cost_formula':'0.001 sum abs(target_stock_weights-past-price_marked_stock_weights)','scope':'anticipated one-period utility; actual post-fee target implementation already independently audited; fee model here is still a target-weight approximation'})
    print('TRUE_COST_DIAGNOSTICS_DONE',len(rows),len(windows),flush=True)
if __name__=='__main__':main()
