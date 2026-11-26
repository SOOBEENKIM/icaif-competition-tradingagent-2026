"""Daily exact ledger attribution; future returns only used after trades are saved."""
from pathlib import Path
from collections import defaultdict
import json,numpy as np,pandas as pd
from common import H,R,V4,V5,read,write

def analyze(candidate,folder,year,window,seed):
    signals=read('signals.json')
    rows=json.loads((folder/'rounds.json').read_text());groups=defaultdict(list)
    for r in rows:groups[r['time'][:10]].append(r)
    symbols=json.loads((R/'vendor/starter-kit/schedule.json').read_text())['symbols'];daily=[];stock=[];max_error=0.
    was_off=False;ramp=False
    for d,rs in groups.items():
        first,last=rs[0],rs[-1];q=np.array(first['shares']);p=np.array(first['prices_used']);end=np.array(last['endpoint_prices'])
        assert all(np.array_equal(np.array(r['shares']),q) for r in rs),'Intraday quantity changed'
        assert np.isfinite(p).all() and np.isfinite(end).all() and (p>0).all()
        fees=sum(r['fee'] for r in rs);post=first['pre_nav']-fees;w=q*p/post;ex=float(w.sum());rstock=end/p-1;rm=float(rstock.mean())
        full=post*rm;cash_opportunity=post*(1-ex)*rm;avoided=max(0,-cash_opportunity);missed=max(0,cash_opportunity)
        selection=post*float(np.sum(w*(rstock-rm)));pnl=float(last['end_nav']-first['pre_nav'])
        residual=full+avoided-missed+selection-fees-pnl;max_error=max(max_error,abs(residual));assert abs(residual)<1e-7
        info=first['optimizer'] or {};sig=info.get('signal',{});cap=sig.get('binary_cap')
        # Fee replay/uniform accounts have no optimizer; use the saved causal macro signal.
        if cap is None:cap=signals[d]['binary_cap']
        if cap==0:phase='RISK_RULE_CASH';was_off=True;ramp=False
        elif ex<1e-8:phase='MODEL_CASH'
        elif ex>=1-1e-6:phase='FULL_STOCK';ramp=False
        elif was_off or ramp:phase='POST_RISK_PARTIAL_REENTRY';ramp=True;was_off=False
        else:phase='OTHER_PARTIAL_EXPOSURE'
        top3=float(np.sort(w/ex)[-3:].sum()) if ex>1e-8 else 0.
        item={'candidate':candidate,'year':year,'window':window,'seed':seed,'date':d,'phase':phase,'binary_cap':cap,
              'stock_exposure':ex,'top3_conditional_fraction':top3,'market_return':rm,'full_market_dollars':full,
              'cash_loss_avoided_dollars':avoided,'cash_upside_missed_dollars':missed,'stock_selection_dollars':selection,
              'fees_dollars':fees,'net_pnl_dollars':pnl,'identity_residual':residual,'end_nav':last['end_nav']}
        daily.append(item)
        absolute=q*(end-p);relative=post*w*(rstock-rm)
        for k,symbol in enumerate(symbols):stock.append({'candidate':candidate,'year':year,'window':window,'seed':seed,'date':d,'symbol':symbol,'absolute_pnl':float(absolute[k]),'relative_selection_pnl':float(relative[k]),'stock_weight':float(w[k])})
    total={k:sum(x[k] for x in daily) for k in ['full_market_dollars','cash_loss_avoided_dollars','cash_upside_missed_dollars','stock_selection_dollars','fees_dollars','net_pnl_dollars']}
    summary=json.loads((folder/'summary.json').read_text());assert abs(total['net_pnl_dollars']-summary['CR']*1e6)<1e-7
    total.update(candidate=candidate,year=year,window=window,seed=seed,max_identity_error=max_error,
                 mean_top3_when_invested=float(np.mean([x['top3_conditional_fraction'] for x in daily if x['stock_exposure']>1e-8])) if any(x['stock_exposure']>1e-8 for x in daily) else 0.,
                 risk_cash_days=sum(x['phase']=='RISK_RULE_CASH' for x in daily),model_cash_days=sum(x['phase']=='MODEL_CASH' for x in daily))
    # Actual shares at each exit, held without trades until the next risk-permitted R1.
    # Ex post shadow diagnostic, never policy/training input; zero pre-exit shares flagged.
    firsts=[g[0] for g in groups.values()];events=[];i=0
    while i<len(firsts):
        d=firsts[i]['time'][:10]
        if signals[d]['binary_cap']!=0:i+=1;continue
        j=i+1
        while j<len(firsts) and signals[firsts[j]['time'][:10]]['binary_cap']==0:j+=1
        oldq=np.array(firsts[i]['shares_before']);startp=np.array(firsts[i]['prices_used'])
        if j<len(firsts):endp=np.array(firsts[j]['prices_used']);enddate=firsts[j]['time'][:10];boundary='reentry_permission'
        else:endp=np.array(rows[-1]['endpoint_prices']);enddate=rows[-1]['endpoint_time'];boundary='window_end'
        gross=float(oldq@(endp-startp));events.append({'candidate':candidate,'year':year,'window':window,'seed':seed,
           'exit_date':d,'end_date':enddate,'boundary':boundary,'cash_days':j-i,'pre_exit_stock_value':float(oldq@startp),
           'shadow_hold_gross_pnl':gross,'avoided_shadow_loss':max(0,-gross),'missed_shadow_gain':max(0,gross),
           'exit_fee':firsts[i]['fee'],'no_pre_exit_position':bool(oldq.sum()==0)})
        i=j
    return daily,stock,total,events

def main():
    windows=read('evaluation_windows.json');daily=[];stock=[];totals=[];events=[]
    for key in windows:
        year=int(key[:4]);window=key.split('_')[1]
        for seed in [20261004,20261005]:
            candidates={'BINARY':V5/'accounts'/f'BINARY_{seed}_{key}'}
            local=H/'accounts'/f'DIV_{seed}_{key}'
            if (local/'sealed.json').exists():candidates['DIV']=local
            for name,folder in candidates.items():
                a,b,c,d=analyze(name,folder,year,window,seed);daily+=a;stock+=b;totals.append(c);events+=d
    pd.DataFrame(daily).to_csv(H/'daily_attribution.csv',index=False);pd.DataFrame(stock).to_csv(H/'stock_contributions.csv',index=False)
    pd.DataFrame(totals).to_csv(H/'attribution_totals.csv',index=False);pd.DataFrame(events).to_csv(H/'exit_shadow_events.csv',index=False)
    df=pd.DataFrame(daily);df.groupby(['candidate','year','window','seed','phase'])[['cash_loss_avoided_dollars','cash_upside_missed_dollars','stock_selection_dollars','fees_dollars','net_pnl_dollars']].sum().to_csv(H/'phase_attribution.csv')
    pred=[]
    for seed in [20261004,20261005]:
        for d in windows['2025_10']:
            s=np.load(V4/'forecasts'/f'SHRINK_{seed}_2025'/(d+'.npz'))['samples'];mu=s.mean(0)
            pred.append({'seed':seed,'date':d,'mean_prediction':float(mu.mean()),'max_prediction':float(mu.max()),'stocks_mean_above_oneway_fee':int((mu>.001).sum()),'note':'screen only; actual gate uses net log utility and full distribution'})
    pd.DataFrame(pred).to_csv(H/'october_prediction_diagnosis.csv',index=False)
    write('attribution_check.json',{'passed':True,'accounts':len(totals),'days':len(daily),'max_dollar_identity_error':max(x['max_identity_error'] for x in totals),'fits':0,'origins':0,'no_future_returns_in_policy':True})
    print(pd.DataFrame(totals).query("year==2025 and window=='10'").to_string(index=False),flush=True)
if __name__=='__main__':main()
