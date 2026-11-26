"""Exact shared-account daily proxy replay; no inference, I/O, or source writes.

Recorded hourly quotes/last closes are diagnostic marks, not official feeds.
Missing quote cancels trade. Stale valuation is explicit and never an execution.
"""
from datetime import datetime
import math
import numpy as np

def replay(weights,data,mask,cost=.001):
    X=np.asarray(data['X']);mask=np.asarray(mask,bool);indices=np.flatnonzero(mask)
    if not len(indices):raise ValueError('Empty evaluation split')
    w=np.asarray(weights,float)
    if w.shape==(len(X),30):w=w[indices]
    if w.shape!=(len(indices),30):raise ValueError('weights must be [allT,30] or [selectedT,30]')
    if not np.isfinite(w).all() or (w< -1e-10).any() or (w>.3+1e-8).any() or (w.sum(axis=1)>1+1e-8).any():raise ValueError('Long-only/cap30%/cash weight bounds violated')
    original_w=w.copy();w=np.clip(w,0.,.3);w=w/np.maximum(1.,w.sum(axis=1))[:,None]
    numerical_projection=float(np.max(np.abs(original_w-w)));cost=float(cost)
    if not 0<=cost<1:raise ValueError('Invalid fee')
    calendar=np.asarray(data['calendar_dates']).astype(str);prices=np.asarray(data['calendar_open'],float);closes=np.asarray(data['calendar_last_close'],float)
    ci=np.asarray(data['calendar_index'],int)[indices];proposal={int(k):v for k,v in zip(ci,w)}
    start,end=int(ci.min()),int(ci.max())+1
    cash=1e6;q=np.zeros(30);last=np.full(30,np.nan)
    last_time=np.array(['']*30,dtype=object);periods=[];ledger=[];marks=[];trace=[]
    # Past observed values can mark a missing asset for NAV, never fill a trade.
    for j in range(start):
        for candidate,clock in [(prices[j],calendar[j]+' native09:30'),(closes[j],str(data['calendar_last_close_time'][j]))]:
            valid=np.isfinite(candidate)&(candidate>0);last[valid]=candidate[valid];last_time[valid]=clock
    def mark(raw,clock):
        nonlocal last,last_time
        valid=np.isfinite(raw)&(raw>0);last[valid]=raw[valid];last_time[valid]=clock
        if not np.isfinite(last).all():raise ValueError('No observed valuation for an asset')
        return last.copy(),~valid,last_time.copy()
    def at(day,clock):
        from zoneinfo import ZoneInfo
        return datetime.fromisoformat(day+'T'+clock).replace(tzinfo=ZoneInfo('America/New_York')).isoformat()
    initial_time=at(calendar[start],'09:30:00');marks.append({'as_of':initial_time,'nav':1e6,'kind':'initial','stale_assets':[]})
    prior_nav=1e6
    for j in range(start,end):
        t=at(calendar[j],'09:30:00');px,stale,source_times=mark(prices[j],t);before=float(cash+q@px)
        if abs(before-prior_nav)>1e-7:raise ValueError('Endpoint NAV discontinuity')
        gross=fee=0.;action='HOLD';reason='no_complete_feature_or_label_origin';target=None
        if j in proposal:
            target=proposal[j]
            if stale.any():reason='missing_execution_quote_global_cancel'
            else:
                action='TRADE';reason='registered_target'
                lo,hi=0.,before
                for _ in range(60):
                    mid=(lo+hi)/2
                    if mid+cost*np.abs(target*mid-q*px).sum()>before:hi=mid
                    else:lo=mid
                post=(lo+hi)/2;newq=target*post/px;gross=float(np.abs((newq-q)*px).sum());fee=cost*gross
                cash=float(cash-(newq-q)@px-fee);q=newq
                if cash< -1e-7:raise ValueError('Negative cash')
                cash=max(0,cash)
        close_time=str(data['calendar_last_close_time'][j]);close_px,close_stale,_=mark(closes[j],close_time);close_nav=float(cash+q@close_px)
        marks.append({'as_of':close_time,'nav':close_nav,'kind':'last_observed_close_proxy','stale_assets':np.flatnonzero(close_stale).tolist()})
        et=at(calendar[j+1],'09:30:00');next_px,next_stale,_=mark(prices[j+1],et);nav=float(cash+q@next_px)
        marks.append({'as_of':et,'nav':nav,'kind':'next_native_open','stale_assets':np.flatnonzero(next_stale).tolist()})
        period={'start_time':t,'end_time':et,'nav_before':before,'nav_after_period':nav,'traded_notional':gross};periods.append(period);prior_nav=nav
        ledger.append({'session':calendar[j],'action':action,'reason':reason,'target_weights':None if target is None else target.tolist(),'cash':cash,'shares':q.tolist(),'fee':fee,'fee_rate':cost,'execution_stale_assets':np.flatnonzero(stale).tolist(),'endpoint_stale_assets':np.flatnonzero(next_stale).tolist(),'execution_price_substituted':False,**period})
        trace.append({'session':calendar[j],'registered_feature_origin':j in proposal,'cash_weight_after':cash/(before-fee),'post_fee_nav':before-fee,'end_nav':nav,'turnover':gross/before,'stale_valuation':bool(stale.any() or close_stale.any() or next_stale.any())})
    rr=np.array([p['nav_after_period']/p['nav_before']-1 for p in periods]);std=rr.std(ddof=1) if len(rr)>1 else 0.
    trajectory=np.array([m['nav'] for m in marks]);peak=np.maximum.accumulate(trajectory);mdd=float(np.max(1-trajectory/peak))
    metrics={'cumulative_return':float(trajectory[-1]/1e6-1),'sharpe_ratio':float(math.sqrt(252)*rr.mean()/std) if std>0 else 0.,'maximum_drawdown':mdd,'turnover':float(np.mean([p['traded_notional']/p['nav_before'] for p in periods]))}
    return {'metrics':metrics,'ledger':ledger,'trace':trace,'periods':periods,'valuation_points':marks,'initial_nav':1e6,'completed_periods':len(periods),'total_fees':float(sum(x['fee'] for x in ledger)),'active_trade_rounds':sum(x['traded_notional']>1e-8 for x in ledger),'stale_valuation_periods':sum(x['stale_valuation'] for x in trace),'numerical_weight_projection_max':numerical_projection,'classification':'daily_proxy_chronological_diagnostic_not_official','limitations':['Daily sqrt252 sample-std Sharpe; no comparison to official seven-round sqrt1764 metrics','Observed native hourly marks lack certified timing/adjustment/publication version','Incomplete label origins held unchanged in native calendar; retrospective label-complete population','Fees are exact post-fee NAV accounting; allocation objective may use surrogate cost']}
