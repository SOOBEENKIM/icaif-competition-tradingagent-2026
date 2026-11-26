"""Decision-day signal uses strictly previous completed daily closes only."""
import numpy as np
import pandas as pd

PARAMS={'vol_window':20,'trend_window':20,'drawdown_window':60,'vol_target_annual':.10,
        'drawdown_exit':.10,'drawdown_reentry':.05,'reentry_cap_step':.25,
        'negative_trend_cap':.50,'exit_requires_negative_trend_and_high_vol':True}

def close_matrix(times,quotes):
    dates=np.array([str(t)[:10] for t in times]);days=np.unique(dates)
    c=np.array([quotes[np.flatnonzero(dates==d)[-1],:,3] for d in days])
    # Carry at most one completed day for signal construction only; execution uses raw prices.
    c=pd.DataFrame(c,index=days).ffill(limit=1).to_numpy()
    return days,c

def compute(days,closes):
    ret=np.full(len(days),np.nan)
    for j in range(1,len(days)):
        if np.isfinite(closes[j-1:j+1]).all():ret[j]=np.mean(closes[j]/closes[j-1]-1)
    result={};risk_off=False;previous_cap=1.
    for j,d in enumerate(days):
        # slices stop BEFORE j: current day's close/open/future labels are excluded.
        hist=ret[max(0,j-60):j]
        valid=len(hist)==60 and np.isfinite(hist).all()
        if not valid:
            result[str(d)]={'valid':False,'binary_cap':1.,'scaled_cap':1.,'signal_end':str(days[j-1]) if j else None}
            continue
        volatility=float(np.std(hist[-20:],ddof=1)*np.sqrt(252))
        trend=float(np.prod(1+hist[-20:])-1)
        levels=np.r_[1.,np.cumprod(1+hist)];dd=float(1-levels[-1]/levels.max())
        danger=dd>=.10 or (trend<=0 and volatility>.10)
        recovered=trend>0 and dd<.05
        if danger:risk_off=True
        elif risk_off and recovered:risk_off=False
        vol_cap=min(1.,.10/max(volatility,1e-12))
        dd_cap=float(np.clip(1-dd/.10,0,1))
        raw_cap=min(vol_cap,dd_cap,.5 if trend<=0 else 1.)
        cap=min(raw_cap,previous_cap+.25);previous_cap=cap
        result[str(d)]={'valid':True,'signal_end':str(days[j-1]),'last_daily_return':float(hist[-1]),
            'trend20':trend,'vol20_annual':volatility,'drawdown60':dd,'danger':bool(danger),
            'recovered':bool(recovered),'binary_cap':0. if risk_off else 1.,
            'scaled_cap':float(cap),'vol_cap':vol_cap,'drawdown_cap':dd_cap}
    return result
