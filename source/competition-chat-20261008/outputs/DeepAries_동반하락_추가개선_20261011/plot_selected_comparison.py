from pathlib import Path
import os,json,numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'plot_cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt,matplotlib.dates as dates
scenario='15_sessions_one_round_cancelled'
variants=[('runtime_reference5680','5.680% reference','#8a95a6'),('runtime_tail100_sector0','Preserved 5.790%','#d18c25'),('runtime_partial_add50_conviction_reserve2','Selected 6.020%','#147766')]
fig,axes=plt.subplots(3,1,figsize=(11,9),sharex=True)
for v,label,color in variants:
 d=json.loads((ROOT/'experiments'/scenario/v/'metrics_input.json').read_text());t=pd.to_datetime([p['as_of'] for p in d['valuation_points']],utc=True).tz_convert('America/New_York');n=np.array([p['nav'] for p in d['valuation_points']]);axes[0].plot(t,(n/n[0]-1)*100,label=label,color=color,linewidth=2);axes[1].plot(t,(n/np.maximum.accumulate(n)-1)*100,color=color,linewidth=2);p=d['periods'];axes[2].step(pd.to_datetime([x['start_time'] for x in p],utc=True).tz_convert('America/New_York'),np.cumsum([x['traded_notional']/x['nav_before'] for x in p])*100,color=color,where='post',linewidth=2)
axes[0].axhline(5.789768548,color='#555',ls=':',lw=1);axes[1].axhline(-1.304,color='#ac4550',ls='--',lw=1);axes[2].axhline(104*.009233445588129737*100,color='#ac4550',ls='--',lw=1)
for axis,y in zip(axes,['Net return (%)','Drawdown (%)','Cumulative turnover (%)']):axis.set_ylabel(y);axis.grid(alpha=.2);axis.spines[['top','right']].set_visible(False)
axes[0].legend(loc='upper left',ncol=3,frameon=False);axes[2].set_xlabel('U.S. Eastern time | Sep 17 - Oct 7, 2026');axes[2].xaxis.set_major_locator(dates.DayLocator(interval=4));axes[2].xaxis.set_major_formatter(dates.DateFormatter('%m-%d',tz='America/New_York'))
fig.suptitle('Same prices and fees: return, drawdown and executed volume',fontsize=15,y=.98);fig.text(.5,.948,'Retrospective reused development | 104 common periods | 0.1% buy + sell fee',ha='center',fontsize=10,color='#555')
fig.subplots_adjust(top=.91,hspace=.23,bottom=.09);fig.savefig(ROOT/'SELECTED_COMPARISON.png',dpi=160)
