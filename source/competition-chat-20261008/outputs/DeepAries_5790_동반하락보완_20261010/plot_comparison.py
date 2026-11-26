from pathlib import Path
import os,json
ROOT=Path(__file__).resolve().parent
os.environ['MPLCONFIGDIR']=str(ROOT/'plot_cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as md
import numpy as np,pandas as pd

def main():
    variants=[('runtime_reference5680','Reference 5.680%','#64748b'),('runtime_tail100_sector0','Preserved 5.790%','#2563eb'),('runtime_graph_blend25_complete_features','Graph + input guard 4.605%','#a855f7')]
    fig,axs=plt.subplots(3,1,figsize=(11,8),sharex=True,gridspec_kw={'height_ratios':[1.3,1,1]})
    for variant,label,color in variants:
        p=ROOT/'experiments/15_sessions_one_round_cancelled'/variant;inp=json.loads((p/'metrics_input.json').read_text());points=inp['valuation_points'];ts=pd.to_datetime([v['as_of'] for v in points],utc=True);nav=np.array([v['nav'] for v in points]);ret=100*(nav/nav[0]-1);dd=100*(nav/np.maximum.accumulate(nav)-1)
        axs[0].plot(ts,ret,label=label,color=color,linewidth=1.7);axs[1].plot(ts,dd,color=color,linewidth=1.7)
        periods=inp['periods'];turn=np.cumsum([v['traded_notional']/v['nav_before'] for v in periods])*100;turn_times=pd.to_datetime([v['start_time'] for v in periods],utc=True);axs[2].step([turn_times[0]-pd.Timedelta(microseconds=1)]+list(turn_times),np.r_[0.,turn],color=color,where='post',linewidth=1.7)
    contract=json.loads((ROOT/'EXPERIMENT_CONTRACT.json').read_text());axs[0].axhline(contract['primary_return_floor']*100,color='#dc2626',linestyle=':',linewidth=1,label='Return floor 5.789769%');axs[1].axhline(-contract['maximum_drawdown_ceiling']*100,color='#dc2626',linestyle=':',linewidth=1);axs[2].axhline(contract['primary_turnover_ceiling']*104*100,color='#dc2626',linestyle=':',linewidth=1)
    for ax in axs:ax.grid(alpha=.16);ax.spines[['top','right']].set_visible(False)
    axs[0].set_ylabel('Net cumulative return (%)');axs[1].set_ylabel('Drawdown (%)');axs[2].set_ylabel('Cumulative traded / NAV (%)')
    axs[0].legend(loc='lower left',bbox_to_anchor=(0,1.01),frameon=False,fontsize=9,ncol=2);axs[2].set_ylim(0,105);axs[2].xaxis.set_major_formatter(md.DateFormatter('%b %d'));axs[2].set_xlabel('2026, UTC valuation timestamps')
    fig.suptitle('Common replay: preserved candidates and graph experiment',fontsize=14,y=.97);fig.text(.12,.018,'Same prices, cancelled missing-price round, 0.1% fee on buys/sells. Reused development data; no candidate passed all goals.',fontsize=8,color='#475569');fig.subplots_adjust(top=.86,bottom=.1,hspace=.15);fig.savefig(ROOT/'COMPARISON_CURVES.png',dpi=150);plt.close(fig)
if __name__=='__main__':main()
