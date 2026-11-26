"""Saved-account NAV figure; no strategy computation or financial account."""
import os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR',str(Path(__file__).resolve().parent/'matplotlib-cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from study import HERE,common

def main():
    fig,axes=plt.subplots(1,3,figsize=(14,4),sharey=True)
    for year,ax in zip((2024,2025,2026),axes):
        name=f'{year}_annual' if year<2026 else '2026_ytd'
        sources=[('v6 DIV',HERE.parent/'div_risk_overlay_v10_20261007/accounts'/f'BASE_20261005_{name}'),
            ('50% stock cap',HERE.parent/'div_risk_overlay_v10_20261007/accounts'/f'DIV_CAP_20261005_{name}'),
            ('Cash sleeve',HERE/'accounts'/f'SLEEVE_20261005_{name}')]
        for label,folder in sources:
            a=common.read(folder/'rounds.json')
            dates=[a[0]['time']]+[r['endpoint_time'] for r in a]
            ax.plot(pd.to_datetime(dates),np.r_[1e6,[r['end_nav'] for r in a]]/1e6,label=label,linewidth=1.3)
        ax.axhline(1,color='gray',linestyle='--',linewidth=.8,label='Cash')
        ax.set_title(str(year)+(' through Oct 6' if year==2026 else ''))
        ax.grid(alpha=.2);ax.tick_params(axis='x',rotation=30);ax.set_xlabel('Saved research date')
    axes[0].set_ylabel('NAV / initial NAV')
    axes[0].legend(fontsize=8)
    fig.suptitle('Seed05 | fees included | annual return falls as risk exposure falls',fontsize=12)
    fig.tight_layout();fig.savefig(HERE/'nav_seed05.png',dpi=150);plt.close(fig)
    print('SAVED NAV FIGURE',flush=True)
if __name__=='__main__':main()
