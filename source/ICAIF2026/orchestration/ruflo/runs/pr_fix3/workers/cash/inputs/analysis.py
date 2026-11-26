from common import *
import numpy as np,pandas as pd
METRICS={'net_cumulative_return':False,'sharpe_proxy':False,'maximum_drawdown_proxy':True,'average_turnover_proxy':True}
def technical(rows):
 try:
  review=json.loads((HERE/'code_review_approved.json').read_text());verify=json.loads((HERE/'independent_verification.json').read_text())
  if review['status']!='APPROVED' or verify['status']!='PASS':return False
  if any(sha(HERE/n)!=h for n,h in review['code'].items()):return False
  proofs={p['account']:p for p in verify['account_proofs']}
  for row in rows.to_dict('records'):
   p=proofs.get(row['name'])
   if row.get('technical_check')!='PASS' or row.get('status')!='COMPLETE' or p is None:return False
   if p['ledger_sha256']!=sha(HERE/'accounts'/row['name']/'rounds.json') or p['engine_sha256']!=sha(HERE/'engine.py'):return False
  return True
 except (OSError,KeyError,ValueError):return False

def panels(frame):
 out=[]
 for row in frame.to_dict('records'):
  if row['model'] in ['B0','B1'] or row.get('status') not in ['PASS','COMPLETED','COMPLETE']:continue
  sub=frame[(frame.period==row['period'])&frame.model.isin(['B0','B1'])]
  if len(sub)!=2:continue
  panel=pd.DataFrame(sub.to_dict('records')+[row]);ranks=np.stack([panel[k].rank(ascending=v,method='average').to_numpy() for k,v in METRICS.items()],axis=1).mean(axis=1)
  names=panel.model.tolist();row=dict(row,local_mean_rank=float(ranks[-1]),B1_mean_rank=float(ranks[names.index('B1')]),B0_mean_rank=float(ranks[names.index('B0')]),rank_panel='B0,B1,candidate');out.append(row)
 return pd.DataFrame(out)
def collect():
 rows=[]
 for p in (HERE/'accounts').glob('*/summary.json'):
  d=json.loads(p.read_text())
  if 'model' in d and 'period' in d:rows.append(d)
 frame=pd.DataFrame(rows);frame.to_csv(HERE/'comparison.csv',index=False)
 if not frame.empty:panels(frame).to_csv(HERE/'local_ranks.csv',index=False)
 return frame
def qualify(frame,year=2024):
 rank=panels(frame);rows=[]
 base=frame[(frame.model=='B1') & frame.period.str.startswith(str(year))]
 annual=base[base.period==f'{year}_annual'].iloc[0];windows=base[base.period!=f'{year}_annual']
 for model in rank.model.unique():
  x=rank[(rank.model==model)&(rank.seed==20261004)&rank.period.str.startswith(str(year))]
  a=x[x.period==f'{year}_annual'];w=x[x.period!=f'{year}_annual']
  if len(a)!=1 or len(w)!=4:continue
  a=a.iloc[0];second=frame[(frame.model==model)&(frame.seed==20261005)&(frame.period==f'{year}_annual')]
  checks={'technical':technical(frame[(frame.model==model)&frame.period.str.startswith(str(year))]),'annual_return':bool(a.net_cumulative_return>=annual.net_cumulative_return+.001),'annual_sharpe':bool(a.sharpe_proxy>=annual.sharpe_proxy-.1),'annual_mdd':bool(a.maximum_drawdown_proxy<=annual.maximum_drawdown_proxy+.01),'window_return':bool(w.net_cumulative_return.mean()>=windows.net_cumulative_return.mean()),'window_rank':bool((w.local_mean_rank<w.B1_mean_rank).sum()>=3),'secondary_seed':year==2025 or (len(second)==1 and second.iloc[0].net_cumulative_return>=annual.net_cumulative_return)}
  rows.append({'model':model,'year':year,'qualified':all(checks.values()),'checks':checks,'window_rank_mean':float(w.local_mean_rank.mean()),'better_rank_windows':int((w.local_mean_rank<w.B1_mean_rank).sum()),'annual_return':float(a.net_cumulative_return),'annual_mdd':float(a.maximum_drawdown_proxy),'annual_turnover':float(a.average_turnover_proxy)})
 rows.sort(key=lambda x:(not x['qualified'],x['window_rank_mean'],-x['annual_return'],x['annual_mdd'],x['annual_turnover']))
 dump(HERE/f'qualification_{year}.json',rows);return rows
def overlay_adopt(frame,model,parent,year=2024):
 r=panels(frame);x=r[(r.model==model)&(r.seed==20261004)&r.period.str.startswith(str(year))&~r.period.str.endswith('annual')];p=r[(r.model==parent)&(r.seed==20261004)&r.period.str.startswith(str(year))&~r.period.str.endswith('annual')]
 assert len(x)==len(p)==4
 return {'candidate':model,'parent':parent,'rank_improved':bool(x.local_mean_rank.mean()<p.local_mean_rank.mean()),'return_limit':bool(x.net_cumulative_return.mean()>=p.net_cumulative_return.mean()-.001),'mdd_limit':bool(x.maximum_drawdown_proxy.mean()<=p.maximum_drawdown_proxy.mean()+.01),'adopt':bool(technical(frame[frame.model.isin([model,parent])]) and x.local_mean_rank.mean()<p.local_mean_rank.mean() and x.net_cumulative_return.mean()>=p.net_cumulative_return.mean()-.001 and x.maximum_drawdown_proxy.mean()<=p.maximum_drawdown_proxy.mean()+.01),'rank_delta':float(x.local_mean_rank.mean()-p.local_mean_rank.mean()),'return_delta':float(x.net_cumulative_return.mean()-p.net_cumulative_return.mean()),'mdd_delta':float(x.maximum_drawdown_proxy.mean()-p.maximum_drawdown_proxy.mean())}
def plots():
 import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 for year in [2024,2025]:
  for period in [f'{year}_annual']+[f'{year}_{m:02}' for m in [1,4,7,10]]:
   fig,ax=plt.subplots(figsize=(11,5));n=0
   for p in (HERE/'accounts').glob('*/summary.json'):
    d=json.loads(p.read_text())
    if d.get('period')!=period or d.get('seed') not in [0,20261004]:continue
    mark=p.parent/'valuation_points.csv'
    if not mark.exists():continue
    f=pd.read_csv(mark);ax.plot(pd.to_datetime(f.time,utc=True),f.nav,label=d['model']);n+=1
   if n:ax.legend(fontsize=7);ax.set_title(period+' — local hourly proxy, net of fees');ax.grid(alpha=.2);fig.tight_layout();fig.savefig(HERE/(period+'_NAV.png'),dpi=150)
   plt.close(fig)
if __name__=='__main__':collect();plots()
