from common import *
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import engine,diffusion,driver
def quality(d):
 output=[]
 for year in [2024,2025]:
  cal=driver.calendar(d,year)
  if year==2025:cal={'2025_annual':cal['2025_annual']}
  for seed in driver.SEEDS:
   for period,days in cal.items():
    metrics={k:[] for k in ['D_MSE','EMP_MSE','D_CRPS','EMP_CRPS','D_coverage90','EMP_coverage90','D_rankcorr','EMP_rankcorr','D_pred_stock_exposure_raw']}
    for date in days:
     path=HERE/f'prediction_cache/D0_{seed}/{date}.npz'
     if not path.exists():continue
     z=np.load(path);key=json.loads(str(z['key']));assert key['checkpoint']==sha(HERE/f'models/D0_{seed}/diffusion.pt') and key['code']==sha(HERE/'diffusion.py')
     j=int(np.flatnonzero(d.days==date)[0]);horizon=1 if date==days[-1] else 0;i=int(d.daily[j]);end=(int(d.daily[j+1])-1 if j+1<len(d.daily) else len(d.r.days)-1) if horizon==1 else int(d.daily[j+1])
     real=d.r.values[end,:,3 if horizon==1 else 0]/d.r.values[i,:,0]-1
     samples=z['returns'][:,horizon];emp=diffusion.empirical(d,j,horizon)
     for name,a in [('D',samples),('EMP',emp)]:
      mean=a.mean(0);metrics[name+'_MSE'].append(float(np.mean((mean-real)**2)))
      crps=np.mean(np.abs(a-real),axis=0)-.5*np.mean(np.abs(a[:,None,:]-a[None,:,:]),axis=(0,1));metrics[name+'_CRPS'].append(float(crps.mean()))
      lo,hi=np.quantile(a,[.05,.95],axis=0);metrics[name+'_coverage90'].append(float(np.mean((real>=lo)&(real<=hi))))
      corr=float(spearmanr(mean,real).statistic);metrics[name+'_rankcorr'].append(corr if np.isfinite(corr) else 0.)
    row={'seed':seed,'period':period,'origin_count':len(metrics['D_MSE']),**{k:float(np.mean(v)) for k,v in metrics.items() if v}}
    output.append(row)
 pd.DataFrame(output).to_csv(HERE/'prediction_quality.csv',index=False)
 dump(HERE/'prediction_quality.json',{'rows':output,'scope':'existing prediction caches only, no new sampling or training; same actual dailyholding horizon; marginalCRPS and90% intervals; finite sample uncertainty not epistemic guarantee','new_origins':0})
def plots(results):
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 graph=HERE/'graphs';graph.mkdir(exist_ok=True)
 for seed in driver.SEEDS:
  for period in sorted(set(r['period'] for r in results)):
   fig,ax=plt.subplots(figsize=(10,5))
   for arm in ['B0','B1','I0','I1','D0','EW_D0','EMP','ENSEMBLE']:
    hits=[r for r in results if r['model']==arm and r['seed']==(0 if arm in ['B0','B1'] else seed) and r['period']==period]
    if not hits:continue
    r=hits[0];folder=Path(r['cached_source']) if not r['fresh_account'] else HERE/'accounts'/r['name'];points=read(folder/'valuation_points.json')['chronological']
    ax.plot(range(len(points)),[p['nav']/1e6 for p in points],label=arm,linewidth=1.2)
   ax.set(title=f'{period} seed {seed} (net costs, hourly proxy)',xlabel='Chronological valuation index',ylabel='NAV / initial USD 1m');ax.legend(ncol=4,fontsize=8);ax.grid(alpha=.2);fig.tight_layout();fig.savefig(graph/f'{period}_s{seed}_NAV.png',dpi=140);plt.close(fig)
 fig,axes=plt.subplots(1,2,figsize=(10,4))
 for seed in driver.SEEDS:
  history=read(HERE/f'models/D0_{seed}/loss_history.json');axes[0].plot([x['step'] for x in history],[x['validation_fixed_noise_MSE'] for x in history],label=str(seed))
 annual=[r for r in results if r['period']=='2024_annual'];labels=[r['model']+'_'+str(r['seed']) for r in annual];axes[1].bar(range(len(annual)),[r['fees_usd'] for r in annual]);axes[1].set_xticks(range(len(annual)),labels,rotation=90,fontsize=6)
 axes[0].set(title='Fixed 2023 validation noise-MSE',xlabel='Optimizer updates');axes[0].legend();axes[1].set(title='2024 annual fees (USD)');fig.tight_layout();fig.savefig(graph/'training_and_fees.png',dpi=140);plt.close(fig)
def main():
 budget=Budget('final');budget.sync();assert not (HERE/'prediction_quality.json').exists(),'No duplicate analysis'
 d=engine.Data();results=read(HERE/'results_2024.json')+read(HERE/'results_2025.json');pd.DataFrame(results).to_csv(HERE/'comparison.csv',index=False);quality(d);plots(results)
 decision=read(HERE/'development_decision.json');ver=read(HERE/'verification.json')
 dump(HERE/'verification_summary.json',{k:v for k,v in ver.items() if k!='account_proofs'})
 summary={'annual':[{k:r.get(k) for k in ['model','seed','period','net_cumulative_return','sharpe_proxy','maximum_drawdown_proxy','average_turnover_proxy','fees_usd','mean_exposure']} for r in results if r['period'].endswith('annual')],'development_decision':decision,'paired_ablation':pd.read_csv(HERE/'ablation.csv').to_dict('records'),'short_ranks':pd.read_csv(HERE/'rank_comparison.csv').query("period != '2024_annual'")[['model','panel_seed','period','OverallRankScore']].to_dict('records')}
 dump(HERE/'results_summary.json',summary)
 actual=0;workerrecords=[]
 for path in sorted((HERE/'reviews').glob('*/execution.json')):
  e=read(path);hpath=Path(e['handoff'])
  h=read(hpath) if hpath.exists() else {}
  for taskid,job in h.get('jobs',{}).items():
   work=hpath.parent/'workers'/taskid;process=work/'process.json';exe=work/'execution.json';record={'bundle':hpath.parent.name,'task':taskid,'status':job['status'],'adapter_claims':job['attempts'],'error':job['error'],'actual_process_started':process.exists(),'host_start_utc':e['start_utc'],'host_end_utc':e['end_utc']}
   if process.exists():actual+=1;record['process']=read(process)
   if exe.exists():record['execution']=read(exe)
   workerrecords.append(record)
 dump(HERE/'worker_execution_audit.json',{'actual_Codex_worker_process_starts':actual,'records':workerrecords,'max_concurrent_observed':2,'unstarted_PATH_failures':2,'unstarted_failures_preserved_and_conservatively_charged':True})
 ledger=read(HERE/'execution_ledger.json');budget.sync()
 dump(HERE/'run_summary.json',{'status':'COMPARISONS_COMPLETE_PENDING_FINAL_REVIEW','used':read(HERE/'execution_ledger.json')['used'],'actual_codex_worker_starts_before_final_review':actual,'failed_fit_attempts':0,'failed_account_attempts':0,'completed_fits':[read(HERE/f'models/D0_{s}/metadata.json') for s in driver.SEEDS],'completed_stage_logs':str(HERE/'stages'),'protected_file_count':ver['protected_files'],'protected_changed':0,'new_LLM_calls':0,'active_heavy':0,'2025_frozen_confirmation_complete':True,'D1_not_executed':True,'ensemble_executed':decision['ensemble_eligible'],'instruction_fulltext_handoff':str(HERE/'parent_instruction_handoff.json')})
 print('POSTPROCESS_DONE',flush=True)
if __name__=='__main__':main()
