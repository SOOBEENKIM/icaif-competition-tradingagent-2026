"""Pure stored-output/raw-input verification; no model import, forward, fit or account engine."""
import hashlib,json,sys
from pathlib import Path
V=Path(__file__).resolve().parent;P=V.parents[1];sys.path.insert(0,str(P/'experiments/continuous_research_v4_20261003'));sys.path.insert(0,str(V))
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from corrected_comparison import DailyReplay
from chronos_diagnostic_v4 import tasks_for
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();C=V/'cycles/012_inverted_return_label_correction';cfg=json.loads((P/'experiments/continuous_research_v2_20261003/base_config.json').read_text());cfg['cutoff_before_open_minutes']=21;r=DailyReplay(cfg);tasks,excluded=tasks_for(r,'2023-07-01','2023-12-31');df=pd.read_csv(C/'diagnostics.csv');assert len(df)==126;errors=[]
for k,(i,j) in enumerate(tasks):
 meta=json.loads((C/'raw'/f'diagnostic_{k}.json').read_text());file=C/'raw'/f'diagnostic_{k}.npz';assert sha(file)==meta['file_sha256'];mu=np.load(file)['prediction'];assert mu.shape==(30,) and np.isfinite(mu).all() and (mu>-1).all();cut,_,h,reason=r.window(i,140);assert reason=='VALID' and (r.completions[h]<=cut).all();ident=meta['identity'];assert ident['input_sha256']==hashlib.sha256(r.values[h].tobytes()+r.labels[h].asi8.tobytes()).hexdigest();assert ident['mapping']==r.mapping(i,j,140) and ident['ticker_order']==r.symbols and ident['cutoff']==cut.isoformat();truth=r.target(i,j);pick=sorted(range(30),key=lambda z:(-mu[z],r.symbols[z]))[:10];actual=[spearmanr(mu,truth).statistic,truth[pick].mean()-truth.mean(),abs(mu-truth).mean(),(mu-truth).mean()];row=df.iloc[k];assert row.date==r.days[i];errors.extend(abs(np.array(actual)-row[['rank_ic','selected_minus_ew','mae','bias']].to_numpy(float)))
assert max(errors)<1e-12;fit=json.loads((C/'fit.json').read_text());assert sha(C/'checkpoint.pt')==fit['checkpoint_sha256'] and sha(C/'transform.npz')==fit['transform_sha256']
for name,end,start in [('train_identity','2022-09-30','2021-01-01'),('inner_identity','2022-12-31','2022-10-01')]:
 bound=pd.Timestamp(end+' 23:59:59').tz_localize(cfg['research_timezone']);lower=pd.Timestamp(start).tz_localize(cfg['research_timezone']);origins={}
 for m in fit[name]:
  assert lower<=pd.Timestamp(m['cutoff'])<=bound and pd.Timestamp(m['mapping']['endpoint_time'])<=bound and pd.Timestamp(m['assumed_label_available'])<=bound;origins.setdefault(m['mapping']['time'],[]).append(m)
 assert all(len(v)==2 for v in origins.values())
probe=json.loads((C/'causality.json').read_text());assert probe['status']=='PASS';l=json.loads((V/'science_ledger.json').read_text());cycle=[x for x in l['calls'] if x['cycle']==C.name];assert sum(x['kind']=='forecast_origin' for x in cycle)==154 and sum(x['kind']=='fit' for x in cycle)==1 and all(x['status'].startswith('COMPLETED') for x in cycle)
result={'status':'PASS_LOCAL_STORED_OUTPUT_RAW_MARKET_AUDIT','rows':126,'nextopen':125,'finalclose':1,'maximum_metric_error':float(max(errors)),'wholeorigin_purge_two_tasks_all30':True,'forecast_calls':154,'fits':1,'science_counts':l['actual_counts'],'model_reruns':0,'financial_engines':0,'scope':'local independent calculation from storedpointoutputs/originalprices; no modelrerun; separateexternalreviewboundedgeneratedoutputs/aggregates only'};(V/'local_verification/inverted_return_audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
