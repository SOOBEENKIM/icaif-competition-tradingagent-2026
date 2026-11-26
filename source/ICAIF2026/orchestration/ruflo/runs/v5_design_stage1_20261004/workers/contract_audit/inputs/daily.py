"""Different hypothesis: forecast actual daily holding returns, keep common hourly NAV scoring."""
import json,time,hashlib,gc,os,sys
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from scipy.stats import spearmanr
from replay import Replay,ROOT,EXP,NUMERIC,sha,dump
from models import infer,input_hash,OLD
from daily_portfolio import simulate_daily
import research as work

class DailyReplay(Replay):
 def mapping(self,i,endpoint,context):
  if isinstance(endpoint,tuple):
   j,field=endpoint;assert field=='close';m=super().mapping(i,int(j),context);m['endpoint_field']='close';m['endpoint_time']=self.completions[j].isoformat();return m
  return super().mapping(i,endpoint,context)
 def target(self,i,endpoint):
  if isinstance(endpoint,tuple):return self.values[endpoint[0],:,3]/self.values[i,:,0]-1
  return super().target(i,endpoint)
 def daily_block(self,info):
  idx=[int(np.flatnonzero(self.days==d)[0]) for d in info['dates']];last=int(info['indices'][-1]);return {'dates':info['dates'],'indices':idx,'next_endpoints':idx[1:]+[(last,'close')],'rounds':len(idx),'early_close_dates':info['early_close_dates'],'valuation_indices':info['indices'],'same_hourly_evaluation_grid':True}

def identity(model,revision,cfg):return {'model':model,'revision':revision,'context':140,'seed':cfg['seed'],'data_sha256':cfg['data_sha256'],'code':{x:sha(EXP/x) for x in ['replay.py','models.py','daily_horizon.py']},'task':'daily scheduled open to next scheduled open; final whole-day close','price_availability':'unconfirmed research clock','clock':{x:cfg[x] for x in ['research_timezone','assumed_bar_minutes','core_labels','early_close_dates','cutoff_before_open_minutes']}}
class DailyChronos:
 name='M1D';context=140
 def __init__(self,cfg):
  import torch
  from chronos import Chronos2Pipeline
  self.cfg=cfg;self.revision=cfg['public_checkpoints_pinned']['M1'];path=OLD/'cache/huggingface/models--autogluon--chronos-2-small/snapshots'/self.revision;self.device='mps' if torch.backends.mps.is_available() else 'cpu';expected=json.loads((OLD/'cache/M1_checkpoint.json').read_text())
  for name,h in expected['files'].items():assert sha(path/name)==h
  self.pipeline=Chronos2Pipeline.from_pretrained(str(path),device_map=self.device,torch_dtype=torch.float32);self.identity=identity(self.name,self.revision,cfg);self.identity.update({'channels':['open','close'],'quantile':.5,'cross_learning':False})
  dump(EXP/'cache/M1D_provenance.json',{'identity':self.identity,'device':self.device,'source_weights':str(path),'weights_hashes_verified':True,'no_finetuning':True})
 def predict(self,r,tasks):
  import torch
  arrays=[];maps=[]
  for i,j in tasks:
   _,_,h,reason=r.window(i,140);assert reason=='VALID';maps.append(r.mapping(i,j,140))
   for ticker in range(30):arrays.append(torch.tensor(r.values[h,ticker][:,[0,3]].T.copy(),dtype=torch.float32))
  pred=self.pipeline.predict(arrays,prediction_length=max(x['prediction_length'] for x in maps),context_length=140,batch_size=120,cross_learning=False);qi=list(self.pipeline.quantiles).index(.5);result=[]
  for pos,m in enumerate(maps):
   mu=[];ep=[]
   for ticker in range(30):
    a=pred[pos*30+ticker].detach().cpu().numpy();start=a[0,qi,m['current_open_forecast_offset']];end=a[1 if m['endpoint_field']=='close' else 0,qi,m['endpoint_forecast_offset']];assert start>0 and end>0 and np.isfinite(start) and np.isfinite(end);mu.append(float(end/start-1));ep.append([float(start),float(end)])
   result.append((np.array(mu),ep))
  return result
class DailyTree:
 name='M3D';context=140
 def __init__(self,r):
  from sklearn.compose import ColumnTransformer
  from sklearn.preprocessing import OneHotEncoder
  from sklearn.pipeline import Pipeline
  from sklearn.ensemble import HistGradientBoostingRegressor
  import sklearn
  self.revision=f'sklearn-{sklearn.__version__}-daily_and_final_close-HistGB80-lr.05-leaves15-l2_10-minleaf100';self.identity=identity(self.name,self.revision,r.cfg);self.path=EXP/'cache/daily_tree.joblib';meta=self.path.with_suffix('.json')
  if meta.exists():info=json.loads(meta.read_text());assert info['identity']==self.identity and sha(self.path)==info['checkpoint_sha256'];self.pipeline=joblib.load(self.path);return
  begin=time.perf_counter();xs=[];ys=[];audit=[];days=[d for d in r.days_available if '2021-01-01'<=d<='2023-12-31']
  for daypos,day in enumerate(days):
   i=int(np.flatnonzero(r.days==day)[0]);last=int(np.flatnonzero(r.days==day)[-1]);endpoints=[(last,'close')]
   if daypos+1<len(days):endpoints.append(int(np.flatnonzero(r.days==days[daypos+1])[0]))
   for endpoint in endpoints:
    m=r.mapping(i,endpoint,140);truth=r.target(i,endpoint)
    if not m['input_valid'] or not np.isfinite(truth).all() or (r.values[i,:,0]<=0).any():continue
    assert pd.Timestamp(m['endpoint_time']).year<=2023;xs.append(r.features(i,endpoint,140));ys.append(truth);audit.append(m)
  x=pd.concat(xs,ignore_index=True);y=np.concatenate(ys);pre=ColumnTransformer([('numeric','passthrough',NUMERIC),('categorical',OneHotEncoder(categories=[r.symbols,[str(x) for x in range(1,8)],[str(x) for x in range(5)]],sparse_output=False,handle_unknown='error'),['ticker','round','weekday'])]);est=HistGradientBoostingRegressor(learning_rate=.05,max_iter=80,max_leaf_nodes=15,l2_regularization=10,min_samples_leaf=100,early_stopping=False,random_state=r.cfg['seed']);self.pipeline=Pipeline([('preprocessor',pre),('regressor',est)]);self.pipeline.fit(x,y);tmp=self.path.with_suffix('.partial');joblib.dump(self.pipeline,tmp);tmp.replace(self.path);pd.DataFrame(audit).to_csv(self.path.with_suffix('.samples.csv'),index=False);np.savez_compressed(self.path.with_suffix('.training.npz'),numeric=x[NUMERIC].to_numpy(),target=y)
  dump(meta,{'identity':self.identity,'checkpoint_sha256':sha(self.path),'train_start':'2021','train_end':'2023-12-31','samples':len(y),'daily_tasks':len(audit),'target_tasks':['open_to_next_daily_open','open_to_same_day_final_close'],'fit_seconds':time.perf_counter()-begin,'iterations':80,'early_stopping':False,'parameters':est.get_params()})
 def predict(self,r,tasks):return [(self.pipeline.predict(r.features(i,j,140)),None) for i,j in tasks]


def verify_daily(r,out,cfg):
 out=Path(out)
 if (out/'completion.json').exists():
  sealed=json.loads((out/'completion.json').read_text());assert all(sha(out/p)==h for p,h in sealed['artifact_hashes'].items());return
 d=pd.read_csv(out/'decisions.csv',keep_default_na=False);tr=pd.read_csv(out/'trades.csv');marks=pd.read_csv(out/'nav.csv');pts=pd.read_csv(out/'valuation.csv');periods=pd.read_csv(out/'periods.csv');held=pd.read_csv(out/'forecast_hold_periods.csv');pred=pd.read_csv(out/'predictions.csv');frozen=json.loads((out/'run_config.json').read_text());s=json.loads((out/'summary.json').read_text());params=frozen['parameters'];model=frozen['model'];rows={pd.Timestamp(x['time']):x for x in d.to_dict('records')};fills={pd.Timestamp(t):g.to_dict('records') for t,g in tr.groupby('time')} if len(tr) else {};quote=np.zeros(30);cash=cfg['initial_cash'];q=np.zeros(30);maxerr=0.;pre=[];errs=[];ics=[]
 # Independent raw arrays come from the existing independent raw Parquet reader, not Replay's array.
 v=work.V.v;labels=work.V.labels;completions=work.V.completions
 assert (pd.to_datetime(held.actual_holding_endpoint_time,utc=True)==pd.to_datetime(held.forecast_endpoint_time,utc=True)).all()
 for event in marks.to_dict('records'):
  i=int(event['index']);t=pd.Timestamp(event['time']);kind=event['kind'];px=v[i,:,3 if kind=='close' else 0];good=np.isfinite(px)&(px>0)
  if kind!='open_after':quote[good]=px[good]
  if kind in ['open_before','mark_only_open']:pre.append((t,cash+q@quote))
  if kind=='open_before':
   row=rows[t];assert t.strftime('%H:%M')=='09:30' and abs(cash-row['cash_before'])<1e-5 and abs(cash+q@quote-row['nav_before'])<1e-5;u=q*quote/row['nav_before'];assert np.allclose(u,json.loads(row['current_weights']),atol=1e-12)
   if row['mu']!='null':
    cache=json.loads((EXP/row['forecast_cache']).read_text());mu=np.array(json.loads(row['mu']));mapping=cache['mapping'];j=int(row['endpoint_index']);field=row['endpoint_field'];cut=t-pd.Timedelta(minutes=1);k=int(completions.searchsorted(cut,side='right'));h=np.arange(k-140,k)
    expected_time=completions[j] if field=='close' else labels[j];assert pd.Timestamp(row['endpoint_time'])==expected_time and mapping['first_forecast_index']==k and k+mapping['current_open_forecast_offset']==i and k+mapping['endpoint_forecast_offset']==j
    assert mapping['prediction_length']==j-k+1 and mapping['last_input_completion']==completions[h[-1]].isoformat() and completions[h[-1]]<=cut
    assert cache['input_sha256']==hashlib.sha256(v[h].tobytes()+labels[h].asi8.tobytes()).hexdigest() and np.array_equal(mu,cache['prediction_return'])
    truth=v[j,:,3 if field=='close' else 0]/v[i,:,0]-1;g=pred[pred.time==row['time']].set_index('ticker').reindex(cfg['symbols']);assert np.allclose(g.predicted_return,mu,atol=1e-14) and np.allclose(g.realized_return,truth,atol=1e-14)
    if model=='M1D':a=np.array(cache['forecast_endpoints'],np.float32);assert (a>0).all() and np.allclose(a[:,1]/a[:,0]-1,mu,atol=1e-14)
    chosen=sorted([a for a in range(30) if mu[a]>0],key=lambda a:(-mu[a],cfg['symbols'][a]))[:params['top_k']];target=np.zeros(30);target[chosen]=params['stock_budget']/params['top_k'];proposal=np.minimum((1-params['allocation_rate'])*u+params['allocation_rate']*target,params['target_cap']);
    if proposal.sum()>1:proposal/=proposal.sum()
    imp=float((proposal-u)@mu);feeapprox=params['gate_fee_rate']*abs(proposal-u).sum();expected=proposal if imp>feeapprox+params['cost_margin'] else (np.minimum(u,params['target_cap']) if (u>params['target_cap']).any() else None)
    assert np.allclose(proposal,json.loads(row['proposed_target']),atol=1e-12) and abs(imp-float(row['predicted_improvement']))<1e-12
    if expected is None:assert row['executed_target']=='null'
    else:assert np.allclose(expected,json.loads(row['executed_target']),atol=1e-12)
    errs.extend(abs(mu-truth));ics.append(float(spearmanr(mu,truth).statistic) if np.ptp(mu)>0 and np.ptp(truth)>0 else np.nan)
  elif kind=='open_after':
   row=rows[t];signed=fee=gross=0.
   for fill in fills.get(t,[]):
    a=cfg['symbols'].index(fill['ticker']);assert abs(fill['price']-px[a])<1e-10 and abs(q[a]-fill['shares_before'])<1e-8 and abs(fill['delta_shares']*px[a]-fill['signed_notional'])<1e-6 and abs(params['fee_rate']*fill['gross_notional']-fill['fee'])<1e-8;q[a]+=fill['delta_shares'];signed+=fill['signed_notional'];fee+=fill['fee'];gross+=fill['gross_notional']
   cash-=signed+fee;assert abs(cash-row['cash_after'])<1e-5 and np.allclose(q,json.loads(row['shares_after']),atol=1e-8) and abs(fee-row['fee'])<1e-7 and abs(gross-row['gross_notional'])<1e-5
   if row['executed_target']=='null':assert not fills.get(t,[]) and np.array_equal(np.array(json.loads(row['shares_before'])),np.array(json.loads(row['shares_after'])))
   else:assert np.allclose(q*px/(cash+q@quote),json.loads(row['executed_target']),atol=1e-12)
  value=cash+q@quote;maxerr=max(maxerr,abs(value-event['nav']));assert maxerr<1e-5 and cash>=-1e-5 and (q>=-1e-9).all()
 daily=marks[marks.daily_close];assert len(daily)==15 and set(pd.to_datetime(daily.raw_label,utc=True).dt.tz_convert(cfg['research_timezone']).dt.strftime('%Y-%m-%d'))==set(frozen['block']['dates'])
 assert len(periods)==len(pre)==len(frozen['block']['valuation_indices']) and len(held)==len(d)==15
 prevalues=np.array([x[1] for x in pre]);ends=np.r_[prevalues[1:],pts.nav.iloc[-1]];assert np.allclose(periods.nav_before,prevalues,atol=1e-8) and np.allclose(periods.nav_after_period,ends,atol=1e-8)
 assert np.allclose(held.nav_before,d.nav_before,atol=1e-8) and np.allclose(held.nav_after_holding,np.r_[d.nav_before.to_numpy()[1:],pts.nav.iloc[-1]],atol=1e-8)
 returns=ends/prevalues-1;sd=returns.std(ddof=1);metric={'net_cumulative_return':float(ends[-1]/cfg['initial_cash']-1),'sharpe_ratio':float(42*returns.mean()/sd) if sd>0 else 0.,'maximum_drawdown':float((1-pts.nav/pts.nav.cummax()).max()),'average_turnover':float((periods.gross_notional/prevalues).mean())};assert max(abs(s[m]-x) for m,x in metric.items())<1e-8
 assert abs(tr.fee.sum()-s['total_transaction_cost'])<1e-5 and abs(np.mean(errs)-s['prediction_mae'])<1e-12 and int(np.isfinite(ics).sum())==s['valid_ic_rounds']
 sys.path.insert(0,str(ROOT/'vendor/starter-kit'));from kit import evaluation
 kit=evaluation.evaluate({'periods':[{'nav_before':str(float(b)),'nav_after_period':str(float(z)),'traded_notional':str(float(n))} for b,z,n in zip(periods.nav_before,periods.nav_after_period,periods.gross_notional)],'valuation_points':[str(float(x)) for x in pts.nav]});names={'net_cumulative_return':'cumulative_return','sharpe_ratio':'sharpe_ratio','maximum_drawdown':'maximum_drawdown','average_turnover':'turnover'}
 for m,key in names.items():assert abs(metric[m]-float(kit['metrics'][key]))<1e-8
 dump(out/'validation.json',{'status':'PASS','max_nav_error_usd':maxerr,'daily_forecast_label_actual_holding_endpoints_match':True,'hourly_metric_grid_identical_to_references':True,'daily_close_all15days_included':True,'prediction_values_verified':len(pred),'decision_rounds':15,'evaluation_rounds':len(periods),'raw_ledger_and_constraints':True,'no_next_hour_forecast_mislabeled_daily':True,'independent_metric_and_kit_formula_pass':True,'actual_availability_verified':False});dump(out/'completion.json',{'status':'COMPLETED_VALIDATED','artifact_hashes':{p.name:sha(p) for p in out.iterdir() if p.is_file() and p.name!='completion.json' and not p.name.endswith('.partial')}})


def run_daily(cycle,blocks,variants,selection_phase='development'):
 d=work.register(cycle,'Forecast the actual daily holding horizon rather than suppress hourly trades with a next-hour signal; fixed common hourly evaluation preserves comparable Sharpe/MDD/turnover',variants,blocks,budget=3600,expected=120,changed=['scheduled rebalance first open only','new actual daily forecast/label endpoints','direct daily-return tree trained only2021~2023','all hourly NAV scoring grid remains fixed'],selection=work.C['independent_evaluation_gate'] if selection_phase!='development' else None)
 rows=[];refs=[]
 if selection_phase=='development':refs=work.baseline_rows(blocks)
 else:
  tasks=[(i,j) for x in blocks.values() for i,j in zip(x['indices'],x['next_endpoints'])]
  for name in ['B0','B1','M1']:
   cfg={**work.C,'candidate_id':name}
   if name=='M1':model=work.load_model('M1');pred=work.model_predictions(model,tasks)
   else:pred={}
   for b,info in blocks.items():out=work.register_run(d,name,cfg,b,info,pred);refs.append(work.read_summary(out))
   if name=='M1':work.release(model)
 models={};daily_blocks={b:work.R.daily_block(x) for b,x in blocks.items()};alltasks=[(i,j) for x in daily_blocks.values() for i,j in zip(x['indices'],x['next_endpoints'])]
 for name,var in variants.items():
  modelname=var['model']
  # Forecast cache shared across allocation policies; models loaded one at a time.
  model=DailyChronos(work.C) if modelname=='M1D' else DailyTree(work.R);pred=infer(model,work.R,alltasks,progress_callback=lambda x:work.state(phase='daily_horizon_inference',progress=x),budget_seconds=1800)
  cr=[];cfg={**work.C,**var,'candidate_id':name}
  for b,info in daily_blocks.items():
   out=d/'runs'/f'{name}_{b}';simulate_daily(work.R,modelname,pred,info,{**cfg,'block_id':b},out);verify_daily(work.R,out,cfg);cr.append(work.read_summary(out))
  rows+=cr;model=None;gc.collect()
 assessment=[];rankrows=[]
 for name in variants:a,rr=work.assess_variant([x for x in rows if x['candidate']==name],name,refs,blocks);assessment.append(a);rankrows+=rr
 pd.DataFrame(rankrows).to_csv(d/'fixed_quartet_ranks.csv',index=False);passed=[a for a in assessment if a['passed']];best=min(passed,key=lambda a:(a['mean_rank'],-a['mean_net_return'],a['worst_mdd'],a['candidate'])) if passed else None
 result={'assessments':assessment,'selected':best['candidate'] if best else None,'config':variants[best['candidate']] if best else None,'passed_development_gate':bool(best),'status':'PASS' if best else 'FAIL','phase':selection_phase,'daily_forecast_horizon':'next scheduled daily open / final day close','metric_grid':'full original retained hourly opens and daily closes','no_heldout_tuning':selection_phase!='development'};dump(d/'selection.json',result)
 work.close_cycle(d,refs+rows,result,'fresh frozen confirmation and2025 if eligible; otherwise a different hypothesis');return result


def main():
 work.C=json.loads((EXP/'base_config.json').read_text());work.R=DailyReplay(work.C);work.V=work.Independent(work.C)
 import torch;torch.set_num_threads(min(4,os.cpu_count() or 1))
 variants={'M1_daily_top10':{'model':'M1D','window':140,'cost_margin':.0002,'allocation_rate':1.,'top_k':10},'M1_daily_partial_top10':{'model':'M1D','window':140,'cost_margin':.0002,'allocation_rate':.25,'top_k':10},'M3_daily_top10':{'model':'M3D','window':140,'cost_margin':.0002,'allocation_rate':1.,'top_k':10},'M3_daily_partial_top10':{'model':'M3D','window':140,'cost_margin':.0002,'allocation_rate':.25,'top_k':10}}
 work.state(status='IN_PROGRESS',phase='different_daily_holding_task',current_cycle='10_daily_horizon',next_immediate_step='registered daily-horizon models and policies, with common hourly metric grid; development only')
 d=EXP/'cycles/10_daily_horizon'
 if (d/'completion.json').exists():selected=json.loads((d/'selection.json').read_text())
 else:selected=run_daily('10_daily_horizon',work.C['development_blocks'],variants)
 if not selected['passed_development_gate']:work.state(phase='daily_hypothesis_failed_development',next_immediate_step='choose further training/calibration task hypothesis; preserve all daily results');return
 reservation=json.loads((EXP/'assessment_reservation_round2.json').read_text());freeze={'selected':selected,'confirmation':reservation['confirmation'],'2025':reservation['2025'],'frozen_before_any_round2_assessment_values_or_inference':True,'prior_assessment_windows_not_retuned':True};dump(EXP/'daily_frozen_selection.json',freeze)
 frozen={'FROZEN_'+selected['selected']:selected['config']}
 if (EXP/'cycles/11_daily_confirmation/completion.json').exists():conf=json.loads((EXP/'cycles/11_daily_confirmation/selection.json').read_text())
 else:conf=run_daily('11_daily_confirmation',reservation['confirmation'],frozen,'confirmation')
 if conf['status']!='PASS':work.state(phase='daily_failed_confirmation_continue',next_immediate_step='different development hypothesis, do not tune round2 confirmation');return
 if (EXP/'cycles/12_daily_frozen2025/completion.json').exists():test=json.loads((EXP/'cycles/12_daily_frozen2025/selection.json').read_text())
 else:test=run_daily('12_daily_frozen2025',reservation['2025'],frozen,'2025')
 if test['status']=='PASS':work.state(status='GOAL_MET_PENDING_DELIVERY',phase='daily_frozen_passed_confirmation_and2025',selected_development_candidate=selected,next_immediate_step='final independent validation, source/causality/environment preservation and executable final-agent artifacts')
 else:work.state(phase='daily_failed_fresh2025_continue',next_immediate_step='different development hypothesis; do not tune fresh2025')
if __name__=='__main__':main()
