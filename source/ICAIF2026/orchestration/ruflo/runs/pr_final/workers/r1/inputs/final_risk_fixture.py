from common import *
import numpy as np,json
import engine,models
from qwen import Qwen
b=Budget('final','final_risk_fixture')
d=engine.Data('2023-12-31');train=d.valid&(d.days<='2023-12-31');p90=float(np.quantile(d.market[train,0],.9));eligible=np.flatnonzero(d.valid&np.char.startswith(d.days,'2024')&(d.market[:,0]>p90))
if not len(eligible):
 dump(HERE/'final_risk_fixture_result.json',{'status':'UNCONFIRMED_NO_ELIGIBLE_VALID_2024_HIGH_VOL_INPUT','actual_calls':0,'settings_or_selection_changed':False});sys.exit(0)
j=int(eligible[np.argmax(d.market[eligible,0])]);pol=models.load_base(d,'ppo_20261004');b.reserve_forwards(1);b.use('forwards');obs=d.obs(j,1e6,np.zeros(30));target=pol.target(obs,d.market_scaled[j]);payload=dict(zip(('mean_hourly_volatility','average_pairwise_correlation','mean_stock_return_last_35_bars'),map(float,d.market[j])));payload.update(largest_target_stock_weight=float(max(target)),numeric_target_total_stock_weight=float(sum(target)),current_cash_fraction_at_last_completed_prices=1.)
dump(HERE/'final_risk_fixture_registration.json',{'purpose':'operational reactivity check of ALREADY FROZEN old/new prompts, not development selection or additional prompt','selected_by':'highest valid past-only 2024 hourly volatility above trainp90; no NAV/outcomes used','day':str(d.days[j]),'initial_train_cutoff':d.cutoff,'actual_generation_calls_max':2,'charged_attempts_max':3,'injected_failure_attempt_max':1,'final_reserve_phase':True,'development_window_calls_remain_120':True,'final_strategy_remains_numeric_regardless_reply':True,'prompt_settings_unchanged':True})
llm=Qwen(b,'old',d);replies=[]
for v in ['old','new']:
 llm.variant=v;llm.calls=0;answer=llm.query(payload,j);replies.append({'variant':v,'status':answer['status'],'raw_response':answer['raw_response'],'parsed':answer.get('parsed'),'elapsed_seconds':answer['elapsed_seconds']})
dump(HERE/'final_risk_fixture_result.json',{'status':'COMPLETED','day':str(d.days[j]),'actual_calls':2,'volatility':float(d.market[j,0]),'training_p90':p90,'risk_threshold_crossed':True,'replies':replies,'settings_or_selection_changed':False,'no_financial_replay_account':True})

# One charged synthetic failure tests the actual query exception-to-fallback branch.
llm.variant='old'
def injected_failure(*args,**kwargs):raise TimeoutError('injected local fixture')
llm.model.generate=injected_failure
fault=llm.query(payload,j);assert fault['status']=='NUMERIC_FALLBACK' and fault['generation_error']=='TimeoutError';assert engine._cap(fault) is None
fault.update(actual_local_inference=False,injected_failure_fixture=True,no_generated_tokens=True)
dump(HERE/'qwen_calls'/b.cycle/f'old_{llm.calls:04}.json',fault)
dump(HERE/'generation_failure_fixture.json',{'status':'PASS','budget_charged_attempts':1,'real_generation_calls':0,'actual_query_error_to_numeric_fallback':True,'stock_target_unchanged_when_cap_is_none':True,'settings_and_final_selection_unchanged':True})
