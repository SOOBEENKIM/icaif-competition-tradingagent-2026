"""Numeric/anonymous shadow risk interface. No network, auth or submission code."""
import hashlib,json,math
from pathlib import Path
import numpy as np
from datetime import datetime,timezone
CAPS={'normal':1.,'cautious':.5,'defensive':.25}
REASONS={'BASELINE','HIGH_VOLATILITY','HIGH_CORRELATION','HIGH_CONCENTRATION','MODEL_UNCERTAINTY'}
PROMPT='Return only JSON risk_mode normal/cautious/defensive and reason_codes from BASELINE,HIGH_VOLATILITY,HIGH_CORRELATION,HIGH_CONCENTRATION,MODEL_UNCERTAINTY. Use only supplied anonymous numeric past-risk features. No tools, dates, asset names, weights, forecasts or extra fields.'
CONFIG={'candidate_model':'GPT-5-mini','verified_provider':None,'verified_model_revision':None,
 'timeout_seconds':30,'retries':0,'prompt_tokens_cap':2500,'output_tokens_cap':300,
 'paid_spend_cap_krw':0,'live_calls_enabled':False,'inference_settings':{},
 'prompt_sha256':hashlib.sha256(PROMPT.encode()).hexdigest()}
def finite(x):return type(x) in (int,float) and math.isfinite(x)
def canonical(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)
def sha(x):return hashlib.sha256(canonical(x).encode()).hexdigest()
def aware(x):
 t=datetime.fromisoformat(x)
 if t.tzinfo is None:raise ValueError('naive clock')
 return t.astimezone(timezone.utc)
def unique_pairs(pairs):
 d={}
 for k,v in pairs:
  if k in d:raise ValueError('duplicate JSON property')
  d[k]=v
 return d
def parse_response(raw):
 d=json.loads(raw,object_pairs_hook=unique_pairs,parse_constant=lambda _:(_ for _ in ()).throw(ValueError('nonfinite JSON')))
 if not isinstance(d,dict) or set(d)!={'risk_mode','reason_codes'}:raise ValueError('unknown response field')
 if d['risk_mode'] not in CAPS:raise ValueError('unknown risk mode')
 codes=d['reason_codes']
 if not isinstance(codes,list) or not 1<=len(codes)<=5 or any(not isinstance(x,str) for x in codes):raise ValueError('invalid reasons')
 if len(set(codes))!=len(codes) or not set(codes)<=REASONS:raise ValueError('unknown or duplicate reasons')
 return d
def validate_weights(weights):
 if not isinstance(weights,list) or len(weights)!=30:raise ValueError('requires30weights')
 if not all(finite(w) and 0<=w<=.3 for w in weights) or math.fsum(weights)>1.:raise ValueError('weight bounds')
 return weights
def snapshot_valid(snapshot):
 try:
  if type(snapshot['input_valid']) is not bool or type(snapshot['account_valid']) is not bool:return False
  if type(snapshot['round_number']) is not int or not 1<=snapshot['round_number']<=7:return False
  for field in ['max_account_age_seconds','max_bar_age_seconds']:
   if not finite(snapshot[field]) or snapshot[field]<0:return False
  asof=aware(snapshot['as_of'])
  if not snapshot['input_valid'] or not snapshot['account_valid']:return False
  for name in ['last_completed_at','last_available_at','account_asof','account_available_at']:
   if aware(snapshot[name])>asof:return False
  if (asof-aware(snapshot['account_available_at'])).total_seconds()>snapshot['max_account_age_seconds']:return False
  if aware(snapshot['account_asof'])>aware(snapshot['account_available_at']):return False
  if (asof-aware(snapshot['account_asof'])).total_seconds()>snapshot['max_account_age_seconds']:return False
  if (asof-aware(snapshot['last_completed_at'])).total_seconds()>snapshot['max_bar_age_seconds']:return False
  if not finite(snapshot['cash']) or snapshot['cash']<0:return False
  if len(snapshot['shares'])!=30 or not all(finite(q) and q>=0 for q in snapshot['shares']):return False
  tickers=snapshot['ticker_order']
  if not isinstance(tickers,list) or len(tickers)!=30 or len(set(tickers))!=30 or not all(isinstance(t,str) for t in tickers):return False
  bars=snapshot['bars']
  if not isinstance(bars,list) or len(bars)!=140:return False
  previous=None
  for bar in bars:
   completed=aware(bar['completed_at']);available=aware(bar['available_at'])
   if completed>asof or available>asof or available<completed or (previous and completed<=previous):return False
   previous=completed
   if bar['ticker_order']!=tickers or len(bar['close'])!=30 or not all(finite(x) and x>0 for x in bar['close']):return False
  if bars[-1]['completed_at']!=snapshot['last_completed_at'] or bars[-1]['available_at']!=snapshot['last_available_at']:return False
  if snapshot['input_sha256']!=sha({'as_of':snapshot['as_of'],'ticker_order':tickers,'bars':bars}):return False
  if not isinstance(snapshot['numeric_policy_sha256'],str) or len(snapshot['numeric_policy_sha256'])!=64:return False
  return True
 except (KeyError,TypeError,ValueError,OverflowError):return False
def anonymous_input(features):
 # Exact schema excludes all metadata, tickers, dates and extra fields by construction.
 allowed={'portfolio_volatility','mean_pairwise_correlation','base_gross_exposure','assets'}
 if set(features)!=allowed:raise ValueError('unknown risk input field')
 for key in allowed-{'assets'}:
  if not finite(features[key]):raise ValueError('nonfinite features')
 if not 0<=features['base_gross_exposure']<=1 or features['portfolio_volatility']<0 or not -1<=features['mean_pairwise_correlation']<=1:raise ValueError('risk feature range')
 assets=features['assets'];ids=[]
 if not isinstance(assets,list) or len(assets)!=30:raise ValueError('requires30anonymousassets')
 for a in assets:
  if set(a)!={'asset_id','base_weight','current_weight','return_volatility','model_uncertainty'}:raise ValueError('unknown asset field')
  ids.append(a['asset_id'])
  if any(not finite(a[k]) or a[k]<0 for k in set(a)-{'asset_id'}):raise ValueError('asset feature range')
  if a['base_weight']>.3 or a['current_weight']>1:raise ValueError('asset weight')
 if ids!=[f'S{i:02}' for i in range(30)]:raise ValueError('anonymous ordering/duplicates')
 return json.loads(canonical(features))
def action(snapshot,numeric_weights,numeric_validated,numeric_cap=1.,raw_response=None,provider_error=False):
 if not snapshot_valid(snapshot):return {'action':'HOLD_SHARES','weights':None,'reason':'INPUT_OR_ACCOUNT_INVALID'}
 if snapshot['round_number']!=1:return {'action':'HOLD_SHARES','weights':None,'reason':'INTENTIONAL_R2_R7_NO_SUBMISSION'}
 if type(numeric_validated) is not bool or not numeric_validated:return {'action':'HOLD_SHARES','weights':None,'reason':'NUMERIC_POLICY_UNVALIDATED'}
 if numeric_weights is None:return {'action':'HOLD_SHARES','weights':None,'reason':'NUMERIC_HOLD'}
 try:weights=validate_weights(numeric_weights)
 except (ValueError,TypeError):return {'action':'HOLD_SHARES','weights':None,'reason':'NUMERIC_SCHEMA_INVALID'}
 if not finite(numeric_cap) or not 0<=numeric_cap<=1:return {'action':'HOLD_SHARES','weights':None,'reason':'NUMERIC_CAP_INVALID'}
 # Even malformed response/timeout leaves the validated numeric path intact.
 mode=None;reason='NUMERIC_FALLBACK'
 if raw_response is not None and not provider_error:
  try:mode=parse_response(raw_response)['risk_mode'];reason='SHADOW_RISK_MODE'
  except (ValueError,TypeError):pass
 cap=min(numeric_cap,CAPS[mode]) if mode else numeric_cap
 exposure=math.fsum(weights);scale=min(1.,cap/exposure) if exposure else 1.
 result=[math.floor(w*scale*1e12)/1e12 for w in weights]
 validate_weights(result)
 return {'action':'TARGET_WEIGHTS','weights':result,'reason':reason,'exposure_cap':cap,'risk_mode':mode}

def derive_anonymous_risk(snapshot,weights):
 if not snapshot_valid(snapshot):raise ValueError('invalid asof input')
 weights=validate_weights(weights)
 px=np.asarray([b['close'] for b in snapshot['bars']],dtype=float)
 returns=px[1:]/px[:-1]-1;vol=returns.std(axis=0,ddof=1)
 corr=np.corrcoef(returns,rowvar=False)
 # Constant series correlations are undefined: use neutral0offdiagonal, retain explicit numericquality upstream.
 corr=np.nan_to_num(corr,nan=0.);np.fill_diagonal(corr,1.)
 cash=float(snapshot['cash']);q=np.array(snapshot['shares']);nav=cash+float(q@px[-1])
 if nav<=0:raise ValueError('nonpositive account NAV')
 current=q*px[-1]/nav
 features={'portfolio_volatility':float(np.std(returns@np.array(weights),ddof=1)),
  'mean_pairwise_correlation':float(corr[np.triu_indices(30,1)].mean()),
  'base_gross_exposure':float(math.fsum(weights)),
  'assets':[{'asset_id':f'S{i:02}','base_weight':float(weights[i]),'current_weight':float(current[i]),
   'return_volatility':float(vol[i]),'model_uncertainty':0.} for i in range(30)]}
 # model_uncertainty0 is a fixture placeholder, not estimated forecast confidence.
 payload=anonymous_input(features)
 if abs(math.fsum(a['base_weight'] for a in payload['assets'])-payload['base_gross_exposure'])>1e-12:raise ValueError('exposure linkage')
 return payload

def shadow_record(snapshot,weights,validated,numeric_cap=1.,raw_response=None,error=None):
 if weights is None or not snapshot_valid(snapshot) or type(validated) is not bool or not validated or snapshot['round_number']!=1:
  return {'status':'NO_LLM_REQUEST','action':action(snapshot,weights,validated,numeric_cap)}
 payload=derive_anonymous_risk(snapshot,weights)
 manifest={'schema_version':'shadow-risk-v2','provider':'fixture_no_API','model_revision':'fixture-risk-mode-v1',
  'agent_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'prompt_sha256':CONFIG['prompt_sha256'],
  'inference_settings':CONFIG['inference_settings'],'snapshot_sha256':sha(snapshot),
  'numeric_policy_sha256':snapshot['numeric_policy_sha256'],'numeric_weights_sha256':sha(weights),
  'numeric_cap':numeric_cap,'payload_sha256':sha(payload),'timeout':30,'retry':0,
  'input_token_limit':2500,'output_token_limit':300,'quality':'model_uncertainty_zero_is_fixture_placeholder'}
 body={'manifest':manifest,'request_digest':sha(manifest),'payload':payload,
  'raw_response':raw_response,'provider_error':error,
  'action':action(snapshot,weights,validated,numeric_cap,raw_response,provider_error=error is not None)}
 return {'status':'SHADOW_FIXTURE_ONLY','body':body,'body_sha256':sha(body),'actual_API_calls':0}

def replay_shadow(record,snapshot,weights,validated,numeric_cap=1.):
 if record.get('status')!='SHADOW_FIXTURE_ONLY' or sha(record['body'])!=record['body_sha256']:raise ValueError('cache artifact mismatch')
 expected=shadow_record(snapshot,weights,validated,numeric_cap,record['body']['raw_response'],record['body']['provider_error'])
 if expected!=record:raise ValueError('input/model/prompt/settings/cache mismatch')
 return expected['body']['action']
