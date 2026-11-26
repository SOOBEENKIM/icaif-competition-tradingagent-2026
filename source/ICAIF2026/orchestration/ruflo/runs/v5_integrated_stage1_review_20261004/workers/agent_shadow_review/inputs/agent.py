"""Numeric/anonymous shadow risk interface. No network, auth or submission code."""
import hashlib,json,math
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
  asof=aware(snapshot['as_of'])
  if not snapshot['input_valid'] or not snapshot['account_valid']:return False
  for name in ['last_completed_at','last_available_at','account_asof','account_available_at']:
   if aware(snapshot[name])>asof:return False
  if (asof-aware(snapshot['account_available_at'])).total_seconds()>snapshot['max_account_age_seconds']:return False
  if (asof-aware(snapshot['last_completed_at'])).total_seconds()>snapshot['max_bar_age_seconds']:return False
  if not finite(snapshot['cash']) or snapshot['cash']<0:return False
  if len(snapshot['shares'])!=30 or not all(finite(q) and q>=0 for q in snapshot['shares']):return False
  return True
 except (KeyError,TypeError,ValueError):return False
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
 if not numeric_validated:return {'action':'HOLD_SHARES','weights':None,'reason':'NUMERIC_POLICY_UNVALIDATED'}
 if numeric_weights is None:return {'action':'HOLD_SHARES','weights':None,'reason':'NUMERIC_HOLD'}
 weights=validate_weights(numeric_weights)
 if not finite(numeric_cap) or not 0<=numeric_cap<=1:raise ValueError('numeric cap')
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
