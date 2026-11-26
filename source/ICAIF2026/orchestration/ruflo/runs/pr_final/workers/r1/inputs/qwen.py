from common import *
import numpy as np,torch
CAPS={'normal':1.,'cautious':.5,'defensive':.25}
REASONS={'BASELINE','HIGH_VOLATILITY','HIGH_CORRELATION','HIGH_CONCENTRATION','NEGATIVE_TREND'}
# Exact pilot system prompt preserved for the OLD comparison.
import ast
_tree=ast.parse((PROTOTYPE/'local_agent.py').read_text())
OLD=next(ast.literal_eval(x.value) for x in _tree.body if isinstance(x,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='RISK_PROMPT' for t in x.targets))
NEW=OLD+'''\nAll volatility and returns are raw fractions: 0.01 means one percent. Correlation ranges -1 to +1. Additional historical_reference values are medians and 90th percentiles fit only on completed fitting-period market observations (2021-2023 development; 2021-2024 frozen refit). Compare current risk to that past reference; use cautious if volatility exceeds its training 90th percentile, or correlation exceeds its training 90th percentile and 35-bar broad return is negative. Use defensive if both conditions hold and negative broad return magnitude exceeds 3 percent. Otherwise normal is appropriate. These fixed rules are research risk hypotheses, not forecasts. Do not change mode just to differ from normal. Cash/exposure values are fractions; maximum position is a single stock. Return only the specified JSON.'''
def parse(raw):
 def pairs(xs):
  d={}
  for k,v in xs:
   if k in d:raise ValueError('duplicate key')
   d[k]=v
  return d
 d=json.loads(raw,object_pairs_hook=pairs,parse_constant=lambda _:(_ for _ in ()).throw(ValueError('nonfinite')))
 if type(d)!=dict or set(d)!= {'risk_mode','reason_codes'} or d['risk_mode'] not in CAPS:raise ValueError('bad mode/keys')
 c=d['reason_codes']
 if type(c)!=list or not 1<=len(c)<=3 or not all(type(x)==str and x in REASONS for x in c) or len(set(c))!=len(c):raise ValueError('bad codes')
 return d
class Qwen:
 def __init__(self,budget,variant,data):
  manifest=json.loads((PROTOTYPE/'qwen_model_manifest.json').read_text())
  assert manifest['revision']=='c1899de289a04d12100db370d81485cdf75e47ca'
  for item in manifest['files']:
   assert (PROTOTYPE/'qwen3'/item['name']).stat().st_size==item['size'] and sha(PROTOTYPE/'qwen3'/item['name'])==item['sha256'],'QWEN_FILE_IDENTITY_MISMATCH'
  self.verified_manifest_sha256=sha(PROTOTYPE/'qwen_model_manifest.json')
  from transformers import AutoTokenizer,AutoModelForCausalLM
  self.budget=budget;self.variant=variant;self.data=data;self.calls=0
  self.tokenizer=AutoTokenizer.from_pretrained(PROTOTYPE/'qwen3',local_files_only=True,trust_remote_code=False)
  self.model=AutoModelForCausalLM.from_pretrained(PROTOTYPE/'qwen3',local_files_only=True,trust_remote_code=False,dtype=torch.float32).eval()
  tr=np.array([d<=data.cutoff for d in data.days])&data.valid
  m=data.market[tr];self.reference={'mean_hourly_volatility_median':float(np.median(m[:,0])),'mean_hourly_volatility_p90':float(np.quantile(m[:,0],.9)),'average_pairwise_correlation_median':float(np.median(m[:,1])),'average_pairwise_correlation_p90':float(np.quantile(m[:,1],.9))}
 def query(self,payload,j):
  from transformers import StoppingCriteria,StoppingCriteriaList
  self.budget.use('qwen');self.calls+=1
  if self.variant=='new':payload=dict(payload,historical_reference=self.reference)
  messages=[{'role':'system','content':OLD if self.variant=='old' else NEW},{'role':'user','content':json.dumps(payload,sort_keys=True)}]
  text=self.tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
  inputs=self.tokenizer(text,return_tensors='pt');start=time.monotonic()
  class Deadline(StoppingCriteria):
   def __call__(self,input_ids,scores,**kwargs):return time.monotonic()-start>90
  torch.manual_seed(20261004+self.calls)
  generation_error=None
  try:
   with torch.inference_mode():out=self.model.generate(**inputs,max_new_tokens=160,do_sample=False,stopping_criteria=StoppingCriteriaList([Deadline()]))
   raw=self.tokenizer.decode(out[0,inputs['input_ids'].shape[-1]:],skip_special_tokens=True).strip()
  except Exception as exc:
   raw='';generation_error=type(exc).__name__
  elapsed=time.monotonic()-start
  record={'request':messages,'input_sha256':hashlib.sha256(text.encode()).hexdigest(),'raw_response':raw,'elapsed_seconds':elapsed,'actual_local_inference':True,'actual_hosted_api_calls':0,'data_sha256':sha(ROOT/'data/raw/hourly_market_data_2021_2026.parquet'),'model_revision':'c1899de289a04d12100db370d81485cdf75e47ca','day':self.data.days[j],'prompt':self.variant,'status':'NUMERIC_FALLBACK','settings':{'seed':20261004+self.calls,'do_sample':False,'max_new_tokens':160,'enable_thinking':False,'device':'cpu','dtype':'float32'}}
  record['generation_error']=generation_error
  try:
   if generation_error:raise ValueError('generation failure')
   if elapsed>90:raise ValueError('timeout')
   record['parsed']=parse(raw);record['status']='VALID'
  except (ValueError,TypeError):pass
  dump(HERE/'qwen_calls'/self.budget.cycle/f'{self.variant}_{self.calls:04}.json',record)
  return record
