"""Local shared agent. No external submissions, credentials or financial LLM."""
import json,hashlib
import numpy as np
from jsonschema import Draft202012Validator
from common import H,R,write
SCHEMA=json.loads((R/'vendor/starter-kit/schemas/decision.schema.json').read_text())
SYMBOLS=json.loads((R/'vendor/starter-kit/schedule.json').read_text())['symbols']
VALIDATOR=Draft202012Validator(SCHEMA)
def constrained(w):
 w=np.asarray(w,float)
 if w.shape!=(30,) or not np.isfinite(w).all() or w.min()<-1e-10 or w.max()>.3+1e-10 or w.sum()>1+1e-10:raise ValueError('Invalidconstrainedweights')
 # SLSQP floating tolerances only; never repair material violations.
 out=np.floor(np.clip(w,0,.3)*1e12)/1e12
 # Remove only the already accepted SLSQP roundoff excess, in decimal ticks.
 # This leaves every previously schema-valid target unchanged; material errors
 # still fail above. It never clips model samples or changes a financial gate.
 total=sum(out.tolist())
 if total>1+1e-14:
  k=int(np.argmax(out));ticks=int(np.ceil((total-1)*1e12))+1
  assert ticks<=102, 'Materialweightrepairforbidden'
  out[k]=max(0.,out[k]-ticks/1e12)
 assert sum(out.tolist())<=1+1e-14
 return out
def decision(tag,round_id,weights):
 w=constrained(weights);x={'submission_type':'decision','team_id':'LOCAL_RESEARCH_ONLY','team_token':'FAKE_LOCAL_ONLY','phase':'official','round_id':round_id,'weights':dict(zip(SYMBOLS,w.tolist()))}
 VALIDATOR.validate(x);assert sum(x['weights'].values())<=1+1e-14
 write('accounts/'+tag+'/decisions/'+round_id+'.json',x)
 return w
