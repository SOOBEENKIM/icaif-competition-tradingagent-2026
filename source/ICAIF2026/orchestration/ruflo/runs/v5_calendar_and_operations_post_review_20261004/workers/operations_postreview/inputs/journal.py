"""Offline local round journal. Contains no HTTP transport or credential loading."""
import json,hashlib,math
from datetime import datetime,timezone
from pathlib import Path
import agent_v3 as agent

def iso(value):
 t=datetime.fromisoformat(value)
 if t.tzinfo is None:raise ValueError('naive clock')
 return t.astimezone(timezone.utc)
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def write(path,x):
 temp=path.with_suffix('.partial');temp.write_text(json.dumps(x,indent=2,allow_nan=False));temp.replace(path)
class Journal:
 def __init__(self,path):
  self.path=Path(path);self.data=json.loads(self.path.read_text()) if self.path.exists() else {'schema':1,'rounds':{}}
 def prepare(self,round,snapshot,numeric_weights,numeric_validated,now,provider_error=False):
  asof=iso(now);opened=iso(round['opens_at']);deadline=iso(round['deadline']);key=round['id']
  if key in self.data['rounds']:return {'status':'EXISTING_ATTEMPT_NO_REPLACEMENT','prior':self.data['rounds'][key],'upload_allowed':False}
  if not opened<=asof<deadline:return {'status':'OUTSIDE_WINDOW_HOLD','action':'HOLD_SHARES','weights':None,'upload_allowed':False}
  if iso(snapshot['as_of'])!=asof or snapshot['round_number']!=round['number']:return {'status':'CLOCK_MISMATCH_HOLD','action':'HOLD_SHARES','weights':None,'upload_allowed':False}
  decision=agent.action(snapshot,numeric_weights,numeric_validated,provider_error=provider_error)
  record={'round_id':key,'phase':round['phase'],'created_at':now,'snapshot_sha256':digest(snapshot),'action':decision['action'],'weights':decision['weights'],'reason':decision['reason'],'upload_allowed':False,'transport':'ABSENT_EXPLICIT_OFFLINE_ONLY'}
  record['status']='INTENTIONAL_OR_SAFE_HOLD' if decision['action']=='HOLD_SHARES' else 'LOCAL_PREPARED_NOT_SENT'
  self.data['rounds'][key]=record;write(self.path,self.data);return record
 def receipt(self,key,status):
  if status not in ['UNKNOWN','ACKNOWLEDGED_FIXTURE','REJECTED_FIXTURE']:raise ValueError('receipt enum')
  old=self.data['rounds'][key]
  if old['status']!='LOCAL_PREPARED_NOT_SENT':raise ValueError('already closed or unknown attempt')
  old['status']=status;old['receipt_is_fixture']=True;write(self.path,self.data)

 def fixture_earliest_rejection(self,round,invalid_numeric_weights):
  # Offline mock of a server-rejected earliest invalid upload; never transmits.
  key=round['id']
  if key in self.data['rounds']:raise ValueError('earliest attempt already exists')
  try:agent.validate_weights(invalid_numeric_weights)
  except (ValueError,TypeError):pass
  else:raise ValueError('fixture must be invalid')
  self.data['rounds'][key]={'status':'REJECTED_FIXTURE','fixture_only':True,
   'invalid_numeric_sha256':digest(invalid_numeric_weights),'action':'HOLD_SHARES','weights':None,'upload_allowed':False}
  write(self.path,self.data)
