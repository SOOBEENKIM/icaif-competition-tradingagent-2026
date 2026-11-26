"""Local-only round dispatcher. No HTTP, credentials, or real submission."""
import json,datetime,hashlib
from pathlib import Path
from agent import constrained,VALIDATOR,SYMBOLS

def dt(value):
    d=datetime.datetime.fromisoformat(value.replace('Z','+00:00'))
    if d.tzinfo is None:raise ValueError('Timezone required')
    return d

class LocalRoundAgent:
    def __init__(self,folder,checkpoint):
        self.folder=Path(folder);self.folder.mkdir(parents=True,exist_ok=True)
        self.path=self.folder/'state.json';self.checkpoint=checkpoint
        self.state=json.loads(self.path.read_text()) if self.path.exists() else {'checkpoint':checkpoint,'rounds':{}}
        if self.state['checkpoint']!=checkpoint:raise ValueError('Checkpoint changed across restart')
    def process(self,round_info,now,weights=None,input_available_at=None):
        rid=round_info['id']
        if rid in self.state['rounds']:return {'action':'ALREADY_PROCESSED','round_id':rid}
        if not dt(round_info['opens_at'])<=dt(now)<dt(round_info['deadline']):raise ValueError('Outside round window')
        if round_info['number']!=1:
            result={'action':'HOLD_SHARES','round_id':rid,'submission_generated':False,'note':'No repeated target weights; server HOLD semantics still require live verification'}
        else:
            if weights is None:raise ValueError('R1 target missing')
            if not input_available_at or any(dt(x)>dt(now) or dt(x)>dt(round_info['deadline']) for x in input_available_at):raise ValueError('Future or missing input availability')
            w=constrained(weights)
            payload={'submission_type':'decision','team_id':'LOCAL_RESEARCH_ONLY','team_token':'FAKE_LOCAL_ONLY','phase':round_info['phase'],'round_id':rid,'weights':dict(zip(SYMBOLS,w.tolist()))}
            VALIDATOR.validate(payload)
            output=self.folder/(rid+'.json');data=json.dumps(payload,ensure_ascii=False,sort_keys=True)
            # Recovery from a local write completed before state commit.
            if output.exists() and output.read_text()!=data:raise ValueError('Conflicting existing round output')
            tmp=output.with_suffix('.tmp');tmp.write_text(data);tmp.replace(output)
            result={'action':'LOCAL_TARGET_READY','round_id':rid,'submission_generated':True,'file':str(output),'target_sha256':hashlib.sha256(data.encode()).hexdigest(),'cash':float(1-w.sum()),'sent_to_server':False}
        self.state['rounds'][rid]=result
        tmp=self.path.with_suffix('.tmp');tmp.write_text(json.dumps(self.state,ensure_ascii=False,indent=2));tmp.replace(self.path)
        return result

def dry_run():
    import numpy as np
    from common import H,OLD,write,sha
    # Saved actual decisions drive this integration test; no synthetic financial
    # performance is reported, and no model inference/network call occurs.
    source=OLD/'accounts/GRAD_20261005_2025_annual'
    rows=json.loads((source/'rounds.json').read_text())[:14]
    folder=H/'runtime_dry_run';agent=LocalRoundAgent(folder,sha(OLD/'fits/final_20261005/checkpoint.pt'))
    if len(agent.state['rounds'])==14:return
    actions=[];base=datetime.datetime(2026,10,8,13,30,tzinfo=datetime.timezone.utc)
    first=None
    for k,row in enumerate(rows):
        day=k//7;num=k%7+1;execution=base+datetime.timedelta(days=day,hours=num-1)
        deadline=execution-datetime.timedelta(minutes=20 if num==1 else 5)
        current=deadline-datetime.timedelta(minutes=1)
        info={'id':f'validation-2026-10-{8+day:02}-r{num}','number':num,'phase':'validation','opens_at':(deadline-datetime.timedelta(minutes=30)).isoformat(),'deadline':deadline.isoformat()}
        args={'round_info':info,'now':current.isoformat(),'weights':row['target_weights'],'input_available_at':[(current-datetime.timedelta(days=1)).isoformat()]}
        if k==0:first=args
        actions.append(agent.process(**args)['action'])
        agent=LocalRoundAgent(folder,agent.checkpoint)
    assert actions.count('LOCAL_TARGET_READY')==2 and actions.count('HOLD_SHARES')==12
    assert agent.process(**first)['action']=='ALREADY_PROCESSED'
    info=dict(first['round_info']);info['id']='validation-future-data-test-r1'
    try:agent.process(info,first['now'],weights=rows[0]['target_weights'],input_available_at=[(dt(first['now'])+datetime.timedelta(hours=1)).isoformat()])
    except ValueError as e:assert 'Future' in str(e)
    else:raise AssertionError('Future input accepted')
    assert info['id'] not in agent.state['rounds']
    write('runtime_verification.json',{'passed':True,'rounds':14,'R1_targets':2,'HOLD_rounds':12,'restart_after_each_round':True,'duplicate_prevented':True,'future_input_rejected':True,'all30_weights_schema_valid':True,'new_inference':0,'network_calls':0,'real_submissions':0,'scope':'Saved historical targets and simulated validation clock test local dispatch only; not latest-market/feed/server verification'})
    print('RUNTIME_LOCAL_PASS',flush=True)
if __name__=='__main__':dry_run()
