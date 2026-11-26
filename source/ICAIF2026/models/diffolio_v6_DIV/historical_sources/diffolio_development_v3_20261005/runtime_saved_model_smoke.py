"""Bind real v3 saved outputs/checkpoint to local dispatcher, without new inference."""
import datetime,json
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
from common import H,read,write,sha
from runtime_agent import LocalRoundAgent
from agent import SYMBOLS

def main():
    if (H/'runtime_saved_model_verification.json').exists():return
    seed=20261005;policy=read('freeze.json')['policy'];src=H/'accounts'/f'F1_{policy}_{seed}_2025_annual';q=json.loads((src/'rounds.json').read_text());first=q[:14]
    checkpoint=H/'fits'/f'final_{seed}'/'checkpoint.pt';checkpoint_hash=sha(checkpoint);assert checkpoint_hash==read(f'fits/final_{seed}/completed.json')['checkpoint_sha256']
    z=np.load(H/'features.npz');days=z['days'];lookup={str(d):j for j,d in enumerate(days)};z.close()
    folder=H/'runtime_saved_model';agent=LocalRoundAgent(folder,checkpoint_hash);actions=[];first_args=None
    for r in first:
        d=r['time'][:10];num=int(r['round_id'].rsplit('r',1)[1]);execution=datetime.datetime.fromisoformat(r['time']).replace(tzinfo=ZoneInfo('America/New_York'));deadline=execution-datetime.timedelta(minutes=20 if num==1 else 5);current=deadline-datetime.timedelta(minutes=1)
        last=datetime.datetime.fromisoformat(str(days[lookup[d]-1])+' 16:00').replace(tzinfo=ZoneInfo('America/New_York'))
        info={'id':r['round_id'].replace('official-','validation-',1),'number':num,'phase':'validation','opens_at':(deadline-datetime.timedelta(minutes=30)).isoformat(),'deadline':deadline.isoformat()}
        args={'round_info':info,'now':current.isoformat(),'weights':r['target_weights'],'input_available_at':[last.isoformat()]}
        if first_args is None:first_args=args
        actions.append(agent.process(**args)['action']);agent=LocalRoundAgent(folder,checkpoint_hash)
    assert actions.count('LOCAL_TARGET_READY')==2 and actions.count('HOLD_SHARES')==12
    assert agent.process(**first_args)['action']=='ALREADY_PROCESSED'
    for r in [x for x in first if x['target_weights'] is not None]:
        payload=json.loads((folder/(r['round_id'].replace('official-','validation-',1)+'.json')).read_text());assert list(payload['weights'])==sorted(SYMBOLS)
        assert np.allclose([payload['weights'][s] for s in SYMBOLS],r['target_weights'],atol=1e-12,rtol=0)
    meaningful=next((r for r in q if r['target_weights'] is not None and sum(r['target_weights'])>.01),next(r for r in q if r['target_weights'] is not None))
    d=meaningful['time'][:10];samples=np.load(H/'forecasts'/f'final_{seed}_2025'/(d+'.npz'))['samples'];weights=meaningful['target_weights'];out=[{'symbol':s,'target_weight':float(w),'target_pct':100*float(w),'model_mean_next_R1_return_pct':100*float(samples[:,i].mean()),'decision_date':d} for i,(s,w) in enumerate(zip(SYMBOLS,weights))]
    out.append({'symbol':'CASH','target_weight':float(1-sum(weights)),'target_pct':100*float(1-sum(weights)),'model_mean_next_R1_return_pct':0.,'decision_date':d});pd.DataFrame(out).to_csv(H/'all30_plus_cash_actual_example.csv',index=False)
    write('runtime_saved_model_verification.json',{'passed':True,'saved_v3_checkpoint':checkpoint_hash,'account_seal':sha(src/'sealed.json'),'historical2025_rounds':14,'new_inference_or_fit':0,'targets':2,'holds':12,'restart_after_each':True,'duplicate_prevented':True,'saved_target_weights_match_JSON':True,'first_meaningful_target_example_date':d,'input_availability':'previous completed close, inherited research timing; macro vintage not certified','no_network_or_real_submission':True,'scope':'real saved v3 outputs routed through local historical clock; no fresh live data/server integration'})
    print('V3_SAVED_MODEL_LOCAL_AGENT_PASS',d,flush=True)
if __name__=='__main__':main()
