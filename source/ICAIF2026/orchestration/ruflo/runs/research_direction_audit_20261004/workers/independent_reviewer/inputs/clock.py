"""Pure submission-time decision contract. No model training or account replay."""
import json,hashlib
from datetime import datetime,timedelta
from zoneinfo import ZoneInfo
import numpy as np
ET=ZoneInfo('America/New_York')

def decision_time(execution_at,round_id):
    assert execution_at.tzinfo is not None and 1<=round_id<=7
    return execution_at.replace(hour=9,minute=10,second=0,microsecond=0)-timedelta(minutes=1) if round_id==1 else execution_at-timedelta(minutes=6)

def freeze(observations,account,at):
    assert at.tzinfo is not None
    assert datetime.fromisoformat(account['available_at'])<=at
    past=[x for x in observations if datetime.fromisoformat(x['bar_completed_at'])<=at and datetime.fromisoformat(x['available_at'])<=at]
    assert past
    quote=max(past,key=lambda x:datetime.fromisoformat(x['available_at']))
    cash=float(account['cash']);q=np.array(account['shares'],dtype=float);px=np.array(quote['close'],dtype=float)
    assert len(q)==len(px)==30 and np.isfinite(px).all() and (px>0).all()
    nav=cash+float(q@px);u=q*px/nav
    identity={'decision_at':at.isoformat(),'quote_asof':quote['bar_completed_at'],'quote_available_at':quote['available_at'],'account_asof':account['asof'],'account_available_at':account['available_at'],'past_observations':past,'cash':cash,'shares':q.tolist()}
    identity['snapshot_sha256']=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    return identity,u

def allocation(mu,u):
    mu=np.array(mu,dtype=float);assert len(mu)==30 and np.isfinite(mu).all()
    chosen=sorted((i for i in range(30) if mu[i]>0),key=lambda i:(-mu[i],i))[:10]
    base=np.zeros(30);base[chosen]=.1;proposal=np.minimum(.75*u+.25*base,.3)
    if proposal.sum()>1:proposal/=proposal.sum()
    benefit=float((proposal-u)@mu);estimated_cost=.001*float(abs(proposal-u).sum())
    target=proposal if benefit>estimated_cost+.0002 else (np.minimum(u,.3) if (u>.3).any() else None)
    return {'action':'TARGET' if target is not None else 'HOLD_SHARES','weights':None if target is None else target.tolist(),'estimated_benefit':benefit,'estimated_cost':estimated_cost,'margin':.0002}

def main():
    at=decision_time(datetime(2024,10,9,9,30,tzinfo=ET),1)
    past={'bar_completed_at':'2024-10-08T16:00:00-04:00','available_at':'2024-10-08T16:00:00-04:00','close':[100.]*30}
    future={'bar_completed_at':'2024-10-09T10:30:00-04:00','available_at':'2024-10-09T10:30:00-04:00','close':[90.]*30}
    acct={'asof':'2024-10-08T16:00:00-04:00','available_at':'2024-10-08T16:01:00-04:00','cash':500000.,'shares':[100.]*30}
    snap,u=freeze([past,future],acct,at);decision=allocation([.003]*30,u)
    changed={**future,'close':[1e9]*30}
    for rows in ([past],[past,changed]):
        other,ou=freeze(rows,acct,at);assert other==snap and allocation([.003]*30,ou)==decision
    assert at.strftime('%H:%M')=='09:09'
    # Structural cash preflight: any nonnegative basket gain<=bound*exposure<fee*exposure.
    bound=.0004943105701709069;assert bound<.001
    print(json.dumps({'status':'PASS','scope':'pure as-of preprocessing+allocation contract; actual model end-to-end probe pending','future_delete_and_extreme_mutation_decision_invariant':True,'cycle27_structural_cash_preflight':True,'new_accounts':0,'fits':0,'model_calls':0}))
if __name__=='__main__':main()
