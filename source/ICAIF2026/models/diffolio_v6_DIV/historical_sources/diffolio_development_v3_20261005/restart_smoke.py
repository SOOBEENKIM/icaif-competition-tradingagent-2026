"""Two attempts, one account: interruption at14rounds vs sealed full replay."""
import json
import numpy as np
from common import H,read,write
from engine_gradient import account
from study import POLICIES

def main():
    if (H/'restart_account_verification.json').exists():return
    policy=read('freeze.json')['policy'];seed=20261005
    days=read('evaluation_windows.json')['2024_01']
    ss={d:np.load(H/'forecasts'/f'development_{seed}_2024'/(d+'.npz'))['samples'] for d in days}
    tag='restart_F1_'+policy;folder=H/'accounts'/tag
    if not folder.exists():account(tag,days,model='D',samples=ss,policy=POLICIES[policy],stop_after=14)
    if not (folder/'sealed.json').exists():account(tag,days,model='D',samples=ss,policy=POLICIES[policy],resume=True)
    base=H/'accounts'/f'F1_{policy}_{seed}_2024_01'
    a=json.loads((folder/'rounds.json').read_text());b=json.loads((base/'rounds.json').read_text());assert a==b
    ma=json.loads((folder/'marks.json').read_text());mb=json.loads((base/'marks.json').read_text());assert ma==mb
    ra=json.loads((folder/'summary.json').read_text());rb=json.loads((base/'summary.json').read_text());err={k:abs(ra[k]-rb[k]) for k in ['CR','Sharpe','MDD','turnover','fees','exposure']};assert max(err.values())==0
    assert len({r['round_id'] for r in a})==len(a)
    write('restart_account_verification.json',{'passed':True,'attempts':2,'sealed_accounts':1,'interrupted_after':14,'complete_rounds':len(a),'duplicate_rounds':0,'rounds_and_marks_exactly_equal_uninterrupted':True,'metric_errors':err,'scope':'historical-data paper-account restart, not server submission/network receipt'})
    print('RESTART_ACCOUNT_PASS',len(a),flush=True)
if __name__=='__main__':main()
