"""Pre-2025 registered diagnostic followup; not a policy promotion."""
import argparse
import numpy as np
from common import H,read,write,sha,now
from study import SEEDS,load_rows,add_row,summarize
from sequential_extensions import gated

def registration():
    if (H/'gate_followup_registration.json').exists():return
    write('gate_followup_registration.json',{'utc':now().isoformat(),'before_2025_outputs':True,'role':'diagnostic_only_not_promoted','reason':'A post-blend true-fee gate has a specific cost-consistency rationale even though it loses2024 short mean rank. Quantify annual fee/risk effect and fixed2025 behavior without changing primary freeze or retrying models.','sources':{n:sha(H/n) for n in ['gate_followup.py','engine_exactgain.py','sequential_extensions.py']},'2024_new_accounts':2,'2025_new_accounts':10,'new_fit':0,'new_neural_origins':0,'new_total_v3_accounts_expected':92,'four2024_short_gate_accounts_per_seed_reused':True,'no2025_tuning_or_automatic_adoption':True})

def run(year):
    registration();assert read('gate_followup_registration.json')['sources']=={n:sha(H/n) for n in ['gate_followup.py','engine_exactgain.py','sequential_extensions.py']}
    policy=read('freeze.json')['policy'];stage='development' if year==2024 else 'final';windows=read('evaluation_windows.json');names=[n for n in windows if n.startswith(str(year)+'_') and (year==2025 or n.endswith('annual'))];days=sorted(set(d for n in names for d in windows[n]));rows=load_rows()
    for seed in SEEDS:
        ss={d:np.load(H/'forecasts'/f'{stage}_{seed}_{year}'/(d+'.npz'))['samples'] for d in days}
        for name in names:add_row(rows,gated(policy,seed,year,name.split('_')[1],windows[name],ss))
    summarize();print('GATE_DIAGNOSTIC_FOLLOWUP_DONE',year,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['register','2024','2025']);a=p.parse_args();registration() if a.stage=='register' else run(int(a.stage))
