"""Separate account formulas, policy contract checks and preservation audit."""
import json
from pathlib import Path
import numpy as np,pandas as pd
from common import H,V4,read,write,sha
from verify_direct import check_account
from signals import compute,close_matrix

def main():
    z=np.load(H/'quotes.npz');quotes=z['quotes'];indices={t:i for i,t in enumerate(z['times'])}
    days,c=close_matrix(z['times'],quotes);signals=compute(days,c)
    assert signals==read('signals.json')
    checks=[];policy_checks=[];schema_count=0;selection=[]
    for seal in sorted((H/'accounts').glob('*/sealed.json')):
        folder=seal.parent;checks.append(check_account(folder,quotes,indices))
        rows=json.loads((folder/'rounds.json').read_text());kind=folder.name.split('_')[0]
        if folder.name.startswith('STOCK_ONLY'):kind='STOCK_ONLY'
        for row in rows:
            if row['target_weights'] is not None:
                w=np.array(row['target_weights']);assert np.isfinite(w).all() and w.min()>=0 and w.max()<=.3+1e-9 and w.sum()<=1+1e-9
                schema_count+=1
                if kind in ['BINARY','SCALED']:
                    d=row['time'][:10];cap=signals[d]['binary_cap'] if kind=='BINARY' else signals[d]['scaled_cap']
                    assert signals[d]['signal_end']<d and w.sum()<=cap+1e-8
                if kind=='STOCK_ONLY':assert abs(w.sum()-1)<1e-9
                if folder.name.startswith('EW31'):assert np.allclose(w,np.full(30,1/31),atol=1e-12)
            if kind in ['BINARY','SCALED'] and row['round_id'].endswith('-r1') and row['status']=='TARGET_EXECUTED':
                d=row['time'][:10];ex=float(sum(row['target_weights']));selection.append({'account':folder.name,'date':d,'target_stock_exposure':ex,'cap':signals[d]['binary_cap'] if kind=='BINARY' else signals[d]['scaled_cap']})
        if kind=='STOCK_ONLY':assert min(row['exposure'] for row in rows)>1-1e-8,'Compulsory stock benchmark stayed cash'
        policy_checks.append({'account':folder.name,'rules_checked':True})
    for source in pd.read_csv(H/'comparison.csv').source_dir.unique():
        p=Path(source);seal=json.loads((p/'sealed.json').read_text());assert all(sha(p/k)==h for k,h in seal['artifact_hashes'].items())
    reg=read('preregistration.json');changed=[p for p,h in reg['protected_hashes'].items() if sha(p)!=h];assert not changed,changed
    assert all(sha(H/k)==v for k,v in reg['source_hashes'].items())
    ledger=read('execution_ledger.json');assert ledger['actual']=={'accounts':112,'fits':0,'origins':0}
    assert len(checks)==112 and read('logic_checks.json')['passed'] and read('smoke.json')['passed']
    pd.DataFrame(selection).to_csv(H/'risk_cap_checks.csv',index=False)
    out={'passed':True,'accounts':len(checks),'rounds':sum(x['rounds'] for x in checks),
         'max_NAV_cash_error':max(max(x['errors'][k] for k in ['cash','pre_nav','end_nav','mark_nav']) for x in checks),
         'max_metric_error':max(max(x['metric_errors'].values()) for x in checks),'checks':checks,
         'protected_files':len(reg['protected_hashes']),'protected_changes':changed,'target_schema_checks':schema_count,
         'actual':ledger['actual'],'two_seed_baseline_regression':'unchanged',
         'scope':'same author separate arithmetic and causality checks; no external reviewer or worker',
         'not_checked':['live 2026 data feed','official execution prices/server HOLD','full paper replication','news or LLM','ensemble']}
    write('verification.json',out);print(json.dumps({k:out[k] for k in ['passed','accounts','rounds','max_NAV_cash_error','actual']},indent=2),flush=True)
if __name__=='__main__':main()
