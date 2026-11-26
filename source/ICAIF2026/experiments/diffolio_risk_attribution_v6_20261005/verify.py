import json
from pathlib import Path
import numpy as np,pandas as pd
from common import H,V5,read,write,sha
from verify_direct import check_account
from signals import compute,close_matrix

def main():
    z=np.load(H/'quotes.npz');days,c=close_matrix(z['times'],z['quotes']);sig=compute(days,c)
    assert sig==read('signals.json');indices={t:i for i,t in enumerate(z['times'])};checks=[];proj=[];replay_error=0.
    for p in sorted((H/'accounts').glob('*/sealed.json')):
        folder=p.parent;checks.append(check_account(folder,z['quotes'],indices))
        rows=json.loads((folder/'rounds.json').read_text())
        if folder.name.startswith('DIV_') and not folder.name.startswith(('DIV_FEE0','DIV_MATCHED')):
            for row in rows:
                if row['target_weights'] is None:continue
                w=np.array(row['target_weights']);ex=float(w.sum());d=row['time'][:10]
                if ex>1e-10:
                    assert np.sort(w)[-3:].sum()/ex<=.50+1e-8
                assert ex<=sig[d]['binary_cap']+1e-10
                info=row['optimizer'] or {}
                if info.get('concentration_projection_applied'):
                    error=abs(info['total_exposure_before_projection']-ex);assert error<1e-9
                    proj.append({'account':folder.name,'date':d,'total_exposure_error':error,'before_top3':info['top3_fraction_before_projection'],'after_top3':float(np.sort(w)[-3:].sum()/ex)})
        # Replays use the unchanged double decimal-floor schema encoder.
        # Verify that exact representation, and separately bound the deviation
        # from the source path by two 1e-12 ticks. HOLD dates must be identical.
        if folder.name.startswith(('BINARY_FEE0','DIV_FEE0')):
            bits=folder.name.split('_');candidate=bits[0];seed=bits[2];key='_'.join(bits[3:])
            source=(V5 if candidate=='BINARY' else H)/'accounts'/f'{candidate}_{seed}_{key}'
            actual=json.loads((folder/'target_path.json').read_text());saved=json.loads((source/'target_path.json').read_text())
            assert actual.keys()==saved.keys()
            for d in saved:
                assert (actual[d] is None)==(saved[d] is None)
                if saved[d] is None:continue
                original=np.array(saved[d]);target=np.array(actual[d])
                expected=np.floor(np.floor(original*1e12)/1e12*1e12)/1e12
                assert np.array_equal(target,expected)
                error=float(abs(target-original).max());assert error<=2.1e-12
                replay_error=max(replay_error,error)
    df=pd.read_csv(H/'daily_attribution.csv',dtype={'window':str});tot=pd.read_csv(H/'attribution_totals.csv',dtype={'window':str})
    formula=df.full_market_dollars+df.cash_loss_avoided_dollars-df.cash_upside_missed_dollars+df.stock_selection_dollars-df.fees_dollars
    identity_error=float(np.max(np.abs(formula-df.net_pnl_dollars)));assert identity_error<1e-7
    for _,r in tot.iterrows():
        source=(V5 if r.candidate=='BINARY' else H)/'accounts'/f'{r.candidate}_{int(r.seed)}_{int(r.year)}_{r.window}'
        summary=json.loads((source/'summary.json').read_text());assert abs(r.net_pnl_dollars-summary['CR']*1e6)<1e-7
    reg=read('preregistration.json');assert all(sha(H/k)==v for k,v in reg['source_hashes'].items())
    changed=[p for p,h in reg['protected_hashes'].items() if sha(p)!=h];assert not changed,changed
    ledger=read('execution_ledger.json');assert ledger['actual']['fits']==ledger['actual']['origins']==0 and 102<=ledger['actual']['accounts']<=106
    assert read('implementation_reuse_validation.json')['passed']
    failures=list((H/'failed_attempts').glob('*'));assert len(failures)==1 and not (failures[0]/'sealed.json').exists()
    assert ledger['actual']['accounts']==len(checks)+len(failures)
    assert len(checks)==102 and read('smoke.json')['passed'] and read('logic_checks.json')['passed']
    pd.DataFrame(proj).to_csv(H/'concentration_projection_checks.csv',index=False)
    out={'passed':True,'accounts':len(checks),'rounds':sum(x['rounds'] for x in checks),'actual':ledger['actual'],
         'max_NAV_cash_error':max(max(x['errors'][k] for k in ['cash','pre_nav','end_nav','mark_nav']) for x in checks),
         'attribution_identity_error':identity_error,'projection_checks':len(proj),'max_exposure_preservation_error':max(x['total_exposure_error'] for x in proj),
         'protected_files':len(reg['protected_hashes']),'protected_changes':changed,'account_checks':checks,
         'failed_account_attempts':len(failures),'fee_replay_max_weight_roundoff':replay_error,'completed2024_reuse_checked':True,
         'scope':'same author separate ledger/dollar formulas, not independent worker','live_ready':False}
    write('verification.json',out);print(json.dumps({k:out[k] for k in ['passed','accounts','rounds','max_NAV_cash_error','attribution_identity_error','actual']},indent=2),flush=True)
if __name__=='__main__':main()
