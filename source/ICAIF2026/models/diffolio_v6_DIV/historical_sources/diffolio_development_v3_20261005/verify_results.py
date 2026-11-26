"""Independent arithmetic for saved accounts plus preserved-source hashes."""
import json
from pathlib import Path
import numpy as np
from common import H,read,write,sha
from verify_direct import check_account

def main():
    z=np.load(H/'quotes.npz');indices={t:i for i,t in enumerate(z['times'])};quotes=z['quotes'];z.close()
    accounts=[check_account(p.parent,quotes,indices) for p in sorted((H/'accounts').glob('*/sealed.json'))]
    bad=[p for p,h in read('preregistration.json')['protected_hashes'].items() if sha(p)!=h]
    assert not bad,('Protected baseline files changed',bad)
    fits=[]
    for p in sorted((H/'fits').glob('*/completed.json')):
        c=json.loads(p.read_text());assert sha(p.parent/'checkpoint.pt')==c['checkpoint_sha256'];assert c['device']=='mps'
        cutoff='2023-09-29' if c['stage']=='development' else '2024-12-31';assert c['scaler']['max_label_end']<=cutoff
        fits.append({'fit':p.parent.name,'step':c['selected_step'],'max_label_end':c['scaler']['max_label_end'],'device':c['device'],'checkpoint_hash':c['checkpoint_sha256']})
    forecast=[]
    for folder in sorted((H/'forecasts').glob('*')):
        if not folder.is_dir():continue
        values=np.stack([np.load(p)['samples'] for p in folder.glob('*.npz')]);assert values.shape[1:]==(100,30)
        assert np.isfinite(values).all() and (values>-1).all()
        forecast.append({'folder':folder.name,'origins':len(values),'invalid':0,'min':float(values.min()),'max':float(values.max())})
    actual=read('execution_ledger.json')['actual'];caps=read('preregistration.json')['limits'];assert all(actual[k]<=caps[k] for k in actual)
    freeze=read('freeze.json');assert all(sha(H/n)==v for n,v in freeze['source_hashes'].items())
    for n in ['sequential_extension_registration.json','gate_followup_registration.json']:
        if (H/n).exists():assert all(sha(H/f)==s for f,s in read(n)['sources'].items())
    pools=[]
    for folder in sorted((H/'pooled_forecasts').glob('*')):
        values=np.stack([np.load(p)['samples'] for p in folder.glob('*.npz')]);assert values.shape[1:]==(200,30) and np.isfinite(values).all() and (values>-1).all()
        pools.append({'folder':folder.name,'derived_origins':len(values),'samples_per_origin':[200,30],'invalid':0})
    gate_checks=[]
    z=np.load(H/'features.npz');daily={str(d):j for j,d in enumerate(z['days'])};pc=z['lastclose'];z.close()
    for folder in sorted((H/'accounts').glob('F1GATE_*')):
        if not (folder/'sealed.json').exists():continue
        seed=int(folder.name.split('_')[2]);year=int(folder.name.split('_')[3]);stage='development' if year==2024 else 'final';held=executed=0;maxgainerr=0.
        for r in json.loads((folder/'rounds.json').read_text()):
            opt=r['optimizer']
            if not opt or 'expected_gain_true_L1' not in opt:continue
            if r['status']=='NONPOSITIVE_TRUE_COST_GAIN_HOLD':
                assert opt['expected_gain_true_L1']<=0 and r['fee']==0 and r['gross']==0 and r['shares']==r['shares_before'];held+=1
            else:
                assert opt['expected_gain_true_L1']>0
                if r['target_weights'] is None:continue
                d=r['time'][:10];j=daily[d];q=np.asarray(r['shares_before']);mask=q!=0;old=q*np.nan_to_num(pc[j])/(r['cash_before']+q[mask]@pc[j,mask]);w=np.asarray(r['target_weights']);s=np.load(H/'forecasts'/f'{stage}_{seed}_{year}'/(d+'.npz'))['samples']
                gain=float(np.log(1+s@w-.001*np.abs(w-old).sum()).mean()-np.log(1+s@old).mean());err=abs(gain-opt['expected_gain_true_L1']);maxgainerr=max(maxgainerr,err);assert err<5e-12;executed+=1
        gate_checks.append({'account':folder.name,'withheld_nonpositive_gain':held,'positive_gain_targets':executed,'rounded_target_gain_recalculation_error':maxgainerr})
    write('verification.json',{'passed':True,'account_count':len(accounts),'rounds':sum(a['rounds'] for a in accounts),'max_error':max((max(a['errors'].values()) for a in accounts),default=0.),'accounts':accounts,'fit_checks':fits,'forecast_checks':forecast,'pooled_forecast_checks':pools,'gate_semantics_checks':gate_checks,'protected_file_count':len(read('preregistration.json')['protected_hashes']),'protected_changes':bad,'actual':actual,'limits':caps,'CPU_partial_attempt_preserved':(H/'fits/cpu_diagnostic_development_20261004').exists(),'scope':'same author, separately recomputed accounting; not an external reviewer or official fill/PIT certification','runtime':read('runtime_verification.json')})
    print(json.dumps({'verification':'PASS','accounts':len(accounts),'rounds':sum(a['rounds'] for a in accounts),'actual':actual},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
