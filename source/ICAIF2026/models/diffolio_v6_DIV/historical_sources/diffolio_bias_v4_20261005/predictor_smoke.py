import numpy as np,torch
from common import H,Budget,write,read,sha
from predictor import CorrectedDiffolio

def main():
    assert not (H/'predictor_smoke.json').exists(),'Do not rerun completed inference'
    reg=read('predictor_smoke_registration.json');assert all(sha(H/n)==h for n,h in reg['source_hashes'].items())
    torch.set_num_threads(4);torch.mps.set_per_process_memory_fraction(.4);z=np.load(H/'features_factor_asof.npz');days=z['days'];rows=[]
    for seed in [20261004,20261005]:
        model=CorrectedDiffolio(seed)
        for d in ['2025-01-02','2025-04-01','2025-10-01']:
            j=int(np.flatnonzero(days==d)[0]);Budget().use('origins',identity=f'corrected_predictor_{seed}_{d}');actual=model.predict(z['asset'][j:j+1],z['market'][j:j+1]);saved=np.load(H/'forecasts'/f'SHRINK_{seed}_2025'/(d+'.npz'))['samples'];error=float(np.max(np.abs(actual-saved)));assert error<2e-6,(seed,d,error);rows.append({'seed':seed,'date':d,'max_sample_error':error,'no_label_argument':True,'passed':True})
        del model;torch.mps.empty_cache()
    write('predictor_smoke.json',{'passed':True,'cases':rows,'raw_shape':[1,63,30,11],'macro_shape':[1,63,8],'output_shape':[100,30],'max_error':max(r['max_sample_error'] for r in rows),'new_fits':0,'new_accounts':0,'new_origins':6,'actual':read('execution_ledger.json')['actual'],'backend':'originalMPS','not_live_feed_or_submission':True});print('PREDICTOR_SMOKE_PASS',flush=True)
if __name__=='__main__':main()
