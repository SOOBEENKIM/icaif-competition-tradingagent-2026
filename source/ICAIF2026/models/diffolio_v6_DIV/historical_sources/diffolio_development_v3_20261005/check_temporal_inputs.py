"""Independent endpoint alignment and train-only scaling checks."""
import json
import numpy as np
from common import H,read,write
from diffolio import transform_features

def main():
    z=np.load(H/'features_factor_asof.npz');days=z['days'];y=np.load(H/'labels.npz')['target1']
    # The latest completed R1 return before decision j must end on j-1,
    # hence equals next-R1 label j-2. Never label j-1 (ends at today's open).
    a=z['asset'][2:,-1,:,0];b=y[:-2];finite=np.isfinite(a)&np.isfinite(b)
    err=float(np.max(np.abs(a[finite]-b[finite])))
    assert err<2e-7,err
    ends=np.concatenate([days[1:],['9999-12-31']]);checks=[]
    for p in sorted((H/'fits').glob('*/completed.json')):
        c=json.loads(p.read_text());cutoff='2023-09-29' if c['stage']=='development' else '2024-12-31'
        mask=(days>='2021-01-01')&(days<=cutoff)&(ends<=cutoff)&z['valid']&np.isfinite(y).all(axis=1)
        _,_,scale=transform_features(z,mask=mask)
        es=max(float(np.max(np.abs(np.asarray(scale[k])-np.asarray(c['scaler'][k])))) for k in scale)
        assert es==0
        lm=np.log1p(y[mask]);te=max(float(np.max(np.abs(lm.mean(0)-c['scaler']['target_mean']))),float(np.max(np.abs(lm.std(0)-c['scaler']['target_std']))))
        assert te<1e-12
        assert c['scaler']['max_label_end']<=cutoff
        # Per-origin transforms cannot see later feature rows.
        altered={k:z[k].copy() for k in z.files};first='2024-01-02' if c['stage']=='development' else '2025-01-02';i=int(np.flatnonzero(days==first)[0]);altered['asset'][i+1:]*=1.2;altered['market'][i+1:]*=1.1
        A,M,_=transform_features(z,scaler=c['scaler']);AA,MM,_=transform_features(altered,scaler=c['scaler']);assert np.array_equal(A[i],AA[i]) and np.array_equal(M[i],MM[i])
        checks.append({'fit':p.parent.name,'train_windows':int(mask.sum()),'feature_scaler_error':es,'target_scaler_error':te,'max_label_end':str(ends[mask][-1]),'future_feature_rows_do_not_affect_current_transform':True})
    write('temporal_input_verification.json',{'passed':True,'R1_input_ends_previous_trading_day':True,'R1_return_vs_label_j_minus2_max_error':err,'finite_cells_compared':int(finite.sum()),'fit_checks':checks,'new_fit_or_inference':0,'scope':'cached array alignment and training-scale audit; revised factor/macro historical publication is still uncertified'})
    print('TEMPORAL_INPUT_PASS',err,len(checks),flush=True)
if __name__=='__main__':main()
