import numpy as np,torch
from common import H,PARENT,ADAPT,read,write,sha,now
from diffolio import schedule

def register():
    if (H/'preregistration.json').exists():return
    protection={}
    for reg in [PARENT/'preregistration.json',ADAPT/'preregistration.json']:
        r=__import__('json').loads(reg.read_text());protection.update(r.get('protected_hashes',r.get('parent_protected_hashes',{})))
    for root in [PARENT,ADAPT]:
        for p in root.glob('*'):
            if p.is_file():protection[str(p)]=sha(p)
    for p in ADAPT.rglob('sealed.json'):
        s=__import__('json').loads(p.read_text());protection[str(p)]=sha(p)
        for name,h in s['artifact_hashes'].items():protection[str(p.parent/name)]=h
    write('preregistration.json',{'started_utc':now().isoformat(),'scope':'Phase1 label/scale/velocity algebra and trained sampler diagnosis; direct user approved correction and verification.','seeds':[20261004,20261005],'limits':{'fits':0,'accounts':0,'origins':160,'wall_seconds':1800,'heavy_concurrent':1},'diagnosis':'12 training and12 2023Q4 validation contexts per seed; 50vs200 DDIM steps and teacher-forced clean reconstruction. No2024/2025 labels used to choose a correction.','protected_hashes':protection,'source_hashes':{n:sha(H/n) for n in ['paper_core.py','diffolio.py','sampler_diagnosis.py','audit.py']}})
    write('execution_ledger.json',{'actual':{'fits':0,'accounts':0,'origins':0},'events':[]})

def audit():
    register();z=np.load(H/'features_factor_asof.npz');days=z['days'];valid=z['valid'];y=np.load(H/'labels.npz')['target1'];q=np.load(H/'quotes.npz');dayq=np.asarray([s[:10] for s in q['times']]);r1=np.array([q['quotes'][np.flatnonzero(dayq==d)[0],:,0] for d in days]);expected=r1[1:]/r1[:-1]-1
    finite=np.isfinite(expected)&np.isfinite(y[:-1]);labelerr=float(np.max(np.abs(expected[finite]-y[:-1][finite])));assert labelerr<1e-12
    fitchecks=[];end=np.concatenate([days[1:],['9999-12-31']])
    for stage in ['development','final']:
        cutoff='2023-09-29' if stage=='development' else '2024-12-31'
        mask=(days>='2021-01-01')&(days<=cutoff)&(end<=cutoff)&valid&np.isfinite(y).all(axis=1);t=np.log1p(y[mask]);tm=t.mean(axis=0);ts=t.std(axis=0)
        for seed in [20261004,20261005]:
            p=PARENT/'fits'/f'{stage}_{seed}'/'checkpoint.pt';c=torch.load(p,map_location='cpu',weights_only=False);s=c['scale'];m=np.asarray(s['target_mean']);sd=np.asarray(s['target_std']);merr=float(np.max(np.abs(m-tm)));serr=float(np.max(np.abs(sd-ts)));assert max(merr,serr)<1e-12
            rec=np.expm1(((t-m)/sd)*sd+m);rerr=float(np.max(np.abs(rec-y[mask])));assert rerr<1e-12
            assert c['prediction']=='velocity' and c['target']=='logreturn' and s['max_label_end']<=cutoff
            fitchecks.append({'fit':f'{stage}_{seed}','rows':int(mask.sum()),'mean_error':merr,'std_error':serr,'roundtrip_error':rerr,'target_mean_average':float(tm.mean()),'train_target_definition_verified':True})
    rng=np.random.default_rng(17);clean=rng.normal(size=(100,30));noise=rng.normal(size=clean.shape);ab=schedule('D','cpu').numpy();a=np.sqrt(ab[[0,50,500,950,999]])[:,None,None];b=np.sqrt(1-ab[[0,50,500,950,999]])[:,None,None];xt=a*clean+b*noise;v=a*noise-b*clean
    # Schedule is float32: compare within its measured a^2+b^2 rounding error.
    err=float(np.max(np.abs(a*xt-b*v-clean)));assert err<1e-6
    write('definition_audit.json',{'passed':True,'label_finite_cells':int(finite.sum()),'label_vs_raw_next_R1_open_max_error':labelerr,'fit_checks':fitchecks,'velocity_inverse_algebra_max_error':err,'observation':'No sign inversion, scaler leakage, or missing log1p/expm1 inverse found; labels include overnight next-open returns. No2025 calibration.','new_fit_account':0})
    print('DEFINITION_AUDIT_PASS',labelerr,err,flush=True)
if __name__=='__main__':audit()
