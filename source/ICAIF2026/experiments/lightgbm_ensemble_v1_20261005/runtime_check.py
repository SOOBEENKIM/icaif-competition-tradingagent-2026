"""Bounded functional check after sharing the native OpenMP runtime."""
import sys,numpy as np
from common import H,R,BUNDLE,Budget,write,sha
sys.path.insert(0,str(R))
from predictor import IndependentLightGBM,mixture
from models.diffolio_v6_DIV.runtime.predictor import CorrectedDiffolio
import torch

def main():
    torch.set_num_threads(4);print('SHARED_RUNTIME_IMPORTED',flush=True)
    gf=np.load(H/'gbm_features.npz');d=np.load(BUNDLE/'inputs/diffolio_features.npz')
    gb_checks=[]
    for year in [2024,2025]:
        p=IndependentLightGBM(year)
        ii=np.flatnonzero(np.char.startswith(gf['days'],str(year)))
        # This is a genuine repeated inference check, not reused prediction.
        Budget().use('origins',len(ii),f'OpenMP_relocation_reprediction_{year}')
        mu=p.model.predict(gf['features'][ii].reshape(-1,len(p.names)),num_threads=4).reshape(-1,30)
        error=max(float(np.max(np.abs(mu[j]-np.load(H/f'forecasts/G_{year}/{gf["days"][i]}.npz')['log_mean']))) for j,i in enumerate(ii))
        assert error==0.;gb_checks.append({'year':year,'origins':len(ii),'maximum_mean_difference':error})
    print('ALL_GBM_PREDICTIONS_UNCHANGED',flush=True)
    day='2025-01-02';j=int(np.flatnonzero(d['days']==day)[0]);m=CorrectedDiffolio(20261005,device='cpu')
    ss=m.predict(d['asset'][j:j+1],d['market'][j:j+1]);cached=np.load(BUNDLE/f'forecasts/SHRINK_20261005_2025/{day}.npz');error=float(np.max(np.abs(np.log1p(ss).mean(axis=0)-cached['log_mean'])));assert error<1e-6
    gb=np.load(H/f'forecasts/G_2025/{day}.npz')['samples'];mixed=mixture(ss,gb)
    write('combined_process_check.json',{'passed':True,'distribution_shape':list(mixed.shape),'gb_checks':gb_checks,'Diffolio_CPU_log_mean_max_error':error,'separate_package_namespaces':True,'financial_account':False,'not_live_feed':True,'extra_Diffolio_runtime_origin':1,'source_sha256':sha(__file__)})
    print('COMBINED_PROCESS_PASS',mixed.shape,error,flush=True)
if __name__=='__main__':main()
