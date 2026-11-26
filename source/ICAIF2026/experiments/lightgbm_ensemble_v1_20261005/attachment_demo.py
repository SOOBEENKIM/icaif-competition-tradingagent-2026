"""One local decision: saved independent LightGBM + frozen Diffolio distribution.

No labels, model refit, new account or external submission. This is a replay
attachment check, not a claim of a connected live market feed.
"""
import sys,json,argparse
import numpy as np
from common import H,R,BUNDLE,write,sha
from predictor import IndependentLightGBM,mixture
from risk_policy import risk_target
from signals import compute,close_matrix
from agent import constrained,VALIDATOR,SYMBOLS

def main():
    p=argparse.ArgumentParser();p.add_argument('--year',type=int,default=2025);p.add_argument('--seed',type=int,default=20261005);p.add_argument('--day',default='2025-01-02');a=p.parse_args()
    f=np.load(H/'gbm_features.npz');j=int(np.flatnonzero(f['days']==a.day)[0]);assert f['feature_end'][j]<a.day
    gb,mu=IndependentLightGBM(a.year).predict(f['features'][j])
    saved=H/'forecasts'/f'G_{a.year}'/(a.day+'.npz');assert np.array_equal(gb,np.load(saved)['samples'])
    dp=BUNDLE/'forecasts'/f'SHRINK_{a.seed}_{a.year}'/(a.day+'.npz');diff=np.load(dp)['samples'];combined=mixture(diff,gb)
    z=np.load(H/'quotes.npz');days,c=close_matrix(z['times'],z['quotes']);signal=compute(days,c)[a.day]
    # Starting from cash, exactly as the first round of an isolated evaluation.
    w,detail=risk_target('DIV',combined,np.zeros(30),signal);w=np.zeros(30) if w is None else constrained(w)
    decision={'submission_type':'decision','team_id':'LOCAL_RESEARCH_ONLY','team_token':'FAKE_LOCAL_ONLY','phase':'official','round_id':f'official-{a.day}-r1','weights':dict(zip(SYMBOLS,w.tolist()))}
    VALIDATOR.validate(decision)
    out={'date':a.day,'feature_end':str(f['feature_end'][j]),'feature_input_shape':[30,len(IndependentLightGBM(a.year).names)],'LightGBM_log_mean_output_shape':[30],'LightGBM_distribution_shape':list(gb.shape),'frozen_Diffolio_distribution_shape':list(diff.shape),'joint_mixture_shape':list(combined.shape),'allocation_stock_weights':decision['weights'],'allocation_cash_weight':float(1-w.sum()),'allocator_details':detail,'no_labels_loaded':True,'financial_fit_calls':0,'financial_accounts':0,'live_feed_connected':False,'real_submission':False,'LightGBM_file_hash':sha(H/'fits'/f'eval_{a.year}'/'booster.txt'),'Diffolio_cached_distribution_hash':sha(dp)}
    write('attachment_demo/flow.json',out);write('attachment_demo/decision.json',decision)
    import pandas as pd
    pd.DataFrame({'symbol':SYMBOLS+['CASH'],'weight':w.tolist()+[float(1-w.sum())]}).to_csv(H/'attachment_demo/all30_cash_weights.csv',index=False)
    print('ATTACHMENT_DEMO_OK',a.day,out['joint_mixture_shape'],'cash',out['allocation_cash_weight'],flush=True)
if __name__=='__main__':main()
