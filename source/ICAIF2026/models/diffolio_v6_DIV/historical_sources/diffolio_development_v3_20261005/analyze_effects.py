import json
import pandas as pd
from common import H,write

def main():
    df=pd.read_csv(H/'comparison.csv');effects=[]
    for (year,seed,win),g in df[df.candidate.isin(['F0P0','F0P1','F1P0','F1P1'])].groupby(['year','seed','window']):
        r={x.candidate:x for _,x in g.iterrows()}
        if len(r)!=4:continue
        for metric in ['CR','Sharpe','MDD','turnover','fees','exposure']:
            a,b,c,d=[float(r[k][metric]) for k in ['F0P0','F0P1','F1P0','F1P1']]
            effects.append({'year':int(year),'seed':int(seed),'window':str(win),'metric':metric,'F0P0':a,'F0P1':b,'F1P0':c,'F1P1':d,'input_effect_at_P0':c-a,'allocation_effect_at_F0':b-a,'input_effect_at_P1':d-b,'allocation_effect_at_F1':d-c,'interaction':d-c-b+a})
    pd.DataFrame(effects).to_csv(H/'factorial_effects.csv',index=False)
    diagnostics=[]
    sectors=[0]*5+[1]*5+[2]*5+[3]*5+[4]*5+[5]*5
    for p in sorted((H/'accounts').glob('*/target_path.json')):
        vals=[v for v in json.loads(p.read_text()).values() if v is not None]
        if not vals:continue
        import numpy as np
        w=np.asarray(vals);s=w.sum(axis=1);ok=s>1e-8;v=w[ok]/s[ok,None]
        diagnostics.append({'account':p.parent.name,'targets':len(vals),'mean_target_cash':float((1-s).mean()),'effective_stock_count':float((1/(v*v).sum(axis=1)).mean()) if len(v) else 0.,'largest_sector_fraction':float(np.stack([v[:,[i for i,x in enumerate(sectors) if x==j]].sum(axis=1) for j in range(6)],axis=1).max(axis=1).mean()) if len(v) else 0.})
    pd.DataFrame(diagnostics).to_csv(H/'concentration_diagnostics.csv',index=False)
    write('effects_notes.json',{'full_factorial_identifies_input_block_and_policy_effects':True,'input_block_combines_price_only_definition_and_freshness':True,'P1_preserves_current_desired_sum_not_entire_multiday_exposure_path':True,'EQ_controls_preserve_exact_P0_target_exposure_path_for_annual_diagnostics':True,'only_existing_data':'no new downloads','no_2025_tuning':True})
    print('EFFECT_ANALYSIS_DONE',flush=True)
if __name__=='__main__':main()
