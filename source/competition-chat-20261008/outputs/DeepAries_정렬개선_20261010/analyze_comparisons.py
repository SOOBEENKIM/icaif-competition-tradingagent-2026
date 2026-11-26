"""Every candidate faces the same six controls; no differing-cohort scores."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from evaluate_candidates import VARIANTS
ROOT=Path(__file__).resolve().parent
CONTROLS=VARIANTS[:6]
SCENARIOS=['complete_11_sessions','15_sessions_one_round_cancelled','actual_validation_dates_replay']
DIRECTIONS=dict(cumulative_return=False,sharpe_ratio=False,maximum_drawdown=True,turnover=True)
def load(name,scenario):
    p=ROOT/'experiments'/scenario/name/'summary.json'
    return json.loads(p.read_text()) if p.exists() else None
def compare(name,rounded):
    rows=[]
    for s in SCENARIOS:
        f=pd.DataFrame([load(n,s) for n in [*CONTROLS,name]])
        for k,asc in DIRECTIONS.items():
            v=f[k].round(10) if rounded else f[k]
            f[k+'_rank']=v.rank(method='average',ascending=asc)
        f['mean_metric_rank']=f[[k+'_rank' for k in DIRECTIONS]].mean(axis=1)
        rows.extend(f.to_dict('records'))
    return rows
def main():
    complete=[n for n in VARIANTS[6:] if all(load(n,s) is not None for s in SCENARIOS)]
    result=[]
    for n in complete:
        exact=compare(n,False);stable=compare(n,True)
        scores=lambda rows:{k:float(np.mean([r['mean_metric_rank'] for r in rows if r['policy']==k])) for k in [*CONTROLS,n]}
        summaries=[load(n,s) for s in SCENARIOS]
        delta=[]
        for s,r in zip(SCENARIOS,summaries):
            old=load('current_verified_candidate',s)
            delta.append(dict(scenario=s,**{k:r[k]-old[k] for k in [*DIRECTIONS,'total_fees','average_stock_exposure','trade_rounds']}))
        result.append(dict(candidate=n,exact_scores=scores(exact),rounded_1e10_scores=scores(stable),summaries=summaries,delta_from_preserved=delta,rank_details_rounded=stable))
    result.sort(key=lambda r:(r['rounded_1e10_scores'][r['candidate']],-r['summaries'][1]['cumulative_return']))
    report=dict(complete_candidates=len(complete),same_fixed_controls=CONTROLS,diagnostic_scenarios=SCENARIOS,eleven_day_subset_of_fifteen=True,previously_inspected_development_data=True,not_independent_holdout=True,ranking_tie_sensitivity_decimal_places=10,LLM_calls=0,uploads=0,candidates=result)
    (ROOT/'all_comparison_results.json').write_text(json.dumps(report,indent=2)+'\n')
    for r in result[:12]:
        print(json.dumps(dict(candidate=r['candidate'],score=r['rounded_1e10_scores'][r['candidate']],controls=r['rounded_1e10_scores'],returns=[x['cumulative_return'] for x in r['summaries']],exposure=[x['average_stock_exposure'] for x in r['summaries']])),flush=True)
if __name__=='__main__':main()
