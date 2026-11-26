"""Fixed return floor and metric dominance; no changing leaderboard cohort."""
from pathlib import Path
import hashlib,json
ROOT=Path(__file__).resolve().parent
contract=json.loads((ROOT/'experiment_contract.json').read_text());refs=contract['reference_metrics'];primary=contract['primary_scenario'];rows=[];eligible=[]
for folder in sorted((ROOT/'experiments'/primary).iterdir()):
    name=folder.name;files=[ROOT/'experiments'/s/name/'summary.json' for s in refs]
    if not all(p.exists() for p in files):continue
    summaries={s:json.loads(p.read_text()) for s,p in zip(refs,files)};v=summaries[primary];b=refs[primary];tol=1e-12
    checks={}
    for s,z in summaries.items():checks['return_floor_'+s]=z['cumulative_return']>=refs[s]['cumulative_return']-tol
    checks['primary_Sharpe_not_lower']=v['sharpe_ratio']>=b['sharpe_ratio']-tol
    checks['primary_drawdown_not_higher']=v['maximum_drawdown']<=b['maximum_drawdown']+tol
    checks['primary_turnover_not_higher']=v['turnover']<=b['turnover']+tol
    improvements={'sharpe_ratio':v['sharpe_ratio']-b['sharpe_ratio'],'maximum_drawdown':b['maximum_drawdown']-v['maximum_drawdown'],'turnover':b['turnover']-v['turnover']}
    checks['two_meaningful_nonreturn_improvements']=sum(improvements[k]>=t for k,t in contract['minimum_meaningful_changes'].items())>=2
    checks['equity_exposure_not_materially_lower']=v['average_stock_exposure']>=contract['average_stock_exposure_minimum_primary']
    record=dict(candidate=name,qualified=all(checks.values()),checks=checks,primary_changes={k:v[k]-b[k] for k in ['cumulative_return','sharpe_ratio','maximum_drawdown','turnover','average_stock_exposure']},summaries=summaries)
    rows.append(record)
    if record['qualified']:eligible.append(name)
report=dict(reference=contract['reference_policy'],comparison_contract_sha256=hashlib.sha256((ROOT/'experiment_contract.json').read_bytes()).hexdigest(),candidates_with_all_three_results=len(rows),qualified_candidates=eligible,results=rows,unseen_future_test=False,official_uploads=0,external_LLM_calls=0)
(ROOT/'return_floor_audit.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(dict(completed_candidates=len(rows),qualified=eligible)))
