"""Copy the established engines, replacing only candidate construction/output."""
from pathlib import Path
import hashlib,json
ROOT=Path(__file__).resolve().parent;PREP=ROOT.parent/'DeepAries_본대회준비_20261010'
variants=['cash','equal31_buy_hold','diffolio_LW_RISK25','training_prior_risk_1_budget95','original_submission','fresh_input','fresh_covariance']+[f'nonlinear_h{h}_b{b}_{style}' for h in [7,35] for b in [10,25,50] for style in ['absolute','rank']]
variants += [f'nonlinear_h{h}_b{b}_residual_daily' for h in [7,35] for b in [25,50]] + [f'nonlinear_h35_b{b}_{style}_daily' for b in [10,25,50] for style in ['absolute','rank']] + [f'{mode}_h{h}_b25_residual_daily' for mode in ['llm2','deterministic'] for h in [7,35]] + [f'rankencoder_b{b}_{style}' for b in [10,25,50] for style in ['absolute','residual']]
variants += ['horizon_5','horizon_20','horizon_dynamic']
variants += [f'ppo_s{seed}_e{epoch}' for seed in [21,22] for epoch in [16,32,48,64]]
variants += [f'rankencoder_b{b}_h20_{style}' for b in [10,25,50] for style in ['absolute','residual']]
variants += [f'ranktree_h{h}_g{g}' for h in [7,35] for g in [50,100,200]]
variants += [f'llm3_h{h}_b25_residual_daily' for h in [7,35]]+[f'anchor_b{b}_h{h}_{style}' for b in [25,50] for h in [1,5,20] for style in ['absolute','residual']]
variants += [f'anchor_b{b}_h{h}_assimilated_{style}' for b in [25,50] for h in [1,5,20] for style in ['absolute','residual']]
variants += ['allocationrisk_1','allocationrisk_2','allocationrisk_4','allocationrisk_8','allocationridge_0.001','allocationridge_0.002','allocationridge_0.004']
variants += [f'recentprior_b{b}_{mode}' for b in [10,25,50,75] for mode in ['frozen','rolling']]
variants += [f'consistentprior_b{b}_{mode}' for b in [25,50,75] for mode in ['frozen','rolling']]+['consistentllm_b50_frozen','consistentllm_b50_rolling']
variants += [f'unitprior_b{b}_{mode}' for b in [20,25,30,40,50] for mode in ['frozen','rolling']]+['precisionprior_frozen','precisionprior_rolling','meanunits_simple','meanunits_lognormal','meanunits_lognormal_risk1']
variants += ['contract_legacy','contract_nomask','unitprior_b25_rolling_nomask','unitprior_b30_rolling_nomask','precisionprior_rolling_nomask']
variants += [f'unitprior_b{b}_rolling_m{m}' for b in [20,25] for m in [5,10,20,30]]
variants += [f'unitprior_b{b}_rolling_matched_r{r}' for b in [20,25] for r in [0,10,20,40,80]]
variants += [f'unitprior_b{b}_rolling_cov{c}_w{w}' for b in [20,25] for c in [25,50,100] for w in [60,126]]
variants += ['original_exact','unitprior_b20_rolling_exact','unitprior_b25_rolling_exact']
variants += ['unitprior_b25_rolling_gateh5','unitprior_b25_rolling_gateh20']
variants += [f'unitprior_b25_rolling{cov}_rot{r}' for cov in ['', '_cov25_w126'] for r in [10,30,100]]
variants += [f'unitprior_b25_rolling{cov}_risk{r}' for cov in ['', '_cov25_w126'] for r in [1,2,4]]
variants += [f'unitprior_b25_rolling{cov}_budget{b}' for cov in ['', '_cov25_w126'] for b in [90,95]]
variants += [f'unitprior_b{b}_rolling_cov25_w126_exposureb{e}' for b in [20,25] for e in [50,75]]
manifest=[]
for name in ['evaluate_candidates.py','evaluate_validation.py']:
    source=(PREP/name).read_text();s=source
    s=s.replace('ROOT=Path(__file__).resolve().parent','OUTPUT=Path(__file__).resolve().parent;ROOT=OUTPUT.parent/\'DeepAries_본대회준비_20261010\'')
    start=s.index('VARIANTS=');end=s.index('\n',s.index("'roundcost_seed14']",start))+1;s=s[:start]+'VARIANTS='+repr(variants)+'\n'+s[end:]
    if name=='evaluate_candidates.py':
        start=s.index('        cfg=json.loads');end=s.index("    if variant=='llm_regime_bounded25':",start)
        s=s[:start]+"        from candidate_policy import CandidateAgent\n        agent_factory=(lambda:Agent()) if variant=='fresh_input' else (lambda:CandidateAgent(variant))\n"+s[end:]
        s=s.replace("folder=ROOT/'experiments'","folder=OUTPUT/'experiments'")
    else:
        start=s.index('  cfg=json.loads');end=s.index('  from context import enrich',start)
        s=s[:start]+"  from candidate_policy import CandidateAgent\n  agent=Agent() if variant=='fresh_input' else CandidateAgent(variant)\n"+s[end:]
        s=s.replace("path=ROOT/'experiments", "path=OUTPUT/'experiments")
    # Scientific results only. All private market/account reads retain PREP root.
    s=s.replace('from context import enrich','from benchmark_inputs import enrich')
    s=s.replace("(ROOT/'candidate_results.json')","(OUTPUT/'candidate_results.json')").replace("(ROOT/'candidate_ranks.json')","(OUTPUT/'candidate_ranks.json')").replace("(ROOT/'candidate_ranks.csv')","(OUTPUT/'candidate_ranks.csv')").replace("(ROOT/'validation_comparison.json')","(OUTPUT/'validation_comparison.json')")
    s=s.replace("(ROOT/'experiments'/scenario/name/'summary.json')","(OUTPUT/'experiments'/scenario/name/'summary.json')").replace("(ROOT/'experiments/actual_validation_dates_replay'/v/'summary.json')","(OUTPUT/'experiments/actual_validation_dates_replay'/v/'summary.json')")
    (ROOT/name).write_text(s);manifest.append(dict(source=str(PREP/name),source_sha256=hashlib.sha256(source.encode()).hexdigest(),copy_sha256=hashlib.sha256(s.encode()).hexdigest(),changes='candidate construction, variants and scientific result destinations only'))
(ROOT/'engine_copy_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
