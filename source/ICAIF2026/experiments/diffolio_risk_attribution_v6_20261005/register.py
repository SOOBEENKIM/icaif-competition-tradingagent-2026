import json
from common import H,R,V5,read,write,sha,now

def main():
    assert not (H/'preregistration.json').exists()
    protected=json.loads((V5/'preregistration.json').read_text())['protected_hashes']
    for p in V5.rglob('*'):
        if p.is_file():protected[str(p)]=sha(p)
    doc=R/'docs/ICAIF2026_Diffolio_risk_v5_20261005.txt';protected[str(doc)]=sha(doc)
    reg={'started_utc':now().isoformat(),'scope':'risk cash transition attribution and one cause-grounded diversification change',
      'limits':{'accounts':106,'fits':0,'origins':0,'wall_seconds':3600,'heavy_concurrent':1},
      'planned_successful_accounts':102,'seeds':[20261004,20261005],
      'account_plan':{'baseline_fixed_path_fee0':20,'baseline_matched_uniform':20,'DIV_actual':20,'DIV_fixed_path_fee0':20,'DIV_matched_uniform':20,'baseline_regression_smoke':2},
      'diagnosis_before_new_accounts':{'2025Oct_binary_cap':'1 for all 15 days, both seeds',
        'seed04':'mean conditional top3 stock fraction .847307; selection relative to same instantaneous exposure uniform basket -23452.77 USD; realized NVDA contribution -9274.25, LLY -4191.38; fees1009.65; net-12028.33',
        'seed05':'stayed cash with risk permission on; cost-aware forecast gain gate did not allow purchase; not a macro-risk reentry block'},
      'single_change':'at R1, mix the BINARY proposed stock weights minimally with equal weights until top3 <=50% of stock exposure. Preserve current proposed total stock exposure. Apply also to an existing concentrated holding when original policy HOLDs. No forced purchase from cash.',
      'threshold_basis':'50% is a prespecified diversification design choice; no sweep over caps or reentry thresholds. Chosen after already-seen diagnostics, not pristine validation.',
      'unchanged':['SHRINK cached predictions','seeds/checkpoints','binary macro risk exit/reentry','25% partial target update','profit/fee gate','fee .001','30% per-stock cap','R1 only execution'],
      'attribution':'daily exact dollar identity on own post-fee NAV: full-stock equal-weight benchmark + loss avoided by cash - upside missed by cash + stock selection difference - fees = actual net P&L. Not independent tradable benchmark/CAGR; future returns scoring only.',
      'fee_counterfactual':'fee0 replay of frozen past-causal target path, not reoptimization at fee0; separates direct+compounded fee effect but excludes endogenous policy response to a different fee',
      'matched_control':'same source decision-day target exposure; HOLD-day exposure marked at previous completed close; uniform allocation daily; target exposure, not identical realized intraday risk',
      'evaluation':'2024 annual and4 fixed15-day windows, carry unchanged configuration to already-seen2025 annual and4 windows. All outcomes retained. No new holdout, LLM, news, ensemble, live trade or external download.',
      'rank_protocol':'fixed7 comparators B0/B1/STOCK_ONLY/EW31_DAILY/TREND1/CURRENT/SCALED plus BINARY or DIV. Replace candidate in otherwise identical8-cohort; per-seed per-window average ranks then average4 windows2seeds. Also head-to-head metric differences.',
      'protected_hashes':protected,'source_hashes':{p.name:sha(p) for p in H.glob('*.py')}}
    write('preregistration.json',reg);write('execution_ledger.json',{'actual':{'accounts':0,'fits':0,'origins':0},'events':[]})
    print('REGISTERED',len(protected),'protected',flush=True)
if __name__=='__main__':main()
