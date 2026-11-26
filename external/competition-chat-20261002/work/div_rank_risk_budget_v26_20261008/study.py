"""Preregistered final-order diagnosis, with existing forecasts read-only."""
from pathlib import Path
import sys,time,fcntl
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'div_operational_v1_20261007'))
import common,replay
KINDS=('LW_RISK25',)
def check():
    p=common.read(HERE/'plan.json')
    assert time.time()-p['started_epoch']<p['seconds']
    for f in p['protected']:
        st=Path(f).stat();assert [st.st_size,st.st_mtime_ns]==p['stats'][f],f
def reserve(identity):
    check()
    with (HERE/'lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        p=HERE/'execution.json';v=common.read(p)
        assert v['accounts']<common.read(HERE/'plan.json')['limits']['accounts']
        if identity in v['started']:
            assert (HERE/'failed_accounts'/identity).exists(),'Duplicate attempt needs preserved failure evidence'
            identity=identity+':implementation_retry2'
            assert identity not in v['started']
        v['accounts']+=1;v['started'].append(identity);common.dump(p,v)
def register():
    assert not (HERE/'plan.json').exists()
    paths=list(common.read(HERE.parent/'div_covariance_shrinkage_v20_20261007/plan.json')['protected'])
    paths+=list(map(str,(HERE.parent/'div_continued_research_20261007').glob('*.py')))
    common.dump(HERE/'plan.json',{
      'started_epoch':time.time(),'seconds':7200,
      'limits':{'accounts':100,'fits':0,'neural_calls':0,'llm_calls':0,'uploads':0},
      'hypothesis':'The official score weights absolute drawdown and turnover equally with return and Sharpe. The existing500000 cash reserve is a fixed, unvalidated risk-sizing choice. Test ONE smaller active capital budget of250000 (reserve750000), keeping the best LW_PAST predictor, all means, covariance, holdings logic and fees unchanged. This is risk sizing, not claimed predictive alpha; lower absolute return is an expected tradeoff.',
      'kinds':list(KINDS),'reserve_usd':750000,'alpha':.25,'fee':.001,
      'parameters':{'active_initial_capital':250000,'existing_active_initial_capital':500000,'same_existing_forecast_and_seed':True,'reserve_is_fixed_dollars_not_daily_weight_rebalancing':True,'no_more_risk_budget_grid':True},
      'selection':'Evaluate the four2024 development windows with the same9preserved comparators plus this candidate. Freeze source before2025/2026 follow-up and44consecutive15-session replays. Both seeds reported. Do NOT substitute a different historical cohort or optimize Sharpe rounding.',
      'acceptance':'Lower mean four-metric rank and mean final position than LW_PAST for seed05 and both seeds combined over44windows. Explicitly show the return sacrificed, actual dollar stock exposure, cashlike sensitivity and paired uncertainty. No allcash or microscopic investment qualification; this is retrospective research, not future official rank.',
      'sources':['https://github.com/DeepIntoStreams/2026ICAIF_Trading_Agent_Competition','https://arxiv.org/html/2511.07014v2'],
      'protected':paths,'stats':{f:[Path(f).stat().st_size,Path(f).stat().st_mtime_ns] for f in paths}})
    common.dump(HERE/'execution.json',{'accounts':0,'fits':0,'neural_calls':0,'llm_calls':0,'uploads':0,'started':[]})
if __name__=='__main__':register()
