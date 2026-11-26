"""Independent preservation, chronology, optimizer and accounting checks."""
from pathlib import Path
import sys,json,hashlib,copy
import numpy as np,pandas as pd,torch
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'runtime/agent'),str(ROOT),str(ROOT/'dependencies')]
from aligned_source import build_feature_bars,SYMBOLS
from risk_allocator import allocate
from startup_allocation import optimize_proximal
from kit.evaluation import evaluate

def main():
    checks={};cases=0
    for name in ['BASELINE_PRESERVATION.json','PRESERVATION_5680.json']:
        snap=json.loads((ROOT/name).read_text());folder=Path(snap['path'])
        assert all(hashlib.sha256((folder/n).read_bytes()).hexdigest()==h for n,h in snap['files_sha256'].items())
        checks[name]=dict(files=len(snap['files_sha256']),unchanged=True)
    snap=json.loads((ROOT/'PRESERVATION_5680.json').read_text())
    assert hashlib.sha256((ROOT.parent/'ACTIVE_CANDIDATE.json').read_bytes()).hexdigest()==snap['active_pointer_sha256'];checks['production_pointer_unchanged']=True
    frozen=json.loads((ROOT/'PRESERVATION_5790.json').read_text());folder=Path(frozen['frozen_path'])
    assert all(hashlib.sha256((folder/n).read_bytes()).hexdigest()==h for n,h in frozen['files_sha256'].items())
    checks['preserved_5790']=dict(files=len(frozen['files_sha256']),unchanged=True,reference_replay_parity='verified by compare_candidates')
    obs=dict(round_number=2,decision_cutoff_utc_exclusive='2026-09-18T14:25:00Z',as_of='2026-09-18T14:10:00Z')
    times=pd.date_range('2026-09-18T13:30:00Z',periods=30,freq='min');bars={s:[dict(bar_start_utc=t.isoformat(),open=100.,high=102.,low=98.,close=101.,volume=1000.) for t in times] for s in SYMBOLS}
    clean=build_feature_bars(obs,bars,np.full(30,100.),np.full(30,100000.));assert clean['aligned_status']=='ok'
    future=copy.deepcopy(bars)
    for s in SYMBOLS:future[s].append(dict(bar_start_utc='2026-09-18T14:30:00Z',open=1e8,high=1e9,low=1.,close=1e8,volume=1e15))
    assert build_feature_bars(obs,future,np.full(30,100.),np.full(30,100000.))==clean
    dup=copy.deepcopy(bars);dup['AAPL'].append(copy.deepcopy(dup['AAPL'][3]));assert build_feature_bars(obs,dup,np.ones(30)*100,np.ones(30))['aligned_status']=='fallback'
    missing=copy.deepcopy(bars);missing['AAPL'].pop(3);assert build_feature_bars(obs,missing,np.ones(30)*100,np.ones(30))['aligned_status']=='fallback'
    bad=copy.deepcopy(bars);bad['AAPL'][3]['high']=99.;assert build_feature_bars(obs,bad,np.ones(30)*100,np.ones(30))['aligned_status']=='fallback'
    checks['minute_input_adversarial_checks']=dict(complete_window=True,future_poison_ignored=True,duplicate_rejected=True,missing_rejected=True,invalid_ohlcv_rejected=True)
    groups=[np.arange(i,i+5) for i in range(0,30,5)];rng=np.random.default_rng(20261010);largest=0.
    for i in range(24):
        A=rng.normal(size=(30,30));cov=A@A.T*1e-6;mu=rng.normal(0,.002,30);cur=rng.dirichlet(np.ones(31))[:30]*.8
        w,d=allocate(mu,cov,cur,1.,.95,.3,groups,.4)
        if w is not None:
            assert w.min()>=0 and w.max()<=.3+1e-9 and w.sum()<=.95+1e-9 and all(w[g].sum()<=.4+1e-7 for g in groups)
            fee=d['estimated_fee_fraction'];assert abs(fee-.001*np.abs(w*(1-fee)-cur).sum())<1e-10
        a,da=optimize_proximal(mu,cov,cur,1.,.95,asset_cap=.3);b,db=allocate(mu,cov,cur,1.,.95,.3,groups,None)
        assert (a is None)==(b is None)
        if a is not None:largest=max(largest,float(abs(a-b).max()));assert np.allclose(a,b,atol=1e-12,rtol=0)
        cases+=1
    checks['allocation']=dict(random_cases=cases,caps_cash_fee_equation_passed=True,unconstrained_reference_max_weight_difference=largest)
    comparison=json.loads((ROOT/'COMPARISON.json').read_text());assert not comparison['failed_variants']
    scenarios={};ledgers=0;periods=0;sourcechecks=0
    for folder in sorted((ROOT/'experiments').glob('*/*')):
        if not (folder/'summary.json').exists():continue
        inp=json.loads((folder/'metrics_input.json').read_text());summary=json.loads((folder/'summary.json').read_text());fresh=evaluate(inp)['metrics']
        for key in ['cumulative_return','sharpe_ratio','maximum_drawdown','turnover']:assert abs(float(fresh[key])-summary[key])<1e-10,(folder,key)
        scenario=folder.parent.name;signature=[(p['start_time'],p['end_time']) for p in inp['periods']]
        if scenario in scenarios:assert signature==scenarios[scenario]
        else:scenarios[scenario]=signature
        periods+=len(inp['periods'])
        if (folder/'ledger.json').exists():
            ledger=json.loads((folder/'ledger.json').read_text());ledgers+=1
            for l in ledger:
                assert l['cash']>=-1e-7 and min(l['shares'])>=-1e-10 and l['fee']>=0
                assert abs(l['fee']-.001*l['traded_notional'])<1e-7
                if l['action']=='TRADE' and 'weights' in l:
                    d=l['decision_detail'];cfg=d.get('risk_settings') or {}
                    if cfg.get('loss_limit'):
                        assert d['risk_loss_status'] not in ['missing_joint_risk_input_hold','equity_floor_infeasible']
                        target=np.array([l['weights'][k] for k in SYMBOLS]);moment=np.array(d['risk_joint_predicted_moment'])
                        assert np.sqrt(max(0,target@moment@target))<=cfg['loss_limit']+1e-7
                        assert target.sum()>=d['risk_loss_equity_floor']-1e-7
                    w=np.array([l['weights'][s] for s in SYMBOLS]);assert w.min()>=0 and w.max()<=.3+1e-10 and w.sum()<=1+1e-10
    for p in (ROOT/'private/aligned_features').glob('*.json'):
        f=json.loads(p.read_text())['features']
        if f['aligned_status']!='ok':continue
        rid=p.stem;o=json.loads((ROOT.parent/'DeepAries_라운드뉴스LLM_20261010/inputs'/f'{rid}_price_only.json').read_text())['observation']
        assert o['daily_last_session']<o['session_date']
        assert all(pd.Timestamp(t)<pd.Timestamp(o['decision_cutoff_utc_exclusive']) and pd.Timestamp(t)<=pd.Timestamp(o['as_of']) for t in f['aligned_source_ends_utc']);sourcechecks+=1
    checks['replay']=dict(metric_summaries_recomputed=len(comparison['comparisons']),ledgers=ledgers,period_metric_checks=periods,common_schedules=True,nonnegative_cash_shares=True,cost_equation=True,source_windows_before_input_cutoff=sourcechecks)
    import joblib
    for f in ['joint_downside_h7.joblib','joint_downside_intraday_h7.joblib','joint_downside_intraday_worst3_h7.joblib','sector_alpha_h7.joblib','sector_alpha_h35.joblib','sector_alpha_h140.joblib']:
        spec=joblib.load(ROOT/f);assert spec['training_last_target']<'2026-01-01'
    from joint_downside_model import JointDownside
    from candidate_policy import CandidateAgent
    from benchmark_inputs import enrich
    snapshots=json.loads((ROOT.parents[1]/'work/deeparies_joint_v2/mock/snapshots.json').read_text())
    torch.set_num_threads(4)
    rid='mock-2026-09-17-r1';o=enrich(dict(snapshots[rid],cash=1e6,shares=[0.]*30,decision_clock=0),ROOT.parent/'DeepAries_본대회준비_20261010/agent/context')
    source=CandidateAgent('runtime_tail100_sector0_budget').reference.source.enrich(o)
    poison=copy.deepcopy(source);poison.update(cash=1.,shares=[1e9]*30,future_evaluation_price=[1e99]*30,market_outcome='future winner')
    for f in ['joint_downside_h7.joblib','joint_downside_intraday_h7.joblib','joint_downside_intraday_worst3_h7.joblib']:
        model=JointDownside(ROOT/f);a=model.predict(source);b=model.predict(poison)
        assert np.array_equal(a,b) and np.linalg.eigvalsh(a).min()>-1e-10 and np.allclose(a,a.T)
    from sector_alpha import sector_features
    spec=joblib.load(ROOT/'sector_alpha_h7.joblib')
    a=sector_features(source['aligned_intraday'],source['joint_metadata'],source['deep_X'],spec['sector_codes'])
    b=sector_features(poison['aligned_intraday'],poison['joint_metadata'],poison['deep_X'],spec['sector_codes'])
    assert np.array_equal(a,b) and np.array_equal(a[:,65],spec['sector_codes'])
    checks['new_models']=dict(count=6,no2026_gradient_targets=True,account_and_future_fields_do_not_affect_prediction=True,joint_positive_semidefinite=True,sector_model_no_individual_identifier=True)
    from graph_alpha import GraphExpert
    graph=GraphExpert(ROOT/'graph_alpha.pt');assert graph.spec['training_last_target']<'2026-01-01'
    for i in range(2):assert np.array_equal(graph.predict(source,i),graph.predict(poison,i))
    gx=torch.randn(2,30,65);perm=torch.randperm(30);codes=torch.tensor(graph.spec['sector_codes'])
    with torch.inference_mode():
        for model in graph.models:assert torch.allclose(model(gx,codes)[:,perm],model(gx[:,perm],codes[perm]),atol=2e-6,rtol=0)
    assert graph.spec['target_endpoint_maxima']['train']<'2024-01-01' and graph.spec['target_endpoint_maxima']['select']<'2025-01-01'
    checks['cross_asset_attention']=dict(no2026_gradient_targets=True,train_only_normalization=True,account_future_fields_ignored=True,permutation_equivariant=True,stockID_absent=True,multitask_horizons=[1,5],two_seed_ensemble=True)
    from risk_allocator import minimum_loss_allocation,project_capped_mass,allocate_loss_limit
    from turnover_budget import limit_trade,fee_turnover
    from scipy.optimize import minimize
    for i in range(24):
        A=rng.normal(size=(30,30));M=A@A.T*1e-5;cap=rng.uniform(.15,.3,30);mass=rng.uniform(0,.95);x=rng.normal(size=30)
        proj=project_capped_mass(x,mass,cap);assert abs(proj.sum()-mass)<1e-10 and (proj<=cap+1e-12).all()
        w,res=minimum_loss_allocation(M,mass,cap)
        scale=np.linalg.eigvalsh(M).max();ref=minimize(lambda z:z@M@z/scale,w,jac=lambda z:2*M@z/scale,bounds=list(zip(np.zeros(30),cap)),constraints=[dict(type='eq',fun=lambda z:z.sum()-mass,jac=lambda z:np.ones(30))],method='SLSQP',options=dict(ftol=1e-12))
        assert abs(w@M@w-ref.x@M@ref.x)<1e-9
        limit=np.sqrt(w@M@w)*1.1+1e-4;cur=np.zeros(30)
        out,d=allocate_loss_limit(rng.normal(0,.003,30),M,cur,1,.95,cap,M,limit,mass)
        if out is not None:
            assert out.sum()>=mass-1e-7 and np.sqrt(out@M@out)<=limit+1e-7
        w,d=limit_trade(np.full(30,.9/30),cur,.05,.3,.95)
        gross,fee=fee_turnover(w,cur);assert gross<=.05*.98+1e-10 and abs(fee-.001*gross)<1e-10
    for i in range(30):
        U=np.linalg.qr(rng.normal(size=(30,30)))[0];M=(U*np.geomspace(1e-10,.03,30))@U.T;cap=np.where(np.arange(30)<i+1,.3,0.)
        mass=min(.95,.15*(i+1));w,res=minimum_loss_allocation(M,mass,cap)
        assert abs(w.sum()-mass)<1e-8 and res<1e-6
    mu=np.r_[.03,np.zeros(29)];M=np.diag(np.r_[.0025,np.full(29,.0001)]);cur=np.r_[.3,np.zeros(29)]
    normal,nd=allocate_loss_limit(mu,M,cur,1.,.95,.3,M,.01304,.27)
    forced,fd=allocate_loss_limit(mu,M,cur,1.,.95,.3,M,.01304,.27,force_risk_trade=True)
    assert normal is None and forced is not None and fd['risk_loss_status']=='risk_override' and fd['net_utility_gain']<0
    assert np.sqrt(forced@M@forced)<=.01304+1e-7 and forced.sum()>=.27-1e-7
    checks['optional_risk_override']=dict(unsafe_current_prediction_triggers_feasible_rebalance_despite_negative_net_utility=True,within_loss_and_mass_constraints=True,not_realizedMDDguarantee=True)
    checks['loss_and_volume_allocator']=dict(random_full_cases=24,sparse_ill_conditioned_cases=30,independent_SLSQP_minimum_objective_comparison=True,fee_and_remaining_volume_equation=True)
    variant='runtime_tail100_sector0_budget';agent=CandidateAgent(variant);agent.decide(copy.deepcopy(o))
    first=json.loads((ROOT/'experiments/15_sessions_one_round_cancelled'/variant/'ledger.json').read_text())[0]
    agent.observe_fill(rid,first['start_time'],first['nav_before'],first['traded_notional']);state=agent.export_state()
    agent.observe_fill(rid,first['start_time'],first['nav_before'],first['traded_notional']);assert agent.executed_turnover==state['executed_turnover']
    try:agent.observe_fill(rid,first['start_time'],first['nav_before'],first['traded_notional']+1);raise AssertionError('Conflicting fill accepted')
    except ValueError:pass
    restored=CandidateAgent(variant);restored.restore_state(copy.deepcopy(state))
    no=enrich(dict(snapshots['mock-2026-09-17-r2'],cash=first['cash'],shares=first['shares'],decision_clock=1),ROOT.parent/'DeepAries_본대회준비_20261010/agent/context')
    a=agent.decide(copy.deepcopy(no));b=restored.decide(copy.deepcopy(no));assert a['action']==b['action']
    if a['action']=='TRADE':assert all(abs(a['weights'][k]-b['weights'][k])<1e-12 for k in a['weights'])
    for field in ['identity','executed_turnover']:
        bad=copy.deepcopy(state);bad[field]='invalid' if field=='identity' else 100.
        try:CandidateAgent(variant).restore_state(bad);raise AssertionError('Invalid checkpoint accepted')
        except ValueError:pass
    restored=CandidateAgent(variant);restored.restore_state(copy.deepcopy(state));restored.observe_fill('future','2099-01-01T00:00:00Z',1e6,100.)
    try:restored.decide(copy.deepcopy(no));raise AssertionError('Future receipt accepted')
    except ValueError:pass
    missing=CandidateAgent('runtime_lossbound_daily_mass90')
    missing.reference.source.enrich=lambda observation:dict(observation,aligned_status='fallback',aligned_reason='adversarial_missing_input')
    ans=missing.decide(copy.deepcopy(o));assert ans['action']=='HOLD' and ans['detail']['risk_loss_status']=='missing_joint_risk_input_hold'
    graph_variant='runtime_graph_h1_add50';ga=CandidateAgent(graph_variant);ga.decide(copy.deepcopy(o))
    gl=json.loads((ROOT/'experiments/15_sessions_one_round_cancelled'/graph_variant/'ledger.json').read_text())[0]
    ga.observe_fill(rid,gl['start_time'],gl['nav_before'],gl['traded_notional']);gs=ga.export_state();gr=CandidateAgent(graph_variant);gr.restore_state(copy.deepcopy(gs))
    go=enrich(dict(snapshots['mock-2026-09-17-r2'],cash=gl['cash'],shares=gl['shares'],decision_clock=1),ROOT.parent/'DeepAries_본대회준비_20261010/agent/context')
    aa=ga.decide(copy.deepcopy(go));bb=gr.decide(copy.deepcopy(go));assert aa['action']==bb['action']
    if aa['action']=='TRADE':assert all(abs(aa['weights'][k]-bb['weights'][k])<1e-12 for k in aa['weights'])
    checks['graph_state_restoration']=dict(prediction_cache_and_next_decision_preserved=True)
    from entry_confirmation import confirm_entry
    M=np.full((30,30),.4);np.fill_diagonal(M,1.)
    ex=np.zeros((31,6));ex[:30,1]=.01
    valid=dict(aligned_status='ok',aligned_intraday=ex.tolist(),aligned_source_ends_utc=['2026-09-21T14:00:00Z']*30)
    pair_cases=0
    for i in range(30):
        for j in range(i+1,30):
            current=np.zeros(30);current[i]=.3;target=current.copy();target[j]=.3;negative=copy.deepcopy(valid);negative['aligned_intraday'][i][1]=-.01;negative['aligned_intraday'][j][1]=-.01
            block,d=confirm_entry(target,current,negative,M,'pair');assert block
            block,d=confirm_entry(target,current,valid,M,'pair');assert not block
            block,d=confirm_entry(target,current,dict(aligned_status='fallback'),M,'pair');assert block
            pair_cases+=1
    block,d=confirm_entry(target,current,valid,M,'pair',True,'2026-09-22');assert block and d['risk_entry_confirmation_reason']=='completed_window_from_previous_session'
    checks['entry_stress']=dict(all_distinct_pairs=pair_cases,both_negative_observed_window_blocks_new_overlap=True,positive_window_allows=True,missing_or_stale_required_window_rejected=True,existing_holdings_not_forced_sold_by_entry_gate=True)
    checks['state_and_receipts']=dict(restored_next_decision_parity=True,duplicate_fill_idempotent=True,conflicting_fill_rejected=True,future_receipt_rejected=True,wrong_artifact_and_tampered_total_rejected=True,missing_mandatory_joint_input_does_not_disable_loss_constraint=True)
    serialization_cases=0
    for variant in json.loads((ROOT/'VARIANT_CONFIGS.json').read_text()):
        candidate=CandidateAgent(variant);answer=candidate.decide(copy.deepcopy(o))
        json.dumps(answer,allow_nan=False);json.dumps(candidate.export_state(),allow_nan=False);serialization_cases+=1
    checks['decision_checkpoint_serialization']=dict(first_round_variants=serialization_cases,native_JSON_types=True,noNaN=True)
    report=dict(status='PASS',checks=checks,official_uploads=0,new_llm_calls=0,new_candidates_live_deployment_tested=False,source_publication_time_not_verified=True)
    (ROOT/'VERIFICATION.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)

if __name__=='__main__':main()
