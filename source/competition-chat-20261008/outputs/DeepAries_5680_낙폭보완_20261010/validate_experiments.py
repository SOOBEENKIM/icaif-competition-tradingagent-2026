"""Independent preservation, chronology, optimizer and accounting checks."""
from pathlib import Path
import sys,json,hashlib,copy
import numpy as np,pandas as pd,torch
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'runtime/agent'),str(ROOT)]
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
                    w=np.array([l['weights'][s] for s in SYMBOLS]);assert w.min()>=0 and w.max()<=.3+1e-10 and w.sum()<=1+1e-10
    for p in (ROOT/'private/aligned_features').glob('*.json'):
        f=json.loads(p.read_text())['features']
        if f['aligned_status']!='ok':continue
        rid=p.stem;o=json.loads((ROOT.parent/'DeepAries_라운드뉴스LLM_20261010/inputs'/f'{rid}_price_only.json').read_text())['observation']
        assert o['daily_last_session']<o['session_date']
        assert all(pd.Timestamp(t)<pd.Timestamp(o['decision_cutoff_utc_exclusive']) and pd.Timestamp(t)<=pd.Timestamp(o['as_of']) for t in f['aligned_source_ends_utc']);sourcechecks+=1
    checks['replay']=dict(metric_summaries_recomputed=len(comparison['comparisons']),ledgers=ledgers,period_metric_checks=periods,common_schedules=True,nonnegative_cash_shares=True,cost_equation=True,source_windows_before_input_cutoff=sourcechecks)
    spec=torch.load(ROOT/'aligned_encoder.pt',map_location='cpu',weights_only=False);assert spec['training_last_target']<'2026-01-01'
    from candidate_policy import CandidateAgent
    agent=CandidateAgent('runtime_aligned5_standard');torch.set_num_threads(4)
    p=next((ROOT.parent/'DeepAries_라운드뉴스LLM_20261010/inputs').glob('mock*_price_only.json'));o=json.loads(p.read_text())['observation'];a=agent.aligned_forecast(o)
    poison=copy.deepcopy(o);poison.update(cash=1.,shares=[1e9]*30,future_evaluation_price=[1e99]*30,market_outcome='future winner')
    b=agent.aligned_forecast(poison);assert np.array_equal(a,b)
    checks['aligned_forecaster']=dict(no2026_gradient_targets=True,account_and_future_fields_do_not_affect_forecast=True,feature_shape=[31,20,6],training_chronology='2021-2023train;2024select;2025audit;2021-2025refit')
    report=dict(status='PASS',checks=checks,official_uploads=0,new_llm_calls=0,new_candidates_live_deployment_tested=False,source_publication_time_not_verified=True)
    (ROOT/'VERIFICATION.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)

if __name__=='__main__':main()
