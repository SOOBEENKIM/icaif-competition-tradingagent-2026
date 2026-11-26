"""Offline causal-source, forecast, restart and baseline-preservation checks."""
from pathlib import Path
import sys,json,hashlib,time
import numpy as np,torch,joblib,pandas as pd
ROOT=Path(__file__).resolve().parent;WS=ROOT.parents[1]
sys.path.insert(0,str(ROOT/'runtime/agent'));sys.path.insert(0,str(ROOT/'dependencies'))
from candidate_policy import CandidateAgent
from aligned_source import build_feature_bars,SYMBOLS

def main():
    preservation=json.loads((ROOT/'BASELINE_PRESERVATION.json').read_text());old=Path(preservation['path'])
    bad=[n for n,h in preservation['files_sha256'].items() if hashlib.sha256((old/n).read_bytes()).hexdigest()!=h]
    assert not bad and hashlib.sha256((WS/'outputs/ACTIVE_CANDIDATE.json').read_bytes()).hexdigest()==preservation['active_candidate_sha256']
    original=json.loads(next((ROOT.parent/'DeepAries_라운드뉴스LLM_20261010/inputs').glob('mock-*_price_only.json')).read_text())['observation']
    o=dict(original,cash=1e6,shares=[0.]*30,decision_clock=0)
    baseline=CandidateAgent('runtime_baseline');baseline_answer=baseline.decide(o)
    agent=CandidateAgent('runtime_ensemble10_agent');started=time.time();answer=agent.decide(o);elapsed=time.time()-started
    aligned=agent.source.enrich(o);assert aligned['aligned_status']=='ok'
    spec=agent.spec;assert spec['no_2026_training_labels'] and spec['training_last_target']<'2026-01-01'
    assert np.isfinite(np.asarray(answer['detail']['predicted_returns'])).all()
    if answer['action']=='TRADE':
        w=np.array(list(answer['weights'].values()));assert w.min()>=0 and w.max()<=answer['detail']['actual_asset_cap']+1e-10 and w.sum()<=answer['detail']['actual_stock_budget_limit']+1e-10
    # Decisions must be deterministic across restart with identical core state.
    clone=CandidateAgent('runtime_ensemble10_agent');clone.core.startup_state=agent.core.startup_state.copy();clone.core.peak=agent.core.peak;clone.core.first=agent.core.first;clone.core.next_clock=agent.core.next_clock
    restored=clone.decide(o);assert answer['action']==restored['action']
    if answer['weights']:assert np.allclose(list(answer['weights'].values()),list(restored['weights'].values()),rtol=0,atol=1e-12)
    # Complete synthetic source windows; future/missing/duplicate/bad candles.
    day='2026-10-09';end=pd.Timestamp(day+' 10:00',tz='America/New_York').tz_convert('UTC');start=end-pd.Timedelta(minutes=30)
    probe=dict(session_date=day,round_number=2,as_of=(end+pd.Timedelta(minutes=10)).isoformat(),decision_cutoff_utc_exclusive=(end+pd.Timedelta(minutes=25)).isoformat())
    rows=[dict(bar_start_utc=t.isoformat(),open=100.,high=101.,low=99.,close=100.5,volume=1000.) for t in pd.date_range(start,periods=30,freq='min')]
    bars={s:list(rows) for s in SYMBOLS};valid=build_feature_bars(probe,bars,np.full(30,100.),np.full(30,100000.));assert valid['aligned_status']=='ok'
    future=dict(rows[0],bar_start_utc=(end+pd.Timedelta(minutes=5)).isoformat(),close=500.,high=500.)
    with_future={s:rows+[future] for s in SYMBOLS};assert build_feature_bars(probe,with_future,np.full(30,100.),np.full(30,100000.))['aligned_intraday']==valid['aligned_intraday']
    for broken in [rows[:-1],rows+[rows[0]],[dict(v,low=102.) for v in rows]]:
        damaged=dict(bars);damaged[SYMBOLS[0]]=broken;assert build_feature_bars(probe,damaged,np.full(30,100.),np.full(30,100000.))['aligned_status']=='fallback'
    changed=dict(probe,as_of=(end-pd.Timedelta(minutes=1)).isoformat());assert build_feature_bars(changed,bars,np.full(30,100.),np.full(30,100000.))['aligned_status']=='fallback'
    report=dict(baseline_source_unchanged=True,active_pointer_unchanged=True,source_tests=['complete_window','future_bars_ignored','missing_minute_rejected','duplicate_rejected','bad_ohlcv_rejected','unobserved_bar_rejected'],no2026_labels=True,caps_budget_valid=True,state_restart_parity=True,first_decision_seconds=elapsed,baseline_action=baseline_answer['action'],candidate_action=answer['action'],model_bytes=(ROOT/'lightgbm_h7.joblib').stat().st_size,external_llm_calls=0,uploads=0)
    (ROOT/'VERIFICATION.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)

if __name__=='__main__':main()
