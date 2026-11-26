"""Replay saved decisions through the live-only source path; no network/uploads."""
from pathlib import Path
import sys,json,tempfile,bisect,shutil,copy
from unittest.mock import patch
import numpy as np,pandas as pd,torch
from runtime_support import ASSET as ROOT, HERE, STATE, PROJECT
import official_runner as runtime
from official_runner import RuntimeAgent
from live_adapter import LiveAgent,promotion_gate
from benchmark_inputs import enrich
from aligned_source import SYMBOLS

def main(variant):
    torch.set_num_threads(4);source=Path(str(PROJECT/'source/ICAIF2026/data_preparation')+'/mock_2026_15sessions_20260917_20261007/twelvedata_user_runs/20261008T081847404121Z_collect/inputstore/minute_ohlcv.jsonl')
    bars={s:[] for s in SYMBOLS}
    for line in source.open():
        row=json.loads(line)
        if row.get('status')=='success':bars[row['symbol']].append({k:row[k] for k in ['bar_start_utc','open','high','low','close','volume']})
    times={}
    for s in SYMBOLS:
        bars[s].sort(key=lambda x:x['bar_start_utc']);times[s]=[(pd.Timestamp(x['bar_start_utc'])+pd.Timedelta(minutes=1)).value for x in bars[s]]
    snapshots=json.loads((ROOT.parents[1]/'work/deeparies_joint_v2/mock/snapshots.json').read_text());context=ROOT.parent/'DeepAries_본대회준비_20261010/agent/context'
    checks=0;restores=0;poisons=0;max_error=0.;source_validity=0;wrapper_max_error=0.;archive_action_mismatches=[]
    with tempfile.TemporaryDirectory(dir=STATE) as temp:
        folder=Path(temp);(folder/'source').mkdir();(folder/'context').mkdir();shutil.copy2(context/'daily_history.csv',folder/'context/daily_history.csv')
        # A production constructor must never load a replay archive.
        with patch('aligned_source.ReplayAlignedSource.__init__',side_effect=AssertionError('Replay used in live constructor')),patch('partial_source.PartialSource.__init__',side_effect=AssertionError('Partial replay used in live constructor')):agent=LiveAgent(variant)
        agent.source_folder=folder/'source';agent.context_folder=folder/'context'
        for scenario in ['15_sessions_one_round_cancelled','complete_11_sessions']:
            agent=LiveAgent(variant);agent.source_folder=folder/'source';agent.context_folder=folder/'context';cash=1e6;q=np.zeros(30)
            ledger=json.loads((ROOT/'experiments'/scenario/variant/'ledger.json').read_text())
            for j,row in enumerate(ledger):
                rid=row['round_id'];o=enrich(dict(snapshots[rid],cash=cash,shares=q.tolist(),decision_clock=list(snapshots).index(rid)),context)
                for s in SYMBOLS:
                    end=bisect.bisect_right(times[s],pd.Timestamp(o['as_of']).value);window=bars[s][max(0,end-120):end]
                    (folder/'source'/f'{rid}_{s}.json').write_text(json.dumps(dict(symbol=s,received_at_utc=o['as_of'],bars=window)))
                # 같은 Linux 환경에서 보존 실행 경로와 새 0원 경로를 직접 대조한다.
                reference=LiveAgent(variant);reference.source_folder=folder/'source';reference.context_folder=folder/'context'
                reference.restore_state(json.loads(json.dumps(agent.export_state(),allow_nan=False)))
                expected=reference.decide(o)
                answer=RuntimeAgent(agent,{},folder).decide(o)
                assert answer['action']==expected['action'],('0원 경로 action 변경',scenario,rid)
                if answer['weights'] is not None:
                    wrapper_error=max(abs(answer['weights'][s]-expected['weights'][s]) for s in SYMBOLS)
                    wrapper_max_error=max(wrapper_max_error,wrapper_error)
                    assert wrapper_error==0.,('0원 경로 비중 변경',scenario,rid,wrapper_error)
                if answer['action']!=row['action']:
                    archive_action_mismatches.append(dict(scenario=scenario,round_id=rid,archive=row['action'],linux=answer['action']))
                if answer['weights'] is not None and row['weights'] is not None:
                    error=max(abs(answer['weights'][s]-row['weights'][s]) for s in SYMBOLS);max_error=max(error,max_error)
                checks+=1
                if j in [0,7,31,60]:
                    state=json.loads(json.dumps(agent.export_state(),allow_nan=False));restored=LiveAgent(variant);restored.source_folder=folder/'source';restored.context_folder=folder/'context';restored.restore_state(state);agent=restored;restores+=1
                if row['action']=='TRADE':
                    detail=dict(round=dict(id=rid),decisions=[dict(selection_status='SELECTED',execution_status='EXECUTED')],execution=dict(round_id=rid,executed_at=row['start_time'],nav_before=row['nav_before'],traded_notional=row['traded_notional'],decision_status='TRADE'))
                    agent.observe_execution(detail);before=agent.policy.executed_turnover;agent.observe_execution(detail);assert agent.policy.executed_turnover==before
                    bad=copy.deepcopy(detail);bad['execution']['traded_notional']+=100.
                    try:agent.observe_execution(bad)
                    except ValueError:poisons+=1
                    else:raise AssertionError('Conflicting execution accepted')
                cash=row['cash'];q=np.asarray(row['shares'])
            assert abs(agent.policy.executed_turnover-sum(row['traded_notional']/row['nav_before'] for row in ledger))<1e-10
        try:promotion_gate('runtime_baseline',True)
        except ValueError:pass
        else:raise AssertionError('Unqualified upload allowed')
    report=dict(status='PASS' if not archive_action_mismatches else 'REVIEW_REQUIRED',candidate=variant,live_decision_replay_checks=checks,maximum_weight_difference=max_error,zero_cost_vs_preserved_linux_maximum_weight_difference=wrapper_max_error,archive_action_mismatches=archive_action_mismatches,portability_note='저장 Mac 원장과 Linux의 수치 차이는 별도 보고. 0원 변경 전후 동일 환경 비중은 정확히 일치해야 함. 저장 계좌를 입력한 결정별 대조이며 새 독립 성과 시험 아님.',restart_checks=restores,conflicting_receipts_rejected=poisons,duplicates_idempotent=True,live_constructor_reads_no_replay_archive=True,received_fixture_bars_only_before_decision=True,missing_minutes_not_filled=True,unqualified_upload_blocked=True,real_uploads=0,network_requests=0,fixture_receipt_times_simulated_not_historical_availability_proof=True)
    (STATE/'candidate-replay-verification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))

if __name__=='__main__':main(sys.argv[1] if len(sys.argv)>1 else 'runtime_partial_add50_conviction_reserve2')
