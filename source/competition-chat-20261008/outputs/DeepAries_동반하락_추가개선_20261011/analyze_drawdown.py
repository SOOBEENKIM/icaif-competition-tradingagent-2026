"""Trade-by-trade observed P&L attribution; used for diagnosis, never policy input."""
from pathlib import Path
import json,csv
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'DeepAries_LightGBM_앙상블_20261010'
DATA=Path('/Users/soobeenkim/Projects/ICAIF2026/data_preparation/mock_2026_15sessions_20260917_20261007')
SYMBOLS='AAPL MSFT NVDA INTC CRM JPM BAC GS V PYPL LLY JNJ UNH PFE TMO AMZN TSLA WMT NKE KO CAT GE BA XOM CVX GOOGL META DIS T NEE'.split()

def main():
    rows=lambda p:[json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    schedule=rows(DATA/'round_schedule.jsonl');clock={r['round_id']:r['execution_utc'] for r in schedule};byday={r['session_date']:pd.Timestamp(r['session_close_et']).tz_convert('UTC').isoformat() for r in schedule}
    bulk=DATA/'twelvedata_user_runs/20261008T081847404121Z_collect/evaluation_future_pricestore';panel={}
    for r in rows(bulk/'exactexecutionpanel.jsonl'):
        if r['status']=='success':panel.setdefault(pd.Timestamp(clock[r['round_id']]),{})[r['symbol']]=r['price_open_1m']
    for r in rows(bulk/'sessionclosepanel.jsonl'):panel.setdefault(pd.Timestamp(byday[r['session_date']]),{})[r['symbol']]=r['vendor_daily_close']
    result={};trade_rows=[]
    paths={v:OLD/'experiments/15_sessions_one_round_cancelled'/v for v in ['runtime_baseline','runtime_ensemble05_agent']}
    if (ROOT/'DIAGNOSTIC_VARIANTS.json').exists():
        paths.update({v:ROOT/'experiments/15_sessions_one_round_cancelled'/v for v in json.loads((ROOT/'DIAGNOSTIC_VARIANTS.json').read_text())})
    for v,path in paths.items():
        ledger=json.loads((path/'ledger.json').read_text());points=json.loads((path/'metrics_input.json').read_text())['valuation_points'];nav=np.array([p['nav'] for p in points]);peaks=np.maximum.accumulate(nav);dd=1-nav/peaks;trough=int(dd.argmax());peak=int(np.argmax(nav[:trough+1]));peak_time=pd.Timestamp(points[peak]['as_of']);trough_time=pd.Timestamp(points[trough]['as_of'])
        contrib=np.zeros(30);fees=0.;legs=[]
        for j in range(peak,trough):
            t=pd.Timestamp(points[j]['as_of']);nt=pd.Timestamp(points[j+1]['as_of']);l=next(x for x in reversed(ledger) if pd.Timestamp(x['start_time'])<=t)
            px=np.array([panel[t][s] for s in SYMBOLS]);ep=np.array([panel[nt][s] for s in SYMBOLS]);pnl=np.array(l['shares'])*(ep-px);fee=l['fee'] if pd.Timestamp(l['start_time'])==t else 0.
            actual=points[j+1]['nav']-points[j]['nav'];assert abs(pnl.sum()-fee-actual)<1e-6
            contrib+=pnl;fees+=fee;legs.append(dict(start=t.isoformat(),end=nt.isoformat(),asset_pnl=dict(zip(SYMBOLS,pnl.tolist())),fee=fee,nav_change=actual))
        assert abs(contrib.sum()-fees-(nav[trough]-nav[peak]))<1e-6
        trades=[];previous_q=np.zeros(30)
        for l in ledger:
            if l['action']=='TRADE':
                t=pd.Timestamp(l['start_time']);q=np.array(l['shares']);px=np.array([panel[t][s] for s in SYMBOLS]);delta=(q-previous_q)*px
                d=dict(variant=v,round_id=l['round_id'],start=t.isoformat(),fee=l['fee'],traded_notional=l['traded_notional'],stock_weights=dict(zip(SYMBOLS,(q*px/(l['nav_before']-l['fee'])).tolist())),notional_delta=dict(zip(SYMBOLS,delta.tolist())),ensemble_status=l['decision_detail'].get('ensemble_status'),forecast=l['decision_detail'].get('predicted_returns'),before_peak=t<=peak_time,inside_drawdown=peak_time<=t<trough_time)
                trades.append(d);trade_rows.append(d)
            previous_q=np.array(l['shares'])
        result[v]=dict(maximum_drawdown=float(dd[trough]),peak_time=peak_time.isoformat(),trough_time=trough_time.isoformat(),peak_nav=nav[peak],trough_nav=nav[trough],drawdown_dollars=nav[peak]-nav[trough],asset_pnl_peak_to_trough=dict(sorted(zip(SYMBOLS,contrib.tolist()),key=lambda x:x[1])),fees_peak_to_trough=fees,pnl_accounting_verified=True,trades=trades,drawdown_legs=legs)
    (ROOT/'DRAWDOWN_ATTRIBUTION.json').write_text(json.dumps(result,indent=2)+'\n')
    with (ROOT/'TRADE_ATTRIBUTION.csv').open('w',newline='') as f:
        fields=['variant','round_id','start','fee','traded_notional','ensemble_status','before_peak','inside_drawdown'];w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(trade_rows)
    for v,d in result.items():print(json.dumps(dict(variant=v,**{k:x for k,x in d.items() if k not in ['trades','drawdown_legs']})),flush=True)

if __name__=='__main__':main()
