"""Same agent -> weights -> fills -> ledger for all policies, on Twelve Data."""
from pathlib import Path
import sys,json,hashlib,datetime,numpy as np,pandas as pd,torch
from policy import Agent,SYMBOLS
from kit.evaluation import evaluate
from kit.contracts import validate_payload
ROOT=Path(__file__).resolve().parent;OUT=ROOT.parent
DATA=Path('/Users/soobeenkim/Projects/ICAIF2026/data_preparation/mock_2026_15sessions_20260917_20261007')
BULK=DATA/'twelvedata_user_runs/20261008T081847404121Z_collect'
NEURAL=Path('/Users/soobeenkim/Documents/Codex/2026-10-08/https-app-notion-com-p-2026/work/twelve_mock/neural')
NAMES=['cash','equal31_buy_hold','diffolio_LW_RISK25','deeparies_ppo_20261008','deeparies_ppo_20261009','training_prior_risk_1','training_prior_risk_3','training_prior_risk_1_budget95','deeparies_cost_20261008','deeparies_cost_20261009']

def dump(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def rows(p):return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load_data():
    schedule=rows(DATA/'round_schedule.jsonl');dump(OUT/'mock_schedule.json',dict(symbols=SYMBOLS,rounds=[dict(id=r['round_id'],phase='official',status='OPEN',opens_at=(pd.Timestamp(r['decision_cutoff_utc_exclusive'])-pd.Timedelta(minutes=10)).isoformat(),deadline=r['decision_cutoff_utc_exclusive'],execution_time=r['execution_utc'],close_time=pd.Timestamp(r['session_close_et']).tz_convert('UTC').isoformat()) for r in schedule]));e=rows(BULK/'evaluation_future_pricestore/exactexecutionpanel.jsonl');c=rows(BULK/'evaluation_future_pricestore/sessionclosepanel.jsonl')
    execution={};closing={};missing=[]
    for r in e:
        if r['status']!='success' or r['price_open_1m'] is None:missing.append(dict(round_id=r['round_id'],symbol=r['symbol']));continue
        assert r['exact_symbol_minute_match'] and not r['price_substituted'] and r['source_exact_minute_OPEN_eligible']
        execution.setdefault(r['round_id'],{})[r['symbol']]=r['price_open_1m']
    for r in c:
        assert r['session_date_close_mapping_verified'] and not r['price_substituted'] and r['source_sessionclose_eligible']
        closing.setdefault(r['session_date'],{})[r['symbol']]=r['vendor_daily_close']
    D=pd.read_json(BULK/'inputstore/daily_ohlcv.jsonl',lines=True)
    days=sorted(D.session_date.unique());panels={k:D.pivot(index='session_date',columns='symbol',values=k).reindex(index=days,columns=SYMBOLS).to_numpy(float) for k in ('open','high','low','close','volume')}
    assert all(np.isfinite(v).all() for v in panels.values())
    previous=np.vstack([np.full((1,30),np.nan),panels['close'][:-1]])
    features=[np.clip(panels[k]/previous-1,-.5,.5) for k in ('open','high','low','close')]
    lv=pd.DataFrame(np.log1p(panels['volume']));features.append(np.clip((lv-lv.rolling(20,min_periods=1).mean()).to_numpy()/5,-2,2));features.append(np.zeros_like(previous))
    F=np.stack(features,axis=-1).astype('float32')
    M=pd.read_json(BULK/'inputstore/minute_ohlcv.jsonl',lines=True)
    M['end']=pd.to_datetime(M.bar_end_utc,utc=True)
    minute={s:g.sort_values('end') for s,g in M.groupby('symbol')}
    with np.load(NEURAL/'neural_inputs.npz',allow_pickle=False) as z:neural={k:z[k].copy() for k in ('origins','symbols','asset','market','lastclose')}
    assert neural['symbols'].tolist()==SYMBOLS
    ni={d:i for i,d in enumerate(neural['origins'])};signals=json.loads((NEURAL/'signals.json').read_text())
    hourly={}
    for s,g in minute.items():
        g=g.copy();g['start']=pd.to_datetime(g.bar_start_utc,utc=True).dt.tz_convert('America/New_York');g['session']=g.start.dt.strftime('%Y-%m-%d');g['bucket']=((g.start.dt.hour*60+g.start.dt.minute-570)//60).clip(0,6)
        h=g.groupby(['session','bucket']).agg(open=('open','first'),high=('high','max'),low=('low','min'),close=('close','last'),volume=('volume','sum'),end=('end','max'),count=('close','size')).reset_index()
        h['required_count']=np.where(h.bucket==6,30,60);h=h[h['count']==h.required_count].sort_values('end');lv=np.log1p(h.volume);h['volume_z']=np.clip((lv-lv.rolling(20,min_periods=1).mean())/5,-2,2);hourly[s]=h
    snapshots={}
    for r in schedule:
        day=r['session_date'];di=days.index(day);assert di>=21
        X=np.zeros((31,20,6),np.float32);X[:30]=F[di-20:di].transpose(1,0,2);X[30,:,-1]=1;assert np.isfinite(X).all()
        cutoff=pd.Timestamp(r['decision_cutoff_utc_exclusive'])
        # Just before cutoff. No bar ending at the exclusive cutoff is visible.
        known=[];ends=[]
        for s in SYMBOLS:
            g=minute[s];j=int(g.end.searchsorted(cutoff,side='left'))-1;assert j>=0
            row=g.iloc[j];known.append(float(row.close));ends.append(row.end.isoformat());assert row.end<cutoff
        hourly_features=np.zeros((31,6),np.float32)
        for ai,s in enumerate(SYMBOLS):
            h=hourly[s];hi=int(h.end.searchsorted(cutoff,side='left'))-1;assert hi>=0;bar=h.iloc[hi];hourly_features[ai,:4]=[np.clip(bar.close/panels['close'][di-1,ai]-1,-.5,.5),np.clip(bar.close/bar.open-1,-.5,.5),np.clip((bar.high-bar.low)/bar.open,0,.5),bar.volume_z]
            hourly_features[ai,4]=np.clip((cutoff-bar.end).total_seconds()/3600/16,0,1)
        hourly_features[30,4]=hourly_features[0,4];hourly_features[:,5]=(r['round_number']-1)/6
        context=np.zeros((31,8),np.float32);C=panels['close'];lr=np.diff(np.log(C),axis=0)
        for k,look in enumerate((5,20,60)):
            mo=np.log(C[di-1]/C[max(0,di-1-look)]);context[:30,k]=np.clip(mo,-1,1);context[:30,k+3]=np.clip(mo-mo.mean(),-1,1)
        context[:30,6]=np.std(lr[max(0,di-20):di-1],axis=0)*np.sqrt(20);context[:30,7]=C[di-1]/C[max(0,di-60):di].max(0)-1
        j=ni[day]
        snapshots[r['round_id']]=dict(session_date=day,round_number=r['round_number'],round_id=r['round_id'],as_of=(cutoff-pd.Timedelta(seconds=1)).isoformat(),decision_cutoff_utc_exclusive=cutoff.isoformat(),
            known_prices=known,known_bar_ends_utc=ends,hourly_intraday=hourly_features.tolist(),daily_context=context.tolist(),past_log_returns=lr[max(0,di-61):di-1].tolist(),diffolio_lastclose=neural['lastclose'][j].tolist(),deep_X=X.tolist(),diffolio_asset=neural['asset'][j].tolist(),diffolio_macro=neural['market'][j].tolist(),diffolio_signal=signals[day],
            historical_available_at_verified=False,input_completion_assumption='Completed bar end before exclusive cutoff; actual historical receipt not verified',daily_last_session=days[di-1])
    complete=[r for r in schedule if set(execution.get(r['round_id'],{}))==set(SYMBOLS)]
    fulldays=[d for d in sorted({r['session_date'] for r in schedule}) if sum(r['session_date']==d for r in complete)==7]
    all_days=sorted({r['session_date'] for r in schedule});blocks=[];block=[]
    for d in all_days:
        if d in fulldays:block.append(d)
        else:
            if block:blocks.append(block)
            block=[]
    if block:blocks.append(block)
    chosen=max(blocks,key=lambda b:(len(b),b[-1]))
    scenarios={'complete_11_sessions':[r for r in complete if r['session_date'] in chosen], '15_sessions_one_round_cancelled':complete}
    # Coverage choice sealed before model returns are computed.
    contract=dict(data_source=str(BULK),scenarios={k:dict(start=v[0]['session_date'],end=v[-1]['session_date'],rounds=len(v)) for k,v in scenarios.items()},
        missing_execution=missing,range_selection='Longest consecutive block of complete sessions; ties use latest ending date; determined solely from coverage',
        cancelled_round_scenario='All agents omit the single missing-price round. Previous decision period spans its clock time. This changes the 105-round schedule.',
        initial_nav=1000000,fee=.001,target_max=.3,equal_baseline='Initial equal stocks+cash: each stock 1/31, residual cash 1/31, then HOLD quantities',
        official_feed_verified=False,official_auction_close_verified=False,historical_available_at_verified=False,price_substitutions=0,
        policies=NAMES,selection='2026 mock is development/selection after results are examined; not a fresh final holdout',
        macro_caveat='Existing published 2025-12 macro carried forward, exactly as the original operating model; economic release vintage not certified',
        factor_caveat='Existing factor archive with original monthend+45-day availability assumption',data_hashes={str(p):sha(p) for p in [BULK/'inputstore/daily_ohlcv.jsonl',BULK/'inputstore/minute_ohlcv.jsonl',BULK/'evaluation_future_pricestore/exactexecutionpanel.jsonl',BULK/'evaluation_future_pricestore/sessionclosepanel.jsonl',NEURAL/'neural_inputs.npz']})
    dump(OUT/'evaluation_contract.json',contract)
    for rid,snap in snapshots.items():dump(OUT/'observations'/f'{rid}.json',snap)
    return scenarios,execution,closing,snapshots

def fill(cash,q,px,w):
    old=q*px;before=float(cash+old.sum());lo=0.;hi=before
    for _ in range(60):
        mid=(lo+hi)/2
        if mid+.001*abs(w*mid-old).sum()>before:hi=mid
        else:lo=mid
    post=(lo+hi)/2;new=w*post/px;gross=float(abs((new-q)*px).sum());fee=.001*gross;newcash=float(cash-(new-q)@px-fee)
    assert newcash>=-1e-7
    return max(0.,newcash),new,gross,fee

def account(name,scenario,schedule,execution,closing,snapshots):
    directory=OUT/'accounts'/scenario/name;directory.mkdir(parents=True,exist_ok=True)
    agent=Agent(name);cash=1e6;q=np.zeros(30);ledgers=[];periods=[];points={schedule[0]['execution_utc']:1e6};max_error=0.
    day_trades={d:0 for d in {r['session_date'] for r in schedule}}
    for j,r in enumerate(schedule):
        px=np.asarray([execution[r['round_id']][s] for s in SYMBOLS]);before=float(cash+q@px)
        obs=dict(snapshots[r['round_id']],cash=cash,shares=q.tolist())
        # No execution/open/end price enters the agent. Only already-completed bars.
        answer=agent.decide(obs);oldcash=cash;oldq=q.copy();gross=fee=0.
        if answer['action']=='TRADE':
            w=np.array([answer['weights'][s] for s in SYMBOLS]);payload=dict(submission_type='decision',team_id='LOCAL_RESEARCH_ONLY',team_token='FAKE_LOCAL_ONLY',phase='official',round_id=r['round_id'],weights=answer['weights'])
            validate_payload(payload,'decision.json',schedule_path=OUT/'mock_schedule.json',submitted_at=obs['as_of']);dump(directory/'decisions'/r['round_id']/'decision.json',payload)
            cash,q,gross,fee=fill(cash,q,px,w)
        else:assert answer['weights'] is None
        final=j==len(schedule)-1
        if final:ep=np.array([closing[r['session_date']][s] for s in SYMBOLS]);et=pd.Timestamp(r['session_close_et']).tz_convert('UTC').isoformat()
        else:ep=np.array([execution[schedule[j+1]['round_id']][s] for s in SYMBOLS]);et=schedule[j+1]['execution_utc']
        end=float(cash+q@ep);points[et]=end
        if final or schedule[j+1]['session_date']!=r['session_date']:
            ct=pd.Timestamp(r['session_close_et']).tz_convert('UTC').isoformat();points[ct]=float(cash+q@np.array([closing[r['session_date']][s] for s in SYMBOLS]))
        p=dict(start_time=r['execution_utc'],end_time=et,nav_before=before,nav_after_period=end,traded_notional=gross);periods.append(p)
        max_error=max(max_error,abs(before-fee-cash-q@px),abs(gross-abs((q-oldq)*px).sum()),abs(fee-.001*gross))
        if answer['action']=='HOLD':assert np.array_equal(q,oldq) and cash==oldcash and fee==0
        if gross>1e-6:day_trades[r['session_date']]+=1
        record=dict(round_id=r['round_id'],day=r['session_date'],round_number=r['round_number'],agent=answer,as_of=obs['as_of'],
            cash_before=oldcash,shares_before=oldq.tolist(),cash=cash,shares=q.tolist(),execution_prices=px.tolist(),endpoint_prices=ep.tolist(),fee=fee,
            stock_exposure=float(q@px/(cash+q@px)),**p)
        dump(directory/'agent_trace'/f"{r['round_id']}.json",dict(observation=obs,decision=answer))
        ledgers.append(record)
    assert max_error<1e-6
    vals=[dict(as_of=t,nav=v) for t,v in sorted(points.items(),key=lambda kv:pd.Timestamp(kv[0]))]
    source=dict(periods=periods,valuation_points=vals,initial_nav=1000000,completed_periods=len(periods),scheduled_periods=len(periods),provisional=False)
    result=evaluate(source);metrics={k:float(v) for k,v in result['metrics'].items()}
    summary=dict(policy=name,scenario=scenario,**metrics,trade_rounds=sum(day_trades.values()),mean_trade_rounds_per_day=sum(day_trades.values())/len(day_trades),days_without_trade=sum(v==0 for v in day_trades.values()),
        trade_rounds_by_day=day_trades,total_fees=sum(x['fee'] for x in ledgers),average_stock_exposure=float(np.mean([x['stock_exposure'] for x in ledgers])),maximum_account_error=max_error,
        completed_periods=len(periods),model_inference_reexecuted=True,uploads=0,official_feed_verified=False)
    dump(directory/'ledger.json',ledgers);dump(directory/'metrics_input.json',source);dump(directory/'metrics_official_kit.json',result);dump(directory/'summary.json',summary)
    print(json.dumps(summary,ensure_ascii=False),flush=True);return summary

def rank(group):
    f=pd.DataFrame(group);directions=dict(cumulative_return=False,sharpe_ratio=False,maximum_drawdown=True,turnover=True)
    for k,asc in directions.items():f[k+'_rank']=f[k].rank(ascending=asc,method='average')
    f['mean_metric_rank']=f[[k+'_rank' for k in directions]].mean(axis=1)
    return f.sort_values(['mean_metric_rank','cumulative_return','sharpe_ratio','maximum_drawdown','turnover'],ascending=[True,False,False,True,True]).to_dict('records')

def main():
    torch.set_num_threads(4);scenarios,execution,closing,snapshots=load_data();results=[];comparisons=[]
    for scenario,schedule in scenarios.items():
        current=[]
        for name in NAMES:
            value=account(name,scenario,schedule,execution,closing,snapshots);results.append(value);current.append(value)
            dump(OUT/'progress.json',results)
        controls=[x for x in current if x['policy'] in NAMES[:3]]
        for x in current[3:]:
            group=rank(controls+[x]);comparisons.append(dict(scenario=scenario,candidate=x['policy'],cohort=group))
    dump(OUT/'results.json',dict(accounts=results,four_participant_comparisons=comparisons))
    pd.DataFrame([{k:v for k,v in r.items() if not isinstance(v,dict)} for r in results]).to_csv(OUT/'모델별_성능.csv',index=False)
    allrows=[]
    for c in comparisons:
        for position,x in enumerate(c['cohort'],1):allrows.append(dict(comparison_candidate=c['candidate'],position=position,**{k:v for k,v in x.items() if not isinstance(v,dict)}))
    pd.DataFrame(allrows).to_csv(OUT/'4자_모의대회_순위.csv',index=False)
    print('REPLAY_COMPLETED',flush=True)
if __name__=='__main__':main()
