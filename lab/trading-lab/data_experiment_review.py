"""Local data inventory and preregistered fixed-action cost sensitivity.

No policy inference, new learning, API call, source cache write, or deployment.
Run with the project's existing Python runtime (numpy/pandas already present).
"""
from pathlib import Path
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from collections import Counter
import csv, hashlib, json, subprocess, sys, time
import numpy as np
import pandas as pd
from independent_validation import SOURCE, SELECTED, recompute

OUT=Path(__file__).resolve().parent
WS=SOURCE.parents[1]
MOCK=Path('/Users/soobeenkim/Projects/ICAIF2026/data_preparation/mock_2026_15sessions_20260917_20261007')
BULK=MOCK/'twelvedata_user_runs/20261008T081847404121Z_collect'
SYMBOLS='AAPL MSFT NVDA INTC CRM JPM BAC GS V PYPL LLY JNJ UNH PFE TMO AMZN TSLA WMT NKE KO CAT GE BA XOM CVX GOOGL META DIS T NEE'.split()
SCENARIOS=['15_sessions_one_round_cancelled','complete_11_sessions']
POLICIES=[SELECTED,'runtime_baseline','equal31_buy_hold']
FEES=[.001,.002,.005]

def load(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def event(kind,text,**extra):
    obj={'from':'validation_reviewer','type':kind,'text':text,**extra}
    subprocess.run([sys.executable,str(OUT/'record_event.py')],input=json.dumps(obj,ensure_ascii=False),text=True,check=True)
def rows(p):
    with p.open() as f:
        for line in f:
            if line.strip():yield json.loads(line)
def frozen():
    files=list(SOURCE.glob('*.py'))+list(SOURCE.glob('*.pt'))+list(SOURCE.glob('*.joblib'))+list((SOURCE/'runtime').rglob('*.py'))
    files += list((SOURCE/'runtime/agent').glob('*.pt'))+list((SOURCE/'runtime/agent').glob('*.json'))
    files += [SOURCE/'VARIANT_CONFIGS.json',SOURCE/'runtime/agent/model_config.json',SOURCE/'runtime/agent/universe.json',SOURCE.parent/'ACTIVE_CANDIDATE.json']
    return {str(p):sha(p) for p in sorted(set(files)) if p.exists()}

def inventory():
    result=[]
    for p in [WS/'work/deeparies_joint_v2/data.npz',SOURCE.parent/'DeepAries_정렬개선_20261010/aligned_data.npz']:
        z=np.load(p,allow_pickle=False);days=z['days'].astype(str)
        result.append({'path':str(p),'sha256':sha(p),'kind':'training_derived_array','start':min(days),'end':max(days),'rows':len(days),'years':dict(Counter(d[:4] for d in days)),'arrays':{k:{'shape':list(z[k].shape),'dtype':str(z[k].dtype)} for k in z.files},'valid_flag_entries':len(z['valid']) if 'valid' in z else None,'valid_flags_true':int(z['valid'].sum()) if 'valid' in z else None,'unseen_for_frozen_candidate':False,'competition_eligibility':'UNVERIFIED'})
    raw=Path('/Users/soobeenkim/Projects/ICAIF2026/data/raw/hourly_market_data_2021_2026.parquet')
    d=pd.read_parquet(raw,columns=['timestamp_et','trading_date','ticker'])
    result.append({'path':str(raw),'sha256':sha(raw),'kind':'hourly_training_surrogate','rows':len(d),'sessions':d.trading_date.nunique(),'assets':d.ticker.nunique(),'start':str(d.timestamp_et.min()),'end':str(d.timestamp_et.max()),'actual_2026_rows':int((d.trading_date.dt.year==2026).sum()),'filename_misleading':True,'competition_minute_execution_equivalent':False,'competition_eligibility':'UNVERIFIED'})
    daily=SOURCE.parent/'DeepAries_본대회준비_20261010/agent/context/daily_history.csv'
    rr=list(csv.DictReader(daily.open()));dates=sorted({r['session_date'] for r in rr})
    result.append({'path':str(daily),'sha256':sha(daily),'kind':'daily_context','rows':len(rr),'sessions':len(dates),'assets':len({r['symbol'] for r in rr}),'start':dates[0],'end':dates[-1],'minute_execution_prices':False,'competition_eligibility':'UNVERIFIED'})
    for kind in ['aligned_features','partial_features']:
        paths=sorted((SOURCE/'private'/kind).glob('*.json'));statuses=Counter();nodes=[]
        for p in paths:
            x=load(p)['features'];statuses[x.get('partial_status',x.get('aligned_status'))]+=1
            if 'partial_valid_mask' in x:nodes.append(sum(x['partial_valid_mask']))
        result.append({'path':str(SOURCE/'private'/kind),'kind':'derived_feature_cache','files':len(paths),'statuses':dict(statuses),'valid_asset_range':[min(nodes),max(nodes)] if nodes else None,'covered_dates':sorted({p.stem.split('-r')[0].split('-',1)[1] for p in paths}),'available_at_verified':False,'competition_eligibility':'UNVERIFIED'})
    minute=BULK/'inputstore/minute_ohlcv.jsonl'
    statuses=Counter();availability=Counter();evidence=Counter();days=set();assets=set();count=0
    for r in rows(minute):
        count+=1;statuses[str(r.get('status'))]+=1;availability[str(r.get('available_at_verified'))]+=1;evidence[str(r.get('availability_evidence_grade'))]+=1
        if r.get('session_date'):days.add(r['session_date'])
        if r.get('symbol'):assets.add(r['symbol'])
    result.append({'path':str(minute),'sha256':sha(minute),'kind':'historical_minute_input','rows':count,'statuses':dict(statuses),'start':min(days),'end':max(days),'assets':len(assets),'available_at_verified_counts':dict(availability),'availability_evidence_grade_counts':dict(evidence),'public_free_license_proof':'NOT_FOUND_IN_AUDITED_CONTRACTS','competition_eligibility':'UNVERIFIED; not assumed eligible from free-tier wording'})
    for p,kind in [(BULK/'evaluation_future_pricestore/exactexecutionpanel.jsonl','mock_minute_execution'),(BULK/'evaluation_future_pricestore/sessionclosepanel.jsonl','mock_vendor_daily_close')]:
        rr=list(rows(p));result.append({'path':str(p),'sha256':sha(p),'kind':kind,'rows':len(rr),'statuses':dict(Counter(str(r.get('status')) for r in rr)),'organizer_feed_match_verified_counts':dict(Counter(str(r.get('organizer_feed_match_verified')) for r in rr)),'competition_eligibility':'UNVERIFIED'})
    data_contract=load(WS/'work/deeparies_joint_v2/data_contract.json')
    aligned_contract=load(SOURCE.parent/'DeepAries_정렬개선_20261010/aligned_data_contract.json')
    return result,{'available_at_certified':data_contract['available_at_certified'],'historical_execution':data_contract['training_execution'],'exact_organizer_feed_verified':aligned_contract['exact_organizer_feed_verified'],'normalization_is_not_raw_execution_backtest':aligned_contract['normalization_is_not_raw_execution_backtest']}

def utc_close(row):
    value=datetime.fromisoformat(row['session_close_et'])
    if value.tzinfo is None:value=value.replace(tzinfo=ZoneInfo('America/New_York'))
    return value.astimezone(timezone.utc).isoformat()

def simulate(source_ledger,schedule,prices,closes,fee_rate):
    cash=1e6;q=np.zeros(30);periods=[];ledger=[];marks={source_ledger[0]['start_time']:1e6}
    for i,action in enumerate(source_ledger):
        rid=action['round_id'];r=schedule[rid];px=np.array([prices[rid][s] for s in SYMBOLS]);before=float(cash+q@px);gross=fee=0.
        if action['action']=='TRADE':
            w=np.array([action['weights'][s] for s in SYMBOLS]);assert w.min()>=0 and w.max()<=.3+1e-10 and w.sum()<=1+1e-10
            lo,hi=0.,before
            for _ in range(60):
                mid=(lo+hi)/2
                if mid+fee_rate*np.abs(w*mid-q*px).sum()>before:hi=mid
                else:lo=mid
            post=(lo+hi)/2;newq=w*post/px;gross=float(np.abs((newq-q)*px).sum());fee=fee_rate*gross;cash=float(cash-(newq-q)@px-fee);q=newq
            assert cash>=-1e-7;cash=max(0,cash)
        last=i==len(source_ledger)-1
        if last:et=utc_close(r);ep=np.array([closes[r['session_date']][s] for s in SYMBOLS])
        else:et=source_ledger[i+1]['start_time'];ep=np.array([prices[source_ledger[i+1]['round_id']][s] for s in SYMBOLS])
        end=float(cash+q@ep);marks[et]=end
        if last or schedule[source_ledger[i+1]['round_id']]['session_date']!=r['session_date']:
            marks[utc_close(r)]=float(cash+q@np.array([closes[r['session_date']][s] for s in SYMBOLS]))
        period={'start_time':action['start_time'],'end_time':et,'nav_before':before,'nav_after_period':end,'traded_notional':gross};periods.append(period)
        ledger.append({'round_id':rid,'action':action['action'],'weights':action['weights'],'cash':cash,'shares':q.tolist(),'fee':fee,'fee_rate':fee_rate,'fixed_action_replay':True,**period})
    inp={'periods':periods,'valuation_points':[{'as_of':t,'nav':v} for t,v in sorted(marks.items(),key=lambda x:datetime.fromisoformat(x[0]))],'initial_nav':1e6,'completed_periods':len(periods),'scheduled_periods':len(periods),'provisional':False}
    metrics,errors,window=recompute(inp);assert not errors,errors
    return inp,ledger,metrics,window

def main():
    started=time.time();before=frozen();event('inventory_start','데이터 기간·학습 cutoff·캐시 coverage를 읽기 전용으로 확인합니다. 기존 후보의 소스/모델/pointer 해시를 고정했습니다.')
    data,provenance=inventory()
    plan={'status':'PREREGISTERED_DIAGNOSTIC','created_at':datetime.now(timezone.utc).isoformat(),'selected_policy':SELECTED,'current_candidate_changed':False,'data_inventory':data,'provenance_limits':provenance,
          'hypothesis':{'id':'fixed_action_cost_sensitivity_v1','registered_before_execution':True,'question':'같은 기록된 최종 action/target을 같은 가격과 계좌엔진으로 실행할 때 비용0.1→0.2→0.5%가 성능 벡터에 미치는 영향은?','acceptance':'0.1%에서 기존 return/Sharpe/MDD/TO 오차<1e-9와 모든 period NAV 오차<1e-7 달러부터 통과; 실제 개선이나 후보교체 기준 아님','policies':POLICIES,'scenarios':SCENARIOS,'fee_rates':FEES,'costs_are_round_trip':False,'buys_and_sells_both_charged':True,'policy_reevaluated':False,'guard_or_graph_ablation':False,'classification':'reused development / fixed-action diagnostic / no unseen generalization claim','engine':'same bisection post-fee NAV equation, same initial1m/cancel/hold/period endpoints and daily-close marks, sqrt1764 sample stdev'},
          'new_period_full_policy_feasibility':{'status':'BLOCKED','reason':'모델들은 2025년 말까지 재학습했다. archive 2021–25는 동결 모델의 학습과 겹친다. 다른 2026 구간은 일봉만 있으며 exact 30분 입력/체결·종가 패널은 미확인이다. 원본 replay source는 cache miss 시 원본 private에 쓰므로 추론할 때 별도 sandbox source 또는 pure cache adapter가 필요하다.','needed':['공개·무료/라이선스 및 당시 이용 가능성 증빙','테스트 시작 이전 학습·선택·보정; 전체 구성요소 실제 target endpoint 최대값만큼 purge. PartialGraph 1/5일이면 5session, DeepAries 1/5/20일 재학습이면 최소 20session. 실제 config와 target endpoint로 확인.','다른 2026 기간 exact30min+execution+close coverage 또는 학습 cutoff별 과거 모델','별도 staging model/runtime와 쓰기 격리된 cache adapter'],'official_score_available':False,'metric_preference':['return up','Sharpe up','MDD down','turnover down'],'actual_other_teams_rank_unavailable':True},'runs':[]}
    (OUT/'experiment-design.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2)+'\n')
    event('hypothesis_registered','학습과겹치지않는새기간 전체후보실험은 데이터/cutoff/적격성 제약으로막혔습니다. 같은기록된actions에대해0.1/0.2/0.5%비용진단18runs 가설을실행전에저장했습니다. 정책재판단/새미관측시험이아닙니다.')
    schedule={r['round_id']:r for r in rows(MOCK/'round_schedule.jsonl')};prices={};closes={}
    for r in rows(BULK/'evaluation_future_pricestore/exactexecutionpanel.jsonl'):
        if r['status']=='success' and r['price_open_1m'] is not None:prices.setdefault(r['round_id'],{})[r['symbol']]=float(r['price_open_1m'])
    for r in rows(BULK/'evaluation_future_pricestore/sessionclosepanel.jsonl'):closes.setdefault(r['session_date'],{})[r['symbol']]=float(r['vendor_daily_close'])
    for scenario in SCENARIOS:
        for policy in POLICIES:
            root=SOURCE if policy!='equal31_buy_hold' else SOURCE.parent/'DeepAries_본대회준비_20261010'
            src=root/'experiments'/scenario/policy;source_ledger=load(src/'ledger.json');original=load(src/'summary.json');oldinp=load(src/'metrics_input.json')
            actions=[{'round_id':r['round_id'],'action':r['action'],'weights':r['weights']} for r in source_ledger]
            action_hash=hashlib.sha256(json.dumps(actions,sort_keys=True).encode()).hexdigest()
            for fee_rate in FEES:
                inp,ledger,metrics,window=simulate(source_ledger,schedule,prices,closes,fee_rate)
                error=max(abs(metrics[k]-original[k]) for k in metrics)
                nav_error=max(abs(a['nav_after_period']-b['nav_after_period']) for a,b in zip(inp['periods'],oldinp['periods']))
                reproduction=fee_rate==.001
                if reproduction:assert error<1e-9 and nav_error<1e-7,(scenario,policy,error,nav_error)
                folder=OUT/'experiments/fixed_action_cost_sensitivity_v1'/scenario/policy/f'fee_{fee_rate:.3f}';folder.mkdir(parents=True,exist_ok=True)
                meta={'status':'COMPLETED','experiment_id':'fixed_action_cost_sensitivity_v1','scenario':scenario,'policy':policy,'fee_rate':fee_rate,'classification':'REUSED_FIXED_ACTION_DIAGNOSTIC','is_new_unseen_test':False,'is_new_policy_inference':False,'initial_nav':1e6,'assets':30,'action_hash':action_hash,'source_ledger_sha256':sha(src/'ledger.json'),'execution_price_sha256':sha(BULK/'evaluation_future_pricestore/exactexecutionpanel.jsonl'),'close_price_sha256':sha(BULK/'evaluation_future_pricestore/sessionclosepanel.jsonl'),'reproduction_gate':{'applies':reproduction,'passed':(error<1e-9 and nav_error<1e-7) if reproduction else None,'max_metric_error':error if reproduction else None,'max_period_nav_error_usd':nav_error if reproduction else None},'periods':len(ledger),'trades':sum(x['action']=='TRADE' for x in ledger),'total_fees':sum(x['fee'] for x in ledger),'maximum_drawdown_window':window,'metrics':metrics,'candidate_replaced':False,'source_manifest_sha256':hashlib.sha256(json.dumps(before,sort_keys=True).encode()).hexdigest(),'output_folder':str(folder),'interpretation':'Targets/actions frozen; changing fees changes holdings/NAV, but policy does not respond to fee or changed account. Not a retrained or fully reevaluated policy.'}
                for name,value in [('metrics_input',inp),('ledger',ledger),('metrics',metrics),('run',meta)]:
                    (folder/f'{name}.json').write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
                plan['runs'].append(meta)
    after=frozen();assert before==after,'Source/model/pointer changed during diagnostic'
    plan.update(status='COMPLETED_DIAGNOSTIC_NEW_PERIOD_BLOCKED',completed_at=datetime.now(timezone.utc).isoformat(),source_hashes_preserved=True,source_manifest=before,elapsed_seconds=time.time()-started,official_uploads=0,new_llm_calls=0,new_training_runs=0,rerun_command=f"/Users/soobeenkim/Projects/ICAIF2026/.venv-generative-v4/bin/python '{Path(__file__).resolve()}'")
    (OUT/'experiment-design.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2)+'\n')
    lines=['자료·실험 독립 검토','상태: 기존 후보 보존. 18개 fixed-action 비용 진단 완료. 새 기간의 미관측 전체 정책 시험은 미실행.',
           'hourly_market_data_2021_2026.parquet 파일은 실제2021-01-04~2025-12-31뿐이며2026행0이다.',
           '기존 최종Graph/LightGBM/DeepAries는2025까지학습/재학습되어2021–25를미관측시험으로쓸수없다.2025회고audit용과최종배치모델구분필요.',
           '2026일봉은2025-12-22~2026-10-08,30종목6,000행이다.현재확인된분봉·체결·종가panel은재사용mock/validation기간이다.',
           'TwelveData자료의무료·공개·라이선스와deadline이전배포증빙이확인되지않았다.기존cache는규정적격자료라고가정하지않았다.',
           '동일actions/target을고정하고동일0.1/0.2/0.5%비용엔진으로재실행했다.원본0.1%의모든지표오차<1e-9,각기간NAV오차<1e-7USD부터확인했다.',
           '정책이비용변화나변한계좌에다시반응한실험이아니다.새학습/Graph guard제거/LLM개선/공식성과로해석할수없다.',
           '외부팀성과가없어공식4지표평균순위점수는계산하지않았다.수익↑Sharpe↑MDD↓TO↓벡터만비교한다.','',
           '시나리오 | 정책 | 비용 | 수익률 | Sharpe | MDD | 평균기간TO | 비용USD']
    for r in plan['runs']:
        m=r['metrics'];lines.append(f"{r['scenario']} | {r['policy']} | {r['fee_rate']*100:.1f}% | {m['cumulative_return']*100:.6f}% | {m['sharpe_ratio']:.6f} | {m['maximum_drawdown']*100:.6f}% | {m['turnover']*100:.6f}% | {r['total_fees']:.6f}")
    lines += ['','다음 실행 조건: cutoff별 모델을 별도 staging에서 재학습하고 전체 구성요소의 실제 target endpoint 최대값만큼 purge한다. PartialGraph 1/5일은 5session, DeepAries 1/5/20일 재학습은 최소 20session을 확인한다. 공개·무료 시세의 당시 이용 가능성 증빙, 다른 기간의 exact30min+execution+close coverage, pure cache adapter와 쓰기 격리, 사전 고정 benchmark/metric 벡터/실험 예산이 필요하다.',
              '실행명령: '+plan['rerun_command'],'출력: experiment-design.json 및 experiments/fixed_action_cost_sensitivity_v1/**/run.json,metrics.json,metrics_input.json,ledger.json','소스·모델·ACTIVE_CANDIDATE pointer 해시실행전후일치:True']
    (OUT/'DATA_EXPERIMENT_REVIEW_KO.txt').write_text('\n'.join(lines)+'\n')
    event('diagnostic_complete','18개 실제fixed-action 비용진단 완료.원본0.1%계좌/지표재현gate통과,소스·모델·ACTIVE pointer 해시보존.새기간시험/새학습/LLM/API/공식제출0.',runs=18,artifact=str(OUT/'experiment-design.json'))
    print(json.dumps({'status':plan['status'],'runs':len(plan['runs']),'elapsed_seconds':plan['elapsed_seconds'],'source_hashes_preserved':True,'artifact':str(OUT/'experiment-design.json')},ensure_ascii=False))

if __name__=='__main__':main()
