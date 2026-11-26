"""Learned trade/HOLD + allocation policy on observed historical price events.

Private DeepAries-module-derived extension, not paper reproduction. Daily
iTransformer features are pretrained from scratch on 2021-2023 and frozen for
efficient PPO. A new hierarchical policy chooses trade/HOLD at every observed
source-grid opportunity and, conditional on trade, a 30-stock/cash allocation.
No once-per-day restriction, minimum-notional rule, or hand-set holding period.
The source grid is NOT the competition's seven exact minute-open timestamps.
"""
import importlib.util
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.distributions import Categorical, Normal
import exchange_calendars as xc

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'outputs/DeepAries_거래빈도학습'
spec=importlib.util.spec_from_file_location('previous_development',ROOT/'work/deeparies_r1_development/experiment.py')
dev=importlib.util.module_from_spec(spec);spec.loader.exec_module(dev)
base=dev.base
SEEDS=(20261008,20261009)
MODES=(('net_return',0.),('net_return_downside',.25))
FORECAST_EPOCHS=24
POLICY_EPOCHS=48
GRID=('09:30','10:00','11:00','12:00','13:00','14:00','15:00')


def prepare():
    daily,train_days,val_days=dev.load_data()
    raw=pd.read_parquet(base.SOURCE)
    raw['timestamp_et']=pd.to_datetime(raw.timestamp_et)
    raw=raw[raw['timestamp_et']<'2025-01-01'].sort_values(['timestamp_et','ticker'])
    calendar=xc.get_calendar('XNYS',start='2021-01-01',end='2024-12-31')
    close_by_day={d.strftime('%Y-%m-%d'):r['close'].tz_convert('America/New_York').tz_localize(None)
                  for d,r in calendar.schedule.iterrows()}
    open_by_day={d.strftime('%Y-%m-%d'):r['open'].tz_convert('America/New_York').tz_localize(None)
                 for d,r in calendar.schedule.iterrows()}
    raw_day=raw.timestamp_et.dt.strftime('%Y-%m-%d')
    market_open=raw_day.map(open_by_day);market_close=raw_day.map(close_by_day)
    assert market_open.notna().all() and market_close.notna().all()
    raw=raw[(raw.timestamp_et>=market_open)&(raw.timestamp_et<market_close)]
    assert not raw.duplicated(['timestamp_et','ticker']).any()
    stamps=pd.DatetimeIndex(sorted(raw.timestamp_et.unique()))
    panels={k:raw.pivot(index='timestamp_et',columns='ticker',values=k).reindex(index=stamps,columns=base.SYMBOLS)
            for k in ('open','high','low','close','volume')}
    for k in ('open','high','low','close'):
        panels[k]=panels[k].astype(float)
    original_open=panels['open'].to_numpy()
    valid=np.isfinite(original_open).all(1)&(original_open>0).all(1)
    arrays={k:panels[k].ffill().to_numpy(dtype=float,na_value=np.nan) for k in ('open','high','low','close')}
    volume=panels['volume'].astype(float).fillna(0)
    lv=np.log1p(volume)
    lvz=((lv-lv.rolling(20,min_periods=1).mean())/5).clip(-2,2).to_numpy()
    # Completion convention is conservative for this research grid. The source
    # supplies bar starts but not independently verified historical publication.
    bar_ends=stamps+pd.Timedelta(hours=1)
    selected=np.flatnonzero(np.isin(stamps.strftime('%H:%M'),GRID))
    day_lookup={d:i for i,d in enumerate(daily['dates'])}
    session_closes=daily['close'].copy()
    for day,positions in pd.Series(np.arange(len(stamps)),index=stamps).groupby(stamps.strftime('%Y-%m-%d')):
        session_closes[day_lookup[day]]=arrays['close'][int(positions.iloc[-1])]
    day_index=np.array([day_lookup[d] for d in stamps[selected].strftime('%Y-%m-%d')])
    keep=day_index>=20
    selected,day_index=selected[keep],day_index[keep]
    times=stamps[selected]
    cutoffs=pd.DatetimeIndex([t-pd.Timedelta(minutes=20 if t.strftime('%H:%M')=='09:30' else 5) for t in times])
    latest=np.searchsorted(bar_ends.asi8,cutoffs.asi8,side='right')-1
    assert (latest>=0).all() and (bar_ends[latest]<=cutoffs).all()
    known=arrays['close'][latest]
    assert np.isfinite(known).all() and (known>0).all()
    intraday=np.zeros((len(times),31,6),dtype='float32')
    prev=daily['prev_close'][day_index]
    intraday[:,:30,0]=np.clip(known/prev-1,-.5,.5)
    intraday[:,:30,1]=np.clip(arrays['close'][latest]/arrays['open'][latest]-1,-.5,.5)
    intraday[:,:30,2]=np.clip((arrays['high'][latest]-arrays['low'][latest])/arrays['open'][latest],0,.5)
    intraday[:,:30,3]=lvz[latest]
    age=(cutoffs.asi8-bar_ends[latest].asi8)/3.6e12
    intraday[:,:,4]=np.clip(age/16,0,1)[:,None]
    round_number=np.array([GRID.index(t.strftime('%H:%M')) for t in times])
    intraday[:,:,5]=round_number[:,None]/6
    train=np.flatnonzero(np.isin(day_index,train_days))
    val=np.flatnonzero(np.isin(day_index,val_days))
    assert times[train[-1]+1]<pd.Timestamp('2024-01-01')
    train_by_year={year:train[times[train].year==year] for year in (2021,2022,2023)}
    manifest=dict(source_sha256=base.sha(base.SOURCE),price_grid=list(GRID),
        train_events=len(train),validation_events=len(val),training_first=str(times[train[0]]),
        training_last=str(times[train[-1]]),validation_first=str(times[val[0]]),validation_last=str(times[val[-1]]),
        incomplete_execution_events=[str(times[i]) for i in np.r_[train,val] if not valid[selected[i]]],
        complete_bar_rule='Source bar start + 60 minutes <= decision cutoff; publication time unverified',
        cutoff_rule='20 minutes before 09:30; five minutes before other observed grid events',
        execution='Actual source open at actual source timestamp, never renamed to competition timestamp',
        missing_execution='HOLD when any source stock open is absent; valuation uses explicitly disclosed prior-price ffill',
        source_timezone='Source timestamp_et is timezone-naive ET; labels use America/New_York when recorded',
        exact_competition_replay=False,actual_historical_available_at_verified=False,
        official_session_close_verified=False,backend_execution_equivalence_verified=False)
    manifest.update(exchange_calendar='XNYS',calendar_package_version=xc.__version__,
        early_close_handling='Source events at or after exchange session close excluded',
        closing_mark='Last source bar close inside exchange session; provider proxy, not certified auction close')
    base.dump(HERE/'data_manifest.json',manifest)
    data=dict(daily=daily,train_days=train_days,val_days=val_days,times=times,cutoffs=cutoffs,
        bar_ends=bar_ends,latest_complete=latest,day_index=day_index,intraday=intraday,
        known=known,open=arrays['open'][selected],valid=valid[selected],train=train,val=val,
        train_by_year=train_by_year,manifest=manifest,session_closes=session_closes,close_by_day=close_by_day)
    return data


def pretrain_forecaster(data,seed):
    torch.manual_seed(seed);np.random.seed(seed)
    model=dev.Policy()
    optimizer=torch.optim.Adam(model.parameters(),lr=3e-4)
    indices=data['train_days'];daily=data['daily']
    X=torch.from_numpy(daily['X'][indices]);y=torch.from_numpy(daily['labels'][indices])
    history=[];started=time.time()
    path=HERE/'forecasters'/f'seed_{seed}'
    path.mkdir(parents=True,exist_ok=False)
    for epoch in range(FORECAST_EPOCHS):
        model.train();losses=[]
        for batch in torch.randperm(len(indices)).split(64):
            encoded=model.encode(X[batch])
            pred=model.forecast_head(encoded[:,:30])
            loss=torch.nn.functional.smooth_l1_loss(pred,y[batch])
            optimizer.zero_grad();loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step();losses.append(float(loss.detach()))
        record=dict(stage='forecast',seed=seed,epoch=epoch+1,train_loss=float(np.mean(losses)),elapsed_seconds=time.time()-started)
        history.append(record);print(json.dumps(record),flush=True)
    base.dump(path/'history.json',history)
    torch.save(dict(state_dict=model.state_dict(),seed=seed),path/'checkpoint.pt')
    model.eval()
    with torch.no_grad():
        stop=int(data['day_index'].max())+1
        embeddings=torch.cat([model.encode(torch.from_numpy(daily['X'][j:min(j+32,stop)]))
                              for j in range(0,stop,32)])
        predictions=model.forecast_head(embeddings[:,:30])
        forecast=torch.zeros((len(embeddings),31,3))
        forecast[:,:30]=predictions
        features=torch.cat([embeddings[data['day_index']],forecast[data['day_index']],torch.from_numpy(data['intraday'])],dim=-1)
    assert torch.isfinite(features).all()
    base.dump(path/'forecast_development_diagnostics.json',dev.forecast_diagnostics(model,daily,data['val_days']))
    for p in model.parameters():p.requires_grad_(False)
    return features,path


class TradingPolicy(torch.nn.Module):
    def __init__(self,feature_dim):
        super().__init__()
        self.local=torch.nn.Sequential(torch.nn.Linear(feature_dim+4,64),torch.nn.Tanh(),torch.nn.Linear(64,64),torch.nn.Tanh())
        self.mu=torch.nn.Linear(64,1)
        self.sd=torch.nn.Linear(64,1)
        self.gate=torch.nn.Sequential(torch.nn.Linear(64+6,64),torch.nn.Tanh(),torch.nn.Linear(64,2))
        self.value=torch.nn.Sequential(torch.nn.Linear(64+6,64),torch.nn.Tanh(),torch.nn.Linear(64,1))
        torch.nn.init.normal_(self.mu.weight,std=.01);torch.nn.init.zeros_(self.mu.bias)
        torch.nn.init.zeros_(self.sd.weight);torch.nn.init.constant_(self.sd.bias,-1.5)
        torch.nn.init.normal_(self.gate[-1].weight,std=.01)
        with torch.no_grad():self.gate[-1].bias.copy_(torch.tensor([0.,1.]))

    def forward(self,features,state):
        local=self.local(torch.cat([features,state],dim=-1))
        mu=self.mu(local).squeeze(-1)
        std=.015+.085*torch.sigmoid(self.sd(local).squeeze(-1))
        # Deterministic *estimated* proposal distance is an input to the learned
        # gate, not a hard threshold. Torch softmax approximation used for this
        # feature only; actual execution maps latent with the stock-cap projection.
        proposal=torch.softmax(torch.tanh(mu)/.25,dim=1)
        stock_turn=(proposal[:,:30]-state[:,:30,0]).abs().sum(1)
        global_state=torch.stack([state[:,30,0],state[:,0,2],state[:,0,3],stock_turn*10,
                                  state[:,:30,0].std(1,unbiased=False)*10,features[:,:30,-6].mean(1)],dim=1)
        pooled=torch.cat([local.mean(1),global_state],dim=1)
        logits=self.gate(pooled)
        value=self.value(pooled).squeeze(-1)
        return mu,std,logits,value


def joint_log_prob(mu,std,logits,trade,latent):
    return Categorical(logits=logits).log_prob(trade)+trade.float()*Normal(mu,std).log_prob(latent).sum(1)


def rollout(policy,features,data,indices,stochastic,downside=0.):
    policy.eval();cash=1e6;q=np.zeros(30);peak=1e6
    states=[];latents=[];trades=[];logps=[];values=[];rewards=[];rows=[]
    with torch.no_grad():
        for j,i in enumerate(indices):
            known=data['known'][i]
            peak=max(peak,float(cash+q@known))
            state=dev.known_state(cash,q,known,peak)
            mu,std,logits,value=policy(features[i:i+1],torch.from_numpy(state[None]))
            gate_dist=Categorical(logits=logits)
            trade=gate_dist.sample() if stochastic else logits.argmax(1)
            latent=Normal(mu,std).sample() if stochastic else mu
            lp=joint_log_prob(mu,std,logits,trade,latent)
            weights=base.capped_weights(latent[0].numpy())
            pre=float(cash+q@data['open'][i]);gross=fee=0.
            executed=bool(trade[0]) and bool(data['valid'][i])
            if executed:cash,q,gross,fee=base.rebalance(cash,q,data['open'][i],weights)
            final=j==len(indices)-1
            endpoint=data['session_closes'][data['day_index'][i]] if final and not stochastic else data['open'][i+1]
            end=float(cash+q@endpoint)
            net=100*math.log(end/pre)
            reward=net-downside*max(-net,0.)
            states.append(state);latents.append(latent[0]);trades.append(trade[0]);logps.append(lp[0]);values.append(value[0]);rewards.append(reward)
            rows.append(dict(time=str(data['times'][i]),day=str(data['daily']['dates'][data['day_index'][i]]),
                pre_nav=pre,end_nav=end,period_return=end/pre-1,gross=gross,fee=fee,cash=cash,shares=q.tolist(),
                policy_trade=int(trade[0]),executed=executed,trade_probability=float(gate_dist.probs[0,1]),
                source_execution_valid=bool(data['valid'][i]),target_stocks=weights.tolist(),
                stock_exposure=float(q@data['open'][i]/(cash+q@data['open'][i]))))
    return dict(indices=np.asarray(indices),states=torch.from_numpy(np.stack(states)),latents=torch.stack(latents),
        trades=torch.stack(trades),old_logp=torch.stack(logps),values=torch.stack(values),
        rewards=np.asarray(rewards,dtype='float32'),rows=rows)


def select_episodes(data,rng):
    result=[]
    for year in (2021,2022,2023):
        eligible=data['train_by_year'][year]
        days=np.unique(data['day_index'][eligible])
        start=int(rng.integers(0,len(days)-60+1))
        chosen=days[start:start+60]
        indices=eligible[np.isin(data['day_index'][eligible],chosen)]
        assert data['times'][indices[-1]+1]<pd.Timestamp('2024-01-01')
        result.append(indices)
    return result


def train_policy(features,data,mode,downside,seed):
    torch.manual_seed(seed+100);np.random.seed(seed+100)
    rng=np.random.default_rng(seed+100)
    policy=TradingPolicy(features.shape[-1])
    optimizer=torch.optim.Adam(policy.parameters(),lr=1e-4)
    path=HERE/'fits'/f'{mode}_seed_{seed}';path.mkdir(parents=True,exist_ok=False)
    config=dict(mode=mode,downside_penalty=downside,seed=seed,epochs=POLICY_EPOCHS,forecaster_epochs=FORECAST_EPOCHS,
        hierarchical_action='Categorical HOLD/trade; conditional on trade, 31 Normal allocation latents',
        hold='Exact quantity preservation; unused allocation density omitted from HOLD likelihood',
        learned_frequency=True,hand_set_notional_filter=False,once_per_day_constraint=False,
        allocation_cap=.30,fee_rate=.001,initial_exploration_std=.015+.085/(1+math.exp(1.5)),
        gamma=.995,gae_lambda=.95,ppo_clip=.2,update_epochs=4,batch_size=128,
        learning_rate=1e-4,gate_entropy_coefficient=.002,allocation_entropy_coefficient=.0001,
        episodes_per_epoch=3,episode_sessions=60,forecaster_frozen=True,policy_trained_from_scratch=True,
        source_sha256=base.sha(__file__),source_grid=list(GRID),competition_exact_timestamps=False,
        inference='Deterministic gate argmax and allocation mean; no hard HOLD threshold',
        selection='Predetermined final epoch; no validation checkpoint reads during fit')
    base.dump(path/'config.json',config);history=[];started=time.time()
    for epoch in range(POLICY_EPOCHS):
        episodes=[rollout(policy,features,data,idx,True,downside) for idx in select_episodes(data,rng)]
        collected=[]
        for r in episodes:
            v=r['values'].numpy();advantages=np.zeros(len(v),dtype='float32');carry=0.
            for t in reversed(range(len(v))):
                delta=r['rewards'][t]+.995*(v[t+1] if t+1<len(v) else 0.)-v[t]
                carry=delta+.995*.95*carry;advantages[t]=carry
            collected.append((r,advantages,advantages+v))
        indices=np.concatenate([r['indices'] for r,_,_ in collected])
        states=torch.cat([r['states'] for r,_,_ in collected]);latents=torch.cat([r['latents'] for r,_,_ in collected])
        trades=torch.cat([r['trades'] for r,_,_ in collected]);old_lp=torch.cat([r['old_logp'] for r,_,_ in collected])
        advantages=np.concatenate([a for _,a,_ in collected]);adv=torch.from_numpy((advantages-advantages.mean())/(advantages.std()+1e-8))
        targets=torch.from_numpy(np.concatenate([y for _,_,y in collected]))
        X=features[indices];losses=[];clips=[]
        policy.train()
        for _ in range(4):
            for batch in torch.randperm(len(indices)).split(128):
                mu,std,logits,value=policy(X[batch],states[batch])
                lp=joint_log_prob(mu,std,logits,trades[batch],latents[batch])
                ratio=(lp-old_lp[batch]).clamp(-10,10).exp()
                pl=-torch.minimum(ratio*adv[batch],ratio.clamp(.8,1.2)*adv[batch]).mean()
                vl=torch.nn.functional.smooth_l1_loss(value,targets[batch])
                gate_entropy=Categorical(logits=logits).entropy().mean()
                allocation_entropy=(Categorical(logits=logits).probs[:,1].detach()*Normal(mu,std).entropy().mean(1)).mean()
                loss=pl+.5*vl-.002*gate_entropy-.0001*allocation_entropy
                assert torch.isfinite(loss)
                optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(policy.parameters(),.5);optimizer.step()
                losses.append(float(loss.detach()));clips.append(float(((ratio<.8)|(ratio>1.2)).float().mean()))
        rows=[x for r in episodes for x in r['rows']]
        record=dict(stage='policy',mode=mode,seed=seed,epoch=epoch+1,loss=float(np.mean(losses)),
            stochastic_episode_net_return_mean=float(np.mean([r['rows'][-1]['end_nav']/1e6-1 for r in episodes])),
            stochastic_trade_fraction=float(np.mean([r['executed'] for r in rows])),
            stochastic_mean_turnover=float(np.mean([r['gross']/r['pre_nav'] for r in rows])),
            ppo_clip_fraction=float(np.mean(clips)),elapsed_seconds=time.time()-started)
        history.append(record);base.dump(path/'history.json',history)
        print(json.dumps(record),flush=True)
    torch.save(dict(state_dict=policy.state_dict(),config=config),path/'checkpoint.pt')
    base.dump(path/'seal.json',dict(checkpoint_sha256=base.sha(path/'checkpoint.pt'),config_sha256=base.sha(path/'config.json')))
    return policy,path


def marks(data,rows):
    points=[dict(time=data['times'][data['val'][0]]-pd.Timedelta(seconds=1),nav=1e6)]
    for j,row in enumerate(rows):
        i=data['val'][j]
        end_time=data['times'][i+1] if j<len(rows)-1 else data['close_by_day'][row['day']]
        points.append(dict(time=end_time,nav=row['end_nav']))
        if j==len(rows)-1 or rows[j+1]['day']!=row['day']:
            close=data['session_closes'][data['day_index'][i]]
            points.append(dict(time=data['close_by_day'][row['day']],nav=float(row['cash']+np.asarray(row['shares'])@close)))
    points=sorted(points,key=lambda p:p['time'])
    values=np.array([p['nav'] for p in points])
    return float(np.max(1-values/np.maximum.accumulate(values)))


def summarize(data,rows,name):
    returns=np.array([r['period_return'] for r in rows])
    day_rows=[]
    for day in dict.fromkeys(r['day'] for r in rows):
        group=[r for r in rows if r['day']==day]
        day_rows.append(dict(day=day,return_=group[-1]['end_nav']/group[0]['pre_nav']-1,
            trades=sum(r['gross']>1e-6 for r in group),turnover=sum(r['gross'] for r in group)/group[0]['pre_nav']))
    daily=np.array([r['return_'] for r in day_rows])
    counts=[r['trades'] for r in day_rows]
    result=dict(candidate=name,cumulative_return=rows[-1]['end_nav']/1e6-1,
        source_period_sharpe=float(42*returns.mean()/returns.std(ddof=1)) if returns.std(ddof=1)>1e-12 else 0.,
        daily_sharpe=float(np.sqrt(252)*daily.mean()/daily.std(ddof=1)) if daily.std(ddof=1)>1e-12 else 0.,
        source_grid_maximum_drawdown=marks(data,rows),
        mean_source_period_turnover=float(np.mean([r['gross']/r['pre_nav'] for r in rows])),
        mean_daily_turnover=float(np.mean([r['turnover'] for r in day_rows])),fees_usd=sum(r['fee'] for r in rows),
        average_stock_exposure=float(np.mean([r['stock_exposure'] for r in rows])),
        sessions=len(day_rows),periods=len(rows),trade_rounds=sum(counts),no_trade_days=sum(x==0 for x in counts),
        multiple_trade_days=sum(x>1 for x in counts),max_trade_rounds_in_day=max(counts),
        mean_trade_rounds_per_day=float(np.mean(counts)),trade_count_histogram={str(n):counts.count(n) for n in range(8)},
        metrics_are_official=False)
    return result


def daily_control_to_steps(data,old_rows):
    lookup={r['day']:r for r in old_rows};result=[];previous_cash=1e6;previous_q=np.zeros(30)
    for j,i in enumerate(data['val']):
        day=str(data['daily']['dates'][data['day_index'][i]])
        r=lookup[day];first=j==0 or result[-1]['day']!=day
        q=np.asarray(r['shares']);cash=r['cash'];px=data['open'][i]
        pre=float(previous_cash+previous_q@px)
        endpoint=data['session_closes'][data['day_index'][i]] if j==len(data['val'])-1 else data['open'][i+1]
        end=float(cash+q@endpoint)
        result.append(dict(time=str(data['times'][i]),day=day,pre_nav=pre,end_nav=end,period_return=end/pre-1,
            gross=r['gross'] if first else 0.,fee=r['fee'] if first else 0.,cash=cash,shares=q.tolist(),
            stock_exposure=float(q@px/(cash+q@px))))
        previous_cash,previous_q=cash,q
    return result


def rank_cohort(metrics):
    frame=pd.DataFrame(metrics).set_index('candidate')
    keys=[('cumulative_return',False),('source_period_sharpe',False),('source_grid_maximum_drawdown',True),('mean_source_period_turnover',True)]
    ranking=pd.concat([frame[k].rank(method='average',ascending=a).rename(k+'_rank') for k,a in keys],axis=1)
    ranking['mean_metric_rank']=ranking.mean(1)
    ranking=ranking.join(frame[[k for k,_ in keys]])
    ranking=ranking.sort_values(['mean_metric_rank','cumulative_return','source_period_sharpe','source_grid_maximum_drawdown','mean_source_period_turnover'],ascending=[True,False,False,True,True])
    return ranking.reset_index().to_dict('records')


def controls(data):
    daily=data['daily'];idx=data['val_days']
    source=dict(cash=base.baseline(daily,idx,False),equal_buy_hold=base.baseline(daily,idx,True),LW_RISK25=base.reference_rows())
    result={}
    for name,old_rows in source.items():
        step_rows=daily_control_to_steps(data,old_rows)
        result[name]=dict(rows=step_rows,metrics=summarize(data,step_rows,name))
    for seed in SEEDS:
        old=ROOT/'work/deeparies_r1_development/fits'/f'state_aux_seed_{seed}'/'gate_0.03_daily_ledger.json'
        rows=daily_control_to_steps(data,json.loads(old.read_text()))
        result[f'fixed_filter_seed_{seed}']=dict(rows=rows,metrics=summarize(data,rows,f'fixed_filter_seed_{seed}'))
    base.dump(HERE/'controls.json',{k:v['metrics'] for k,v in result.items()})
    return result


def main():
    torch.set_num_threads(4)
    data=prepare()
    plan=dict(created_at_utc=pd.Timestamp.now(tz='UTC').isoformat(),source_sha256=base.sha(__file__),
        modes=list(MODES),seeds=list(SEEDS),policy_fits=4,forecasters=2,
        forecast_epochs=FORECAST_EPOCHS,policy_epochs=POLICY_EPOCHS,
        policy='Learned HOLD/trade gate and conditional target weights at every observed source-grid event',
        forbidden_shortcuts_removed=['once-per-day decision restriction','hard minimum-notional HOLD threshold'],
        training='2021-2023 only; randomized 60-session episodes from each training year',
        selection='Compare both seeds and all four metrics against same-grid fixed-filter controls',
        validation='2024 already-seen development; no 2025 or 2026 evaluation',
        stopping='Complete predetermined 48-epoch fits; further revisions tracked as new development experiments',
        exact_competition_replay=False,original_paper_reproduction=False,external_API_calls=0,submissions=0,
        ledger_convention='Post-fee target NAV; backend reconciliation pending',upstream_license_confirmed=False)
    if (HERE/'plan.json').exists():
        old=json.loads((HERE/'plan.json').read_text());assert old['source_sha256']==base.sha(__file__)
    else:base.dump(HERE/'plan.json',plan)
    reference=controls(data);records=[]
    for seed in SEEDS:
        feature_path=HERE/'forecasters'/f'seed_{seed}'/'features.pt'
        if feature_path.exists():features=torch.load(feature_path,weights_only=True)
        else:
            features,forecast_path=pretrain_forecaster(data,seed)
            torch.save(features,forecast_path/'features.pt')
        for mode,penalty in MODES:
            path=HERE/'fits'/f'{mode}_seed_{seed}'
            if (path/'checkpoint.pt').exists():
                saved=torch.load(path/'checkpoint.pt',weights_only=True)
                assert saved['config']['source_sha256']==base.sha(__file__)
                policy=TradingPolicy(features.shape[-1]);policy.load_state_dict(saved['state_dict'])
            else:policy,path=train_policy(features,data,mode,penalty,seed)
            result=rollout(policy,features,data,data['val'],False)
            metric=summarize(data,result['rows'],f'{mode}_seed_{seed}')
            metric.update(mode=mode,seed=seed)
            cohort=[reference[k]['metrics'] for k in ('cash','equal_buy_hold','LW_RISK25')]+[metric]
            metric['cohort_ranks']=rank_cohort(cohort)
            comparison=rank_cohort([reference[f'fixed_filter_seed_{seed}']['metrics'],metric])
            metric['paired_with_fixed_filter']=comparison
            base.dump(path/'validation_ledger.json',result['rows']);base.dump(path/'validation_metrics.json',metric)
            records.append(metric);base.dump(HERE/'progress.json',records)
            print(json.dumps(dict(evaluation=metric),ensure_ascii=False),flush=True)
    summary=[]
    for mode,_ in MODES:
        group=[r for r in records if r['mode']==mode]
        keys=['cumulative_return','source_period_sharpe','daily_sharpe','source_grid_maximum_drawdown',
              'mean_source_period_turnover','mean_daily_turnover','average_stock_exposure','mean_trade_rounds_per_day']
        summary.append(dict(mode=mode,seeds=len(group),**{k:float(np.mean([r[k] for r in group])) for k in keys},
            seed_return_range=[min(r['cumulative_return'] for r in group),max(r['cumulative_return'] for r in group)]))
    final=dict(plan=plan,data_manifest=data['manifest'],records=records,summary=summary,
        controls={k:v['metrics'] for k,v in reference.items()},
        status='Completed development comparison; improvement decided from evidence, not promised',
        limitations=['Source timestamps differ from competition fills; this is a source-grid development proxy.',
                     '2024 has been repeatedly used for development; no fresh holdout claim.',
                     'Forecaster is frozen after separate supervised pretraining; this is a designed variant.',
                     'Bar completion assumption does not certify historical feed publication or organizer-feed identity.',
                     'Missing observed opens retain quantity holdings and use disclosed stale marks.',
                     'Backend execution target convention and original software license remain unconfirmed.'])
    base.dump(OUT/'결과.json',final)
    pd.DataFrame(summary).to_csv(OUT/'설정별_비교.csv',index=False)
    pd.DataFrame([{k:v for k,v in r.items() if not isinstance(v,(list,dict))} for r in records]).to_csv(OUT/'seed별_비교.csv',index=False)
    shutil.copyfile(__file__,OUT/'experiment.py')
    for seed in SEEDS:
        for mode,_ in MODES:
            path=HERE/'fits'/f'{mode}_seed_{seed}';dest=OUT/'checkpoints'/path.name
            dest.mkdir(parents=True,exist_ok=True)
            for f in ('checkpoint.pt','config.json','seal.json','validation_metrics.json'):shutil.copyfile(path/f,dest/f)
        dest=OUT/'forecasters'/f'seed_{seed}';dest.mkdir(parents=True,exist_ok=True)
        for f in ('checkpoint.pt','history.json','forecast_development_diagnostics.json'):
            shutil.copyfile(HERE/'forecasters'/f'seed_{seed}'/f,dest/f)
    base.dump(OUT/'artifact_seal.json',{str(p.relative_to(OUT)):base.sha(p) for p in sorted(OUT.rglob('*')) if p.is_file() and p.name!='artifact_seal.json'})
    print(json.dumps(dict(completed=True,summary=summary),ensure_ascii=False),flush=True)


if __name__=='__main__':main()
