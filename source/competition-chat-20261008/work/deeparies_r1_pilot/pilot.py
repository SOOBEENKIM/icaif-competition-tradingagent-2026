"""DeepAries-derived fixed-R1 development experiment, not an official backtest.

Uses the reviewed upstream iTransformer/ADA_PPO modules, with an explicit cash
asset and capped allocations. The upstream trading environment is not used.
Training sees 2021-2023 only. 2024 is development validation, not a final holdout.
No server, API credential, submission, pretrained checkpoint or 2026 data is used.
"""
import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch.distributions import Normal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
UPSTREAM = ROOT / 'work/DeepAries'
sys.path.insert(0, str(UPSTREAM))
from models.ppo import ADA_PPO

SOURCE = Path('/Users/soobeenkim/Projects/ICAIF2026/data/raw/hourly_market_data_2021_2026.parquet')
REFERENCE = Path('/Users/soobeenkim/Documents/Codex/2026-10-02/codex-thread-01a0f7fc-406d-7d13-9040/work/div_rank_risk_budget_v26_20261008/accounts/LW_RISK25_20261005_2024_annual')
SYMBOLS = ('AAPL MSFT NVDA INTC CRM JPM BAC GS V PYPL LLY JNJ UNH PFE TMO AMZN TSLA WMT NKE KO CAT GE BA XOM CVX GOOGL META DIS T NEE').split()
FEE = .001
SEQ = 20
FEATURES = 6

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def dump(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')

def capped_weights(scores):
    """Softmax over 30 stocks and cash, then redistribute stock-cap excess.

    A deterministic map of latent actions; cash has no upper bound. This
    projection is used during both training rollouts and evaluation.
    """
    z = np.tanh(np.asarray(scores, dtype=np.float64)) / .25
    z -= z.max()
    mass = np.exp(z)
    w = np.zeros(31)
    free = np.ones(31, dtype=bool)
    remaining = 1.
    for _ in range(31):
        trial = remaining * mass[free] / mass[free].sum()
        indices = np.flatnonzero(free)
        hit = indices[(indices < 30) & (trial > .30)]
        if not len(hit):
            w[free] = trial
            break
        w[hit] = .30
        remaining -= .30 * len(hit)
        free[hit] = False
    # Residual is cash; suppress floating-point sums just above one.
    stocks = w[:30]
    if stocks.sum() > 1.:
        stocks *= (1. - 1e-14) / stocks.sum()
    assert (stocks >= 0).all() and (stocks <= .30 + 1e-12).all() and stocks.sum() <= 1.
    return stocks

def rebalance(cash, shares, prices, weights):
    """Solve post-fee target NAV, charging buys plus sells, including first buy."""
    prices = np.asarray(prices, dtype=float)
    w = np.asarray(weights, dtype=float)
    assert prices.shape == w.shape == shares.shape == (30,)
    assert np.isfinite(prices).all() and (prices > 0).all()
    assert np.isfinite(w).all() and (w >= 0).all() and w.max() <= .30 + 1e-12 and w.sum() <= 1.
    values = shares * prices
    before = float(cash + values.sum())
    lo, hi = 0., before
    for _ in range(50):
        mid = (lo + hi) / 2
        if mid + FEE * np.abs(w * mid - values).sum() > before:
            hi = mid
        else:
            lo = mid
    post = (lo + hi) / 2
    new_shares = w * post / prices
    delta = new_shares - shares
    gross = float(np.abs(delta * prices).sum())
    fee = FEE * gross
    new_cash = float(cash - delta @ prices - fee)
    assert new_cash >= -1e-7
    assert math.isclose(new_cash + new_shares @ prices, before - fee, rel_tol=1e-12, abs_tol=1e-6)
    return max(new_cash, 0.), new_shares, gross, fee

def prepare():
    raw = pd.read_parquet(SOURCE)
    raw['trading_date'] = pd.to_datetime(raw.trading_date)
    raw['timestamp_et'] = pd.to_datetime(raw.timestamp_et)
    assert raw.trading_date.max() == pd.Timestamp('2025-12-31')
    raw = raw.sort_values(['timestamp_et', 'ticker'])
    daily = raw.groupby(['trading_date', 'ticker']).agg(
        open=('open', 'first'), high=('high', 'max'), low=('low', 'min'),
        close=('close', 'last'), volume=('volume', 'sum'), first_time=('timestamp_et', 'first'))
    dates = pd.DatetimeIndex(sorted(raw.trading_date.unique()))
    panels = {k: daily[k].unstack('ticker').reindex(index=dates, columns=SYMBOLS) for k in ('open', 'high', 'low', 'close', 'volume')}
    first = daily.first_time.unstack('ticker').reindex(index=dates, columns=SYMBOLS)
    valid_open = panels['open'].notna().all(axis=1).to_numpy().copy()
    valid_open &= first.map(lambda x: pd.notna(x) and x.hour == 9 and x.minute == 30).all(axis=1).to_numpy()
    # Missing data is a HOLD, not a dropped session. Last observable prices mark
    # missing symbols; report this approximation explicitly in the manifest.
    price_open = panels['open'].ffill().to_numpy(dtype=float, na_value=np.nan)
    price_close = panels['close'].ffill().to_numpy(dtype=float, na_value=np.nan)
    prev_close = panels['close'].ffill().shift(1)
    arrays = [((panels[k].ffill() / prev_close) - 1).clip(-.5, .5).to_numpy() for k in ('open', 'high', 'low', 'close')]
    lv = np.log1p(panels['volume'].fillna(0))
    arrays.append(((lv - lv.rolling(20, min_periods=1).mean()) / 5).clip(-2, 2).to_numpy())
    arrays.append(np.zeros_like(price_open))
    daily_features = np.nan_to_num(np.asarray(np.stack(arrays, axis=-1), dtype=np.float64)).astype('float32')
    X = np.zeros((len(dates), 31, SEQ, FEATURES), dtype='float32')
    for i in range(SEQ, len(dates)):
        X[i, :30] = daily_features[i-SEQ:i].transpose(1, 0, 2)
        X[i, 30, :, -1] = 1. # Explicit cash identity, no price return.
    assert np.isfinite(X).all() and np.isfinite(price_open).all() and np.isfinite(price_close).all()
    data = dict(X=X, dates=dates.strftime('%Y-%m-%d').to_numpy(),
                open=price_open, close=price_close, valid_open=valid_open)
    # All inputs stop at the previous completed session; no target is in X.
    train_idx = np.flatnonzero((dates >= '2021-01-01') & (dates < '2024-01-01') & (np.arange(len(dates)) >= SEQ))
    train_idx = train_idx[train_idx + 1 < np.searchsorted(dates, pd.Timestamp('2024-01-01'))]
    val_idx = np.flatnonzero((dates >= '2024-01-01') & (dates < '2025-01-01'))
    manifest = {
        'source': str(SOURCE), 'source_sha256': sha(SOURCE), 'data_first': str(data['dates'][0]),
        'data_last': str(data['dates'][-1]), 'symbols': SYMBOLS,
        'train_origins': len(train_idx), 'train_first': str(data['dates'][train_idx[0]]),
        'train_last': str(data['dates'][train_idx[-1]]),
        'train_final_target_endpoint': str(data['dates'][train_idx[-1]+1]),
        'validation_first': str(data['dates'][val_idx[0]]), 'validation_last': str(data['dates'][val_idx[-1]]),
        'missing_daily_symbols': int(panels['open'].isna().sum().sum()),
        'missing_execution_days': list(data['dates'][~valid_open]),
        'missing_policy': 'HOLD shares on incomplete R1; stale prior observed mark for missing price, explicitly an approximation',
        'feature_cutoff': 'All features for day t end at completed session t-1; causal rolling volume normalization',
        'evaluation': 'R1 daily-return development proxy with available hourly drawdown marks; not official 7-round metrics',
        'raw_bar_starts': sorted(raw.timestamp_et.dt.strftime('%H:%M').unique().tolist()),
        '2025_evaluated': False, '2026_loaded': False,
    }
    dump(HERE/'data_manifest.json', manifest)
    np.savez_compressed(HERE/'inputs.npz', **data, train_idx=train_idx, val_idx=val_idx)
    return data, train_idx, val_idx

class Policy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        c = SimpleNamespace(model='iTransformer', seq_len=SEQ, pred_len=1,
            d_model=64, c_out=1, horizons=[1], output_attention=False,
            embed='timeF', freq='d', dropout=0., factor=5, n_heads=4,
            d_ff=128, e_layers=1, activation='gelu', dec_in=FEATURES, use_adappo=True)
        self.core = ADA_PPO('iTransformer', c, 'fixed_r1_cash_cap_pilot')

    def forward(self, x):
        n = len(x)
        z = x.reshape(n*31, SEQ, FEATURES)
        z = self.core.model(z, None, None, None)
        z = self.core.Temporal(z)
        shared = self.core.shared_rep(z)
        portfolio = self.core.portfolio_head(shared)
        mu = self.core.layer_mu(portfolio).reshape(n, 31)
        # Smooth bounds preserve a gradient throughout the exploration range.
        std = .05 + .45 * torch.sigmoid(self.core.layer_std(portfolio).reshape(n, 31))
        value = self.core.layer_value[0](portfolio).reshape(n, 31).mean(dim=1)
        return mu, std, value

def summaries(rows, marks):
    r = np.array([x['daily_return'] for x in rows])
    values = np.array([1e6]+[x['nav'] for x in marks])
    return dict(cumulative_return=rows[-1]['end_nav']/1e6-1,
        daily_sharpe=float(np.sqrt(252)*r.mean()/r.std(ddof=1)) if r.std(ddof=1)>1e-12 else 0.,
        observed_hourly_maximum_drawdown=float(np.max(1-values/np.maximum.accumulate(values))),
        mean_daily_buy_plus_sell_turnover=float(np.mean([x['gross']/x['pre_nav'] for x in rows])),
        fees_usd=sum(x['fee'] for x in rows), trade_days=sum(x['gross']>1e-6 for x in rows),
        average_stock_exposure=float(np.mean([x['stock_exposure'] for x in rows])),
        days=len(rows), metrics_are_official=False)

def rollout(model, data, indices, stochastic):
    model.eval()
    with torch.no_grad():
        chunks = [model(torch.from_numpy(data['X'][indices[j:j+32]])) for j in range(0,len(indices),32)]
        mus, stds, values = (torch.cat([x[k] for x in chunks]) for k in range(3))
        dist = Normal(mus, stds)
        latent = dist.sample() if stochastic else mus
        logp = dist.log_prob(latent).sum(dim=1)
    cash = 1e6
    shares = np.zeros(30)
    rewards = []
    rows = []
    for j,i in enumerate(indices):
        pre = float(cash + shares @ data['open'][i])
        gross = fee = 0.
        if data['valid_open'][i]:
            w = capped_weights(latent[j].numpy())
            cash,shares,gross,fee = rebalance(cash,shares,data['open'][i],w)
        final = j == len(indices)-1
        end_px = data['close'][i] if final else data['open'][i+1]
        end = float(cash + shares @ end_px)
        # The terminal training reward is open-to-open as well, with the
        # endpoint still strictly before 2024; no validation price enters it.
        if stochastic and final:
            end = float(cash + shares @ data['open'][i+1])
        rewards.append(100*math.log(end/pre))
        rows.append(dict(day=str(data['dates'][i]),pre_nav=pre,end_nav=end,
            daily_return=end/pre-1,gross=gross,fee=fee,cash=cash,
            shares=shares.tolist(),stock_exposure=float(shares @ data['open'][i]/(cash+shares @ data['open'][i]))))
    return latent, logp, values, np.array(rewards,dtype='float32'), rows

def train(data, indices, seed, epochs):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(4)
    model = Policy()
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)
    path = HERE/f'fits/seed_{seed}'
    path.mkdir(parents=True, exist_ok=False)
    config = dict(seed=seed,epochs=epochs,learning_rate=3e-4,ppo_clip=.2,gamma=.99,gae_lambda=.95,
        update_epochs=4,batch_size=64,entropy_coefficient=.001,temperature=.25,
        d_model=64,e_layers=1,n_heads=4,seq_len=SEQ,features=FEATURES,
        exploration_std='0.05 + 0.45 * sigmoid(raw_std); smooth bounds',
        source_upstream_commit='634f559cf4603eeb2ba7509e31319d076b21c16c',
        source_module_sha256=sha(UPSTREAM/'models/ppo.py'),source_pilot_sha256=sha(__file__),
        trained_from_scratch=True,pretrained_checkpoint_loaded=False,
        interval_head_enabled=False,selection='Final predetermined epoch; no validation checkpoint selection',
        scope='DeepAries-derived fixed-R1 ablation, not full original-paper reproduction')
    dump(path/'config.json',config)
    history = []
    start = time.time()
    X = torch.from_numpy(data['X'][indices])
    for epoch in range(epochs):
        latent,old_logp,values,rewards,rows = rollout(model,data,indices,True)
        advantages = np.zeros(len(indices),dtype='float32')
        carry = 0.
        v = values.numpy()
        for t in reversed(range(len(indices))):
            next_v = v[t+1] if t+1<len(indices) else 0.
            delta = rewards[t]+.99*next_v-v[t]
            carry = delta + .99*.95*carry
            advantages[t] = carry
        target = torch.from_numpy(advantages+v)
        adv = torch.from_numpy((advantages-advantages.mean())/(advantages.std()+1e-8))
        stats = []
        model.train()
        for update in range(4):
            order = torch.randperm(len(indices))
            for batch in order.split(64):
                mu,std,value = model(X[batch])
                dist = Normal(mu,std)
                lp = dist.log_prob(latent[batch]).sum(dim=1)
                ratio = (lp-old_logp[batch]).clamp(-10,10).exp()
                policy_loss = -torch.minimum(ratio*adv[batch],ratio.clamp(.8,1.2)*adv[batch]).mean()
                value_loss = torch.nn.functional.smooth_l1_loss(value,target[batch])
                entropy = dist.entropy().mean()
                loss = policy_loss+.5*value_loss-.001*entropy
                assert torch.isfinite(loss)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),.5)
                opt.step()
                stats.append(float(loss.detach()))
        record = dict(epoch=epoch+1,training_cumulative_return=rows[-1]['end_nav']/1e6-1,
            mean_loss=float(np.mean(stats)),elapsed_seconds=time.time()-start,
            training_average_exposure=float(np.mean([x['stock_exposure'] for x in rows])))
        history.append(record)
        dump(path/'history.json',history)
        print(json.dumps(record),flush=True)
    torch.save({'state_dict':model.state_dict(),'config':config},path/'checkpoint.pt')
    dump(path/'seal.json',{'checkpoint_sha256':sha(path/'checkpoint.pt'),'config_sha256':sha(path/'config.json')})
    return model,path

def hourly_marks(data,rows):
    """Drawdown at available actual bar starts and each aggregated daily close."""
    raw = pd.read_parquet(SOURCE)
    raw['timestamp_et'] = pd.to_datetime(raw.timestamp_et)
    raw['trading_date'] = pd.to_datetime(raw.trading_date)
    prices = raw.pivot(index='timestamp_et',columns='ticker',values='open').reindex(columns=SYMBOLS).ffill()
    marks=[]
    for row in rows:
        day = row['day']
        q=np.array(row['shares'])
        selected=prices[prices.index.strftime('%Y-%m-%d') == day]
        for timestamp,p in selected.iterrows():
            marks.append(dict(time=str(timestamp),nav=float(row['cash']+q @ p.to_numpy())))
        i=np.flatnonzero(data['dates'] == day)[0]
        marks.append(dict(time=day+' close',nav=float(row['cash']+q @ data['close'][i])))
    return marks

def baseline(data,indices,equal):
    cash=1e6
    shares=np.zeros(30)
    rows=[]
    for j,i in enumerate(indices):
        pre=float(cash+shares @ data['open'][i])
        gross=fee=0.
        if equal and j==0:
            cash,shares,gross,fee=rebalance(cash,shares,data['open'][i],np.full(30,1/31))
        ep=data['close'][i] if j==len(indices)-1 else data['open'][i+1]
        end=float(cash+shares @ ep)
        rows.append(dict(day=str(data['dates'][i]),pre_nav=pre,end_nav=end,daily_return=end/pre-1,
            gross=gross,fee=fee,cash=cash,shares=shares.tolist(),
            stock_exposure=float(shares @ data['open'][i]/(cash+shares @ data['open'][i]))))
    return rows

def reference_rows():
    seal=json.loads((REFERENCE/'sealed.json').read_text())
    for name,h in seal.items():
        assert sha(REFERENCE/name)==h
    raw=json.loads((REFERENCE/'rounds.json').read_text())
    rows=[]
    for day in sorted({r['day'] for r in raw}):
        dayrows=[r for r in raw if r['day']==day]
        first,last=dayrows[0],dayrows[-1]
        rows.append(dict(day=day,pre_nav=first['pre_nav'],end_nav=last['end_nav'],
            daily_return=last['end_nav']/first['pre_nav']-1,
            gross=sum(r['gross'] for r in dayrows),fee=sum(r['fee'] for r in dayrows),
            cash=first['cash'],shares=first['shares'],stock_exposure=first['stock_exposure']))
    return rows

def evaluate(model,data,indices,path):
    _,_,_,_,candidate=rollout(model,data,indices,False)
    cohorts={'cash':baseline(data,indices,False),'equal_stocks_and_cash_buy_hold':baseline(data,indices,True),
             'current_LW_RISK25_existing_checkpoint':reference_rows(),'DeepAries_derived_R1':candidate}
    comparison=[]
    for name,rows in cohorts.items():
        assert [r['day'] for r in rows] == data['dates'][indices].tolist()
        marks=hourly_marks(data,rows)
        metrics=summaries(rows,marks)
        comparison.append(dict(candidate=name,**metrics))
        dump(path/f'{name}_daily_ledger.json',rows)
        dump(path/f'{name}_valuation_points.json',marks)
    dump(path/'development_comparison.json',comparison)
    pd.DataFrame(comparison).to_csv(path/'development_comparison.csv',index=False)
    print(pd.DataFrame(comparison).to_string(index=False),flush=True)
    return comparison

def test_contracts():
    cash,q,gross,fee=rebalance(1e6,np.zeros(30),np.full(30,100.),np.full(30,1/31))
    assert fee>960 and math.isclose(fee,FEE*gross)
    c2,q2,g2,f2=rebalance(cash,q,np.full(30,100.),np.zeros(30))
    assert f2>0 and np.all(q2==0) and c2<1e6
    for score in [np.zeros(31),np.r_[np.full(3,100),np.full(28,-100)],np.r_[np.full(30,-100),100]]:
        w=capped_weights(score)
        assert w.max()<=.30+1e-12 and w.sum()<=1 and w.min()>=0
    print('PASS: first-buy fee, liquidation fee, cash and stock caps',flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,default=20261008)
    p.add_argument('--epochs',type=int,default=12)
    p.add_argument('--prepare-only',action='store_true')
    args=p.parse_args()
    test_contracts()
    data,train_idx,val_idx=prepare()
    assert data['dates'][train_idx[-1]+1]<'2024-01-01'
    if args.prepare_only:
        print(json.dumps(json.loads((HERE/'data_manifest.json').read_text()),ensure_ascii=False,indent=2))
        return
    model,path=train(data,train_idx,args.seed,args.epochs)
    evaluate(model,data,val_idx,path)

if __name__=='__main__':
    main()
