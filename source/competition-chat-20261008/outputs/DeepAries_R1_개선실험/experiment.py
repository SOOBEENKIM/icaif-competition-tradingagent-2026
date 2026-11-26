"""Private research: DeepAries-module-derived daily-R1 development ablations.

Not original-paper reproduction and not an official seven-round simulation.
The upstream PPO updater/environment are never used. All training endpoints are
before 2024; 2024 is already-seen development validation. No 2026 prices/API.
"""
import argparse
import importlib.util
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.distributions import Normal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / 'outputs/DeepAries_R1_개선실험'
spec = importlib.util.spec_from_file_location('previous_pilot', ROOT/'work/deeparies_r1_pilot/pilot.py')
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
HORIZONS = (1, 5, 20)
SEEDS = (20261008, 20261009)
EPOCHS = 12
GATES = (0., .03)
MODES = (
    ('state_only', 0., 0.),
    ('state_aux', .05, 0.),
    ('state_cost', 0., .003),
    ('state_aux_cost', .05, .003),
)


def load_data():
    with np.load(ROOT/'work/deeparies_r1_pilot/inputs.npz') as f:
        data = {k: f[k].copy() for k in f.files if k != 'dates'}
    # The legacy archive stores dates as object arrays. Rebuild strings from the
    # verified parquet instead of enabling pickle deserialization.
    day_column = pd.read_parquet(base.SOURCE, columns=['trading_date']).trading_date
    data['dates'] = pd.DatetimeIndex(sorted(pd.to_datetime(day_column).unique())).strftime('%Y-%m-%d').to_numpy(dtype=str)
    dates = data['dates']
    assert dates[-1] == '2025-12-31'
    assert base.sha(base.SOURCE) == json.loads((ROOT/'work/deeparies_r1_pilot/data_manifest.json').read_text())['source_sha256']
    before_2024 = int(np.searchsorted(dates, '2024-01-01'))
    before_2025 = int(np.searchsorted(dates, '2025-01-01'))
    train = data['train_idx']
    # All four modes use the same shorter training span, even with aux disabled.
    train = train[train + max(HORIZONS)-1 < before_2024]
    val = data['val_idx']
    prev = np.vstack([data['close'][0], data['close'][:-1]])
    labels = np.full((len(dates), 30, len(HORIZONS)), np.nan, dtype=np.float32)
    for k, h in enumerate(HORIZONS):
        origins = np.arange(1, before_2025-h+1)
        labels[origins, :, k] = 100*np.log(data['close'][origins+h-1]/prev[origins])/np.sqrt(h)
    assert np.isfinite(labels[train]).all()
    assert dates[train[-1]+19] < '2024-01-01'
    assert dates[val[0]] == '2024-01-02' and dates[val[-1]] == '2024-12-31'
    data.update(prev_close=prev, labels=labels)
    return data, train, val


class Policy(base.Policy):
    def __init__(self):
        super().__init__()
        # Same architecture/initialization for every ablation, active aux or not.
        self.state_project = torch.nn.Sequential(torch.nn.Linear(4, 128), torch.nn.Tanh())
        torch.nn.init.zeros_(self.state_project[0].weight)
        torch.nn.init.zeros_(self.state_project[0].bias)
        self.forecast_head = torch.nn.Linear(128, len(HORIZONS))
        torch.nn.init.zeros_(self.forecast_head.weight)
        torch.nn.init.zeros_(self.forecast_head.bias)

    def encode(self, x):
        n = len(x)
        z = self.core.model(x.reshape(n*31, 20, 6), None, None, None)
        z = self.core.Temporal(z)
        return self.core.shared_rep(z).reshape(n, 31, 128)

    def heads(self, encoded, state):
        joined = encoded + self.state_project(state)
        n = len(encoded)
        portfolio = self.core.portfolio_head(joined.reshape(n*31, 128))
        mu = self.core.layer_mu(portfolio).reshape(n, 31)
        std = .05 + .45*torch.sigmoid(self.core.layer_std(portfolio).reshape(n, 31))
        value = self.core.layer_value[0](portfolio).reshape(n, 31).mean(1)
        predictions = self.forecast_head(encoded[:, :30])
        return mu, std, value, predictions

    def forward(self, x, state):
        return self.heads(self.encode(x), state)


def known_state(cash, shares, known_prices, peak_known_nav):
    """Quantity state marked at prior close, never the upcoming execution open."""
    nav = float(cash + shares @ known_prices)
    assert nav > 0 and peak_known_nav >= nav-1e-6
    weights = np.r_[shares*known_prices/nav, cash/nav]
    return np.column_stack([weights, np.full(31, cash/nav),
        np.full(31, 1-nav/peak_known_nav), np.full(31, np.log(nav/1e6))]).astype('float32')


def gate_target(cash, shares, known_prices, weights, threshold):
    """Gate uses prior-close estimated notional; HOLD preserves actual shares."""
    known_nav = float(cash + shares @ known_prices)
    _, _, estimated_gross, _ = base.rebalance(cash, shares, known_prices, weights)
    return estimated_gross/known_nav >= threshold


def rollout(model, data, indices, stochastic, extra_cost=0., gate=0.):
    model.eval()
    contexts, actions, logps, values, rewards, rows = [], [], [], [], [], []
    cash, shares, peak = 1e6, np.zeros(30), 1e6
    with torch.no_grad():
        encoded = torch.cat([model.encode(torch.from_numpy(data['X'][indices[j:j+32]]))
                             for j in range(0, len(indices), 32)])
        for j, i in enumerate(indices):
            known_px = data['prev_close'][i]
            peak = max(peak, float(cash + shares @ known_px))
            state = known_state(cash, shares, known_px, peak)
            mu, std, value, _ = model.heads(encoded[j:j+1], torch.from_numpy(state[None]))
            dist = Normal(mu, std)
            action = dist.sample() if stochastic else mu
            lp = dist.log_prob(action).sum(1)
            weights = base.capped_weights(action[0].numpy())
            trade = bool(data['valid_open'][i]) and gate_target(cash, shares, known_px, weights, gate)
            pre = float(cash + shares @ data['open'][i])
            gross = fee = 0.
            if trade:
                cash, shares, gross, fee = base.rebalance(cash, shares, data['open'][i], weights)
            final = j == len(indices)-1
            endpoint = data['open'][i+1] if stochastic or not final else data['close'][i]
            end = float(cash + shares @ endpoint)
            net_reward = 100*math.log(end/pre)
            # Explicit additional *training-only* cost, beyond charged .001 fee.
            reward = net_reward - 100*extra_cost*gross/pre
            contexts.append(state)
            actions.append(action[0])
            logps.append(lp[0])
            values.append(value[0])
            rewards.append(reward)
            rows.append(dict(day=str(data['dates'][i]), pre_nav=pre, end_nav=end,
                daily_return=end/pre-1, gross=gross, fee=fee, cash=cash,
                shares=shares.tolist(), stock_exposure=float(shares@data['open'][i]/(cash+shares@data['open'][i])),
                target_stocks=weights.tolist(), held_by_gate=bool(data['valid_open'][i]) and not trade))
    return dict(states=torch.from_numpy(np.stack(contexts)), actions=torch.stack(actions),
        old_logp=torch.stack(logps), values=torch.stack(values),
        rewards=np.asarray(rewards, dtype='float32'), rows=rows)


def train(data, indices, name, aux_coefficient, extra_cost, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = Policy()
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)
    path = HERE/'fits'/f'{name}_seed_{seed}'
    path.mkdir(parents=True, exist_ok=False)
    config = dict(name=name, seed=seed, epochs=EPOCHS, aux_coefficient=aux_coefficient,
        additional_training_cost_rate=extra_cost, actual_ledger_fee_rate=.001,
        horizons=list(HORIZONS), target_definition='100 * log(close[t+h-1]/close[t-1]) / sqrt(h)',
        state_definition=['prior-close-marked asset weight including cash', 'known cash fraction',
                          'drawdown at known prior-close portfolio marks', 'log known NAV / initial NAV'],
        label_window='Every training label endpoint before 2024-01-01; common origins across modes',
        trained_from_scratch=True, pretrained_checkpoint_loaded=False,
        learning_rate=3e-4, ppo_clip=.2, gamma=.99, gae_lambda=.95,
        update_epochs=4, batch_size=64, entropy_coefficient=.001,
        value_coefficient=.5, gradient_clip=.5, d_model=64, e_layers=1,
        parameters=sum(p.numel() for p in model.parameters()),
        source_sha256=base.sha(__file__), upstream_commit='634f559cf4603eeb2ba7509e31319d076b21c16c',
        checkpoint_selection='Predetermined final epoch; no intermediate validation reads',
        adaptive_interval_head_enabled=False, inference_gate_variants=list(GATES),
        official_metrics=False, online_submissions=0)
    base.dump(path/'config.json', config)
    X = torch.from_numpy(data['X'][indices])
    y = torch.from_numpy(data['labels'][indices])
    history, started = [], time.time()
    for epoch in range(EPOCHS):
        r = rollout(model, data, indices, True, extra_cost)
        old_values = r['values'].numpy()
        advantages = np.zeros(len(indices), dtype='float32')
        carry = 0.
        for t in reversed(range(len(indices))):
            next_value = old_values[t+1] if t+1<len(indices) else 0.
            delta = r['rewards'][t] + .99*next_value-old_values[t]
            carry = delta + .99*.95*carry
            advantages[t] = carry
        returns = torch.from_numpy(advantages+old_values)
        adv = torch.from_numpy((advantages-advantages.mean())/(advantages.std()+1e-8))
        losses, aux_losses, clipped = [], [], []
        model.train()
        for _ in range(4):
            for batch in torch.randperm(len(indices)).split(64):
                mu, std, value, pred = model(X[batch], r['states'][batch])
                lp = Normal(mu, std).log_prob(r['actions'][batch]).sum(1)
                ratio = (lp-r['old_logp'][batch]).clamp(-10, 10).exp()
                policy_loss = -torch.minimum(ratio*adv[batch], ratio.clamp(.8, 1.2)*adv[batch]).mean()
                value_loss = torch.nn.functional.smooth_l1_loss(value, returns[batch])
                aux_loss = torch.nn.functional.smooth_l1_loss(pred, y[batch])
                entropy = Normal(mu, std).entropy().mean()
                loss = policy_loss + .5*value_loss + aux_coefficient*aux_loss - .001*entropy
                assert torch.isfinite(loss)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), .5)
                opt.step()
                losses.append(float(loss.detach()))
                aux_losses.append(float(aux_loss.detach()))
                clipped.append(float(((ratio<.8)|(ratio>1.2)).float().mean()))
        record = dict(mode=name, seed=seed, epoch=epoch+1,
            training_stochastic_net_return=r['rows'][-1]['end_nav']/1e6-1,
            training_stochastic_mean_turnover=float(np.mean([x['gross']/x['pre_nav'] for x in r['rows']])),
            mean_loss=float(np.mean(losses)), mean_aux_loss=float(np.mean(aux_losses)),
            mean_ppo_clip_fraction=float(np.mean(clipped)), elapsed_seconds=time.time()-started)
        history.append(record)
        base.dump(path/'history.json', history)
        print(json.dumps(record), flush=True)
    torch.save({'state_dict':model.state_dict(), 'config':config}, path/'checkpoint.pt')
    base.dump(path/'seal.json', dict(checkpoint_sha256=base.sha(path/'checkpoint.pt'),
        config_sha256=base.sha(path/'config.json'), history_sha256=base.sha(path/'history.json')))
    return model, path


def forecast_diagnostics(model, data, indices):
    valid = indices[indices+19 < np.searchsorted(data['dates'], '2025-01-01')]
    with torch.no_grad():
        pred = torch.cat([model.forecast_head(model.encode(torch.from_numpy(data['X'][valid[j:j+32]]))[:, :30])
                          for j in range(0, len(valid), 32)]).numpy()
    result = {}
    for k, h in enumerate(HORIZONS):
        ic, rankic = [], []
        for p, truth in zip(pred[:,:,k], data['labels'][valid,:,k]):
            if np.std(p)>1e-10 and np.std(truth)>1e-10:
                ic.append(float(np.corrcoef(p, truth)[0,1]))
                rankic.append(float(pd.Series(p).rank().corr(pd.Series(truth).rank())))
        result[str(h)] = dict(days=len(ic), mean_IC=float(np.mean(ic)) if ic else None,
            mean_RankIC=float(np.mean(rankic)) if rankic else None,
            mean_scaled_smooth_l1=float(np.mean(np.where(np.abs(pred[:,:,k]-data['labels'][valid,:,k])<1,
                .5*(pred[:,:,k]-data['labels'][valid,:,k])**2, np.abs(pred[:,:,k]-data['labels'][valid,:,k])-.5))))
    return result


def price_marks_cache():
    raw = pd.read_parquet(base.SOURCE)
    raw['timestamp_et'] = pd.to_datetime(raw.timestamp_et)
    p = raw.pivot(index='timestamp_et', columns='ticker', values='open').reindex(columns=base.SYMBOLS).ffill()
    p = p[(p.index.year == 2024)]
    return {day:(frame.index.astype(str).tolist(), frame.to_numpy(dtype=float))
            for day, frame in p.groupby(p.index.strftime('%Y-%m-%d'))}


def marks_for(data, rows, cache):
    marks = []
    lookup = {str(d):i for i,d in enumerate(data['dates'])}
    for r in rows:
        times, prices = cache[r['day']]
        vals = r['cash'] + prices @ np.asarray(r['shares'])
        marks.extend(dict(time=t, nav=float(v)) for t,v in zip(times, vals))
        i = lookup[r['day']]
        marks.append(dict(time=r['day']+' close', nav=float(r['cash']+np.asarray(r['shares'])@data['close'][i])))
    return marks


def diagnostic_equal_daily(data, indices):
    cash, shares, rows = 1e6, np.zeros(30), []
    for j,i in enumerate(indices):
        pre = float(cash+shares@data['open'][i])
        cash, shares, gross, fee = base.rebalance(cash, shares, data['open'][i], np.full(30, 1/31))
        endpoint = data['close'][i] if j == len(indices)-1 else data['open'][i+1]
        end = float(cash+shares@endpoint)
        rows.append(dict(day=str(data['dates'][i]), pre_nav=pre, end_nav=end,
            daily_return=end/pre-1, gross=gross, fee=fee, cash=cash, shares=shares.tolist(),
            stock_exposure=float(shares@data['open'][i]/(cash+shares@data['open'][i]))))
    return rows


def window_metrics(data, all_rows, start, length, cache):
    """Rebase a slice; positions carried from annual account, NOT fresh-start mock."""
    rows = all_rows[start:start+length]
    first_nav = rows[0]['pre_nav']
    returns = np.array([r['daily_return'] for r in rows])
    vals = np.array([first_nav]+[m['nav'] for m in marks_for(data, rows, cache)])
    return dict(cumulative_return=rows[-1]['end_nav']/first_nav-1,
        daily_sharpe=float(np.sqrt(252)*returns.mean()/returns.std(ddof=1)) if returns.std(ddof=1)>1e-12 else 0.,
        observed_hourly_maximum_drawdown=float((1-vals/np.maximum.accumulate(vals)).max()),
        mean_daily_buy_plus_sell_turnover=float(np.mean([r['gross']/r['pre_nav'] for r in rows])))


def relative_ranks(metrics):
    frame = pd.DataFrame(metrics).set_index('candidate')
    keys = [('cumulative_return',False), ('daily_sharpe',False),
            ('observed_hourly_maximum_drawdown',True), ('mean_daily_buy_plus_sell_turnover',True)]
    ranks = pd.concat([frame[k].rank(method='average', ascending=ascending).rename(k+'_rank')
                       for k,ascending in keys], axis=1)
    ranks['proxy_mean_metric_rank'] = ranks.mean(axis=1)
    return ranks.reset_index().to_dict('records')


def evaluate(model, data, indices, path, name, seed, cache, controls):
    records = []
    ic = forecast_diagnostics(model, data, indices)
    base.dump(path/'forecast_diagnostics.json', ic)
    for gate in GATES:
        rows = rollout(model, data, indices, False, gate=gate)['rows']
        candidate = f'{name}_seed_{seed}_gate_{gate:.2f}'
        metrics = dict(candidate=candidate, mode=name, seed=seed, gate=gate,
            **base.summaries(rows, marks_for(data, rows, cache)), forecast_diagnostics=ic)
        rankset = [controls[k]['metrics'] for k in ('cash','equal_buy_hold','LW_RISK25')] + [metrics]
        ranks = relative_ranks(rankset)
        rank = next(x for x in ranks if x['candidate'] == candidate)
        metrics.update(rank)
        metrics['LW_RISK25_proxy_mean_rank'] = next(x['proxy_mean_metric_rank'] for x in ranks if x['candidate']=='LW_RISK25')
        window_results = []
        for start in range(0, len(indices)-14, 15):
            window = [dict(candidate=k, **window_metrics(data, controls[k]['rows'], start, 15, cache))
                      for k in ('cash', 'equal_buy_hold', 'LW_RISK25')]
            window.append(dict(candidate=candidate, **window_metrics(data, rows, start, 15, cache)))
            wr = relative_ranks(window)
            cr = next(x['proxy_mean_metric_rank'] for x in wr if x['candidate']==candidate)
            lr = next(x['proxy_mean_metric_rank'] for x in wr if x['candidate']=='LW_RISK25')
            er = next(x['proxy_mean_metric_rank'] for x in wr if x['candidate']=='equal_buy_hold')
            window_results.append(dict(first_day=rows[start]['day'], last_day=rows[start+14]['day'],
                candidate_mean_rank=cr, LW_mean_rank=lr, equal_mean_rank=er, ranks=wr,
                interpretation='Non-overlapping slices of continuous annual accounts; positions carried, not independent fresh-start contests'))
        metrics['windows'] = dict(count=len(window_results),
            wins_vs_LW=sum(x['candidate_mean_rank']<x['LW_mean_rank'] for x in window_results),
            ties_vs_LW=sum(x['candidate_mean_rank']==x['LW_mean_rank'] for x in window_results),
            wins_vs_equal=sum(x['candidate_mean_rank']<x['equal_mean_rank'] for x in window_results),
            mean_rank=float(np.mean([x['candidate_mean_rank'] for x in window_results])))
        base.dump(path/f'gate_{gate:.2f}_daily_ledger.json', rows)
        base.dump(path/f'gate_{gate:.2f}_metrics.json', metrics)
        base.dump(path/f'gate_{gate:.2f}_15session_continuous_account_slices.json', window_results)
        records.append(metrics)
        print(json.dumps(dict(evaluation=candidate, **{k:v for k,v in metrics.items() if k in (
            'cumulative_return','daily_sharpe','observed_hourly_maximum_drawdown',
            'mean_daily_buy_plus_sell_turnover','proxy_mean_metric_rank','windows')})), flush=True)
    return records


def prepare_controls(data, indices, cache):
    rows = dict(cash=base.baseline(data, indices, False),
                equal_buy_hold=base.baseline(data, indices, True),
                LW_RISK25=base.reference_rows(), equal_daily_diagnostic=diagnostic_equal_daily(data, indices))
    out = {}
    for name, ledger in rows.items():
        assert [r['day'] for r in ledger] == data['dates'][indices].tolist()
        metrics = dict(candidate=name, **base.summaries(ledger, marks_for(data, ledger, cache)))
        out[name] = dict(rows=ledger, metrics=metrics)
    base.dump(HERE/'control_metrics.json', [x['metrics'] for x in out.values()])
    return out


def register_plan(data, train, val):
    plan = dict(experiment='Holdings-state + auxiliary prediction + turnover penalty factorial',
        created_at_utc=pd.Timestamp.now(tz='UTC').isoformat(), modes=list(MODES), seeds=list(SEEDS),
        policy_fits=8, epochs_per_fit=EPOCHS, inference_gates=list(GATES),
        train_first=str(data['dates'][train[0]]), train_last=str(data['dates'][train[-1]]),
        training_latest_aux_endpoint=str(data['dates'][train[-1]+19]),
        validation_first=str(data['dates'][val[0]]), validation_last=str(data['dates'][val[-1]]),
        predetermined_configs=True, validation_previously_seen=True,
        candidate_selection='Compare mode/gate mean ranks across both seeds; disclose all alternatives and seed variability',
        primary_comparison='Daily proxies; fixed cohort cash/equal-buy-hold/LW/candidate separately for each candidate',
        rank_formula='Average tied per-metric ranks; not official rankings because timestamps/metrics are daily proxies',
        source_sha256=base.sha(__file__), data_sha256=base.sha(base.SOURCE),
        legacy_reference='Existing LW_RISK25 checkpoint, not retrained; prior pilot has different last training origin',
        use_2025_for_evaluation=False, use_2026=False, upstream_updater_reused=False,
        upstream_environment_reused=False, source_license_status='Upstream software license unconfirmed; private research artifact, not approved submission package',
        ledger_target='Post-fee NAV bisection; equality with backend execution not yet reconciled',
        prediction_labels='Aux labels are training-only close returns; cannot enter inference state',
        interval_learning='Disabled; three forecast horizons are not learned holding intervals',
        development_slices='16 nonoverlapping 15-session continuous-account slices, remaining 12 days excluded; not fresh-start mock contests')
    base.dump(HERE/'registered_plan.json', plan)
    return plan


def finalize(records, controls, plan):
    summary = []
    for name, _, _ in MODES:
        for gate in GATES:
            subset = [r for r in records if r['mode']==name and r['gate']==gate]
            summary.append(dict(mode=name, gate=gate, seeds=len(subset),
                mean_proxy_metric_rank=float(np.mean([r['proxy_mean_metric_rank'] for r in subset])),
                mean_return=float(np.mean([r['cumulative_return'] for r in subset])),
                min_return=float(min(r['cumulative_return'] for r in subset)),
                max_return=float(max(r['cumulative_return'] for r in subset)),
                mean_daily_sharpe=float(np.mean([r['daily_sharpe'] for r in subset])),
                mean_hourly_MDD=float(np.mean([r['observed_hourly_maximum_drawdown'] for r in subset])),
                mean_daily_turnover=float(np.mean([r['mean_daily_buy_plus_sell_turnover'] for r in subset])),
                mean_stock_exposure=float(np.mean([r['average_stock_exposure'] for r in subset])),
                mean_slice_rank=float(np.mean([r['windows']['mean_rank'] for r in subset]))))
    ordered = sorted(summary, key=lambda r:(r['mean_proxy_metric_rank'], -r['mean_return'], -r['mean_daily_sharpe'], r['mean_hourly_MDD'], r['mean_daily_turnover']))
    result = dict(plan=plan, fits_completed=8, candidates=records, grouped_summary=summary,
        controls=[v['metrics'] for v in controls.values()], development_preferred_setting=ordered[0],
        status='Completed daily-R1 development comparison; not official competition validation',
        fresh_holdout_performance_established=False, competition_winner_established=False,
        limitations=['2024 already seen; candidate selection is development, not unbiased validation.',
                     'No exact historical seven-round fills or certified official daily closes.',
                     'Two seeds and twelve epochs are insufficient to establish convergence.',
                     'Historical source adjustment/corporate actions and backend target convention not independently certified.',
                     'The existing Diffolio comparator was not retrained in this experiment.',
                     'No adaptive interval head; gates are deterministic known-price filters.',
                     'Continuous-account window slices carry positions and are not independent mock competitions.',
                     'Upstream software license remains unconfirmed.'])
    base.dump(OUT/'结果.json', result)
    pd.DataFrame(summary).to_csv(OUT/'설정별_비교.csv', index=False)
    flat = [{k:v for k,v in r.items() if not isinstance(v,(list,dict))} for r in records]
    pd.DataFrame(flat).to_csv(OUT/'seed별_비교.csv', index=False)
    base.dump(OUT/'실험_사양.json', plan)
    shutil.copyfile(__file__, OUT/'experiment.py')
    for name, _, _ in MODES:
        for seed in SEEDS:
            path = HERE/'fits'/f'{name}_seed_{seed}'
            dest = OUT/'checkpoints'/path.name
            dest.mkdir(parents=True, exist_ok=True)
            for f in ('checkpoint.pt','config.json','seal.json','forecast_diagnostics.json'):
                shutil.copyfile(path/f, dest/f)
    base.dump(OUT/'artifact_seal.json', {str(p.relative_to(OUT)):base.sha(p)
        for p in sorted(OUT.rglob('*')) if p.is_file() and p.name!='artifact_seal.json'})
    print(json.dumps(dict(completed=True, preferred=ordered[0]), ensure_ascii=False), flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--plan-only', action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(4)
    data, train_idx, val_idx = load_data()
    plan_path = HERE/'registered_plan.json'
    if plan_path.exists():
        plan=json.loads(plan_path.read_text())
        assert plan['source_sha256']==base.sha(__file__)
    else:
        plan=register_plan(data,train_idx,val_idx)
    if args.plan_only:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return
    cache=price_marks_cache()
    controls=prepare_controls(data,val_idx,cache)
    records=[]
    for name, aux, cost in MODES:
        for seed in SEEDS:
            path=HERE/'fits'/f'{name}_seed_{seed}'
            if path.exists():
                checkpoint=torch.load(path/'checkpoint.pt', map_location='cpu', weights_only=True)
                assert checkpoint['config']['source_sha256']==base.sha(__file__)
                model=Policy()
                model.load_state_dict(checkpoint['state_dict'])
            else:
                model,path=train(data,train_idx,name,aux,cost,seed)
            records.extend(evaluate(model,data,val_idx,path,name,seed,cache,controls))
            base.dump(HERE/'progress_results.json', records)
    finalize(records,controls,plan)


if __name__=='__main__':
    main()
