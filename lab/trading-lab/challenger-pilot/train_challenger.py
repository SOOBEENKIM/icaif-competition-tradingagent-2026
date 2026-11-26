# -*- coding: utf-8 -*-
"""Official-archive-only small diagnostic; root executes after independent data QA.
No external network, old checkpoint load, original-source writes, or submissions.
The MLP is motivated by DPPP's direct portfolio utility, NOT paper reproduction.
"""
from pathlib import Path
import argparse, hashlib, importlib.util, json, os, sys, time, traceback
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent
SEEDS = (20261010, 20261011, 20261012)
RAW_SHA = 'd2d60204836769b7d9472965dbcbde5c5d068ddd4a52b2f3111fded8e17b6f2a'
FEE = .001
GAMMA = 5.
CAP = .30
MAX_EPOCHS = 40
CHECK_EPOCHS = (5, 10, 20, 30, 40)
WARNING = '2025 was previously inspected; chronological OOS diagnostic, not untouched unseen test. Daily proxy is not official competition minute-open scoring.'


def utc():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    with temp.open('w') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')
    os.replace(temp, path)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def progress(**values):
    previous = {}
    path = HERE / 'progress.json'
    if path.exists():
        previous = json.loads(path.read_text())
    previous.update(values)
    previous['updated_at'] = utc()
    previous['warning'] = WARNING
    atomic_json(path, previous)


def load_engine():
    spec = importlib.util.spec_from_file_location('pilot_common_replay', HERE / 'common_daily_replay.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=module
    spec.loader.exec_module(module)
    return module


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=HERE / 'data.npz')
    p.add_argument('--manifest', type=Path, default=HERE / 'data-manifest.json')
    p.add_argument('--run-id', required=True)
    p.add_argument('--device', choices=('mps',), default='mps')
    p.add_argument('--max-seconds', type=int, default=600)
    p.add_argument('--max-epochs', type=int, default=MAX_EPOCHS)
    p.add_argument('--check-only', action='store_true')
    return p.parse_args()


def validate(data, manifest, np):
    required = ('X', 'returns', 'current_open', 'next_open', 'decision_time', 'target_end', 'train', 'valid', 'test')
    for name in required:
        if name not in data:
            raise ValueError('Required input: ' + name)
    x, y = data['X'], data['returns']
    if x.ndim != 3 or x.shape[1] != 30 or y.shape != x.shape[:2]:
        raise ValueError('Expected X[T,30,F], returns[T,30].')
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('No nonfinite features/targets permitted.')
    if (data['current_open'] <= 0).any() or not np.isfinite(data['current_open']).all():
        raise ValueError('No fabricated/nonpositive execution quotes.')
    if data['next_open'].shape != y.shape or not np.isfinite(data['next_open']).all() or (data['next_open'] <= 0).any():
        raise ValueError('Every retained target must have actual next quote.')
    if not np.allclose(y, data['next_open']/data['current_open']-1, atol=1e-7, rtol=1e-6):
        raise ValueError('Returns do not match actual quote endpoints.')
    masks = [data[k].astype(bool) for k in ('train', 'valid', 'test')]
    if any(m.shape != (len(x),) or m.sum() == 0 for m in masks):
        raise ValueError('Empty or malformed split.')
    if np.any(sum(m.astype(int) for m in masks) > 1):
        raise ValueError('Overlapping splits.')
    decisions = data['decision_time'].astype(str)
    ends = data['target_end'].astype(str)
    if not np.all(decisions[1:] > decisions[:-1]) or not np.all(ends > decisions):
        raise ValueError('Times must be sorted unique and target strictly future.')
    limits = ('2024-01-01', '2025-01-01', '2026-01-01')
    for name, mask, limit in zip(('train', 'valid', 'test'), masks, limits):
        if np.any(ends[mask] >= limit):
            raise ValueError('Target endpoint crosses boundary: ' + name)
    if np.any(decisions[masks[1]] < '2024-01-01') or np.any(decisions[masks[2]] < '2025-01-01'):
        raise ValueError('Incorrect chronological validation/test origins.')
    # Manifest contract must positively certify local official-only provenance.
    if manifest.get('raw_sha256') != RAW_SHA:
        raise ValueError('Official archive exact SHA256 absent from manifest.')
    if not manifest.get('raw_path') or digest(manifest['raw_path']) != RAW_SHA:
        raise ValueError('Actual local official raw bytes do not match approved archive SHA.')
    if not manifest.get('official_raw_only', False):
        raise ValueError('Manifest must assert official_raw_only=true after independent builder review.')
    if 'source_end' in data and np.any(data['source_end'].astype(str) > decisions):
        raise ValueError('Feature source ends after decision.')
    if 'tradable' in data and not data['tradable'].astype(bool).all():
        raise ValueError('Builder promised full30 valid execution rows; nontradable input requires explicit engine contract.')
    return masks


def rank_objective(metrics):
    # Predeclared lexicographic proxy utility, not contest four-metric average rank.
    # Only validation replay metrics may enter recipe/epoch selection.
    def numeric(name, sign=1.):
        value=metrics.get(name)
        return -float('inf') if value is None else sign*float(value)
    return (numeric('sharpe_ratio'),numeric('cumulative_return'),numeric('maximum_drawdown',-1.),numeric('turnover',-1.))


def main():
    args = parse_args()
    if not args.run_id or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in args.run_id):
        raise ValueError('run-id must be a simple identifier.')
    if not 1 <= args.max_seconds <= 600 or not 1 <= args.max_epochs <= MAX_EPOCHS:
        raise ValueError('Cannot expand predeclared600seconds/40epochs cap.')
    # Imports only local installed libraries; no package installation/network.
    import numpy as np
    import torch
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    import lightgbm as lgb
    import joblib
    np.random.seed(SEEDS[0])
    torch.set_num_threads(4)
    data = {k: v for k, v in np.load(args.data, allow_pickle=False).items()}
    manifest = json.loads(args.manifest.read_text())
    if manifest.get('dataset_sha256') != digest(args.data):
        raise ValueError('Dataset bytes differ from independent builder manifest.')
    if manifest.get('common_replay_sha256') != digest(HERE/'common_daily_replay.py'):
        raise ValueError('Engine bytes differ from independent builder manifest.')
    train, valid, test = validate(data, manifest, np)
    engine = load_engine()
    if not hasattr(engine, 'replay'):
        raise ValueError('Independent engine must export replay(weights, data, mask, cost=.001).')
    run = HERE / 'runs' / args.run_id
    if run.exists():
        raise ValueError('Run directory already exists; no checkpoint overwrite.')
    prereg = {'created_at': utc(), 'run_id': args.run_id, 'status':'CHECK_ONLY' if args.check_only else 'PREREGISTERED',
        'paid_api_krw':0, 'warning':WARNING, 'device_required':'mps', 'seeds':list(SEEDS),
        'max_seconds':args.max_seconds, 'max_epochs':args.max_epochs, 'validation_check_epochs':list(CHECK_EPOCHS),
        'libraries':{'python':sys.version.split()[0],'numpy':np.__version__,'torch':torch.__version__,'lightgbm':lgb.__version__,'lightgbm_library_path':lgb.__file__},
        'data_sha256':digest(args.data), 'manifest_sha256':digest(args.manifest), 'runner_sha256':digest(__file__), 'engine_sha256':digest(HERE/'common_daily_replay.py'),
        'splits':{n:{'samples':int(m.sum()),'first_origin':str(data['decision_time'][m][0]),'last_label_endpoint':str(data['target_end'][m][-1])} for n,m in [('train',train),('valid',valid),('test',test)]},
        'constraints':{'long_only':True,'stock_cap':CAP,'cash':True,'fee_each_side':FEE,'same_daily_proxy_accounting':True},
        'scaler':'Fit training observations only; StandardScaler, clip8; frozen in validation/test',
        'selection':'Validation Sharpe, return, negativeMDD, negativeturnover lexicographic; two failed scheduled checks trigger early stop; no test selection or seed winner.',
        'models':{'ridge':{'alphas':[100.,1000.],'seed_runs':1,'deterministic':True},
                  'lightgbm':{'configs':[{'num_leaves':7,'reg_lambda':100.},{'num_leaves':15,'reg_lambda':1000.}], 'n_estimators':160,'learning_rate':.03,'min_child_samples':200,'reg_alpha':.1,'subsample':.8,'subsample_freq':1,'colsample_bytree':.8,'n_jobs':4,'device_type':'cpu'},
                  'dppp_adaptation':{'hidden':[32,16],'activation':'Tanh','cash_head':True,'stock_id':False,'gamma':GAMMA,'cost_penalties':[FEE,0.],'optimizer':'AdamW lr.001 weight_decay.001','gradient_clip':1.,'paper_reproduction':False}},
        'control_allocator':'Predeclared capped-softmax stock forecast / train-only return scale, cash score0. Same accounting, different objective from directallocation MLP; no current candidate checkpoint.',
        'initialization':'Fresh per-seed only; no source model/checkpoint load.',
        'effective_budget':'600seconds TOTAL includes MPS smoke,6MLPfits,CPUcontrols and evaluation; not prior60minute phase proposals',
        'surrogate_approximation':'Drift uses previous target holdings, not previous post-fee holdings; priorfee effects on cash/equity are ignored. Exact engine determines reported netperformance.'}
    if args.check_only:
        print(json.dumps(prereg, ensure_ascii=False))
        return
    if not torch.backends.mps.is_available():
        raise RuntimeError('Actual MPS unavailable. No silent CPU training fallback; root must resolve.')
    device = torch.device('mps')
    run.mkdir(parents=True)
    atomic_json(run/'preregister.json',prereg)
    start = time.monotonic()
    deadline = start + args.max_seconds
    completed = []
    progress(actual_training_started=False,status='MODEL_MPS_SMOKE',device='mps',current_model=None,seed=None,epoch=0,max_epochs=args.max_epochs,train_loss=None,validation_loss=None,run_id=args.run_id)

    def check_budget():
        if time.monotonic() >= deadline:
            raise TimeoutError('Finite600second maximum training budget reached.')

    scaler = StandardScaler().fit(data['X'][train].reshape(-1,data['X'].shape[-1]))
    x = np.clip(scaler.transform(data['X'].reshape(-1,data['X'].shape[-1])).reshape(data['X'].shape), -8.,8.).astype('float32')
    y = data['returns'].astype('float32')
    target_scale = max(float(np.std(y[train])),1e-5)
    joblib.dump({'scaler':scaler,'clip':8.,'target_scale':target_scale,'fit_label_end':str(data['target_end'][train][-1])},run/'train_only_scaler.joblib')

    def cap_softmax(scores):
        w = torch.softmax(scores,dim=-1)
        stocks = torch.clamp(w[...,:30],max=CAP)
        return torch.cat([stocks,(1-stocks.sum(-1,keepdim=True)).clamp(min=0)],dim=-1)

    def numpy_control_weights(mu):
        scores=np.concatenate([mu/target_scale,np.zeros((len(mu),1))],axis=1)
        scores-=scores.max(axis=1,keepdims=True)
        w=np.exp(scores);w/=w.sum(axis=1,keepdims=True)
        s=np.minimum(w[:,:30],CAP)
        return np.c_[s,1-s.sum(axis=1)]

    class DirectPortfolio(torch.nn.Module):
        def __init__(self, features):
            super().__init__()
            self.stock=torch.nn.Sequential(torch.nn.Linear(features,32),torch.nn.Tanh(),torch.nn.Linear(32,16),torch.nn.Tanh(),torch.nn.Linear(16,1))
            self.cash=torch.nn.Sequential(torch.nn.Linear(features,16),torch.nn.Tanh(),torch.nn.Linear(16,1))
            # Near equal-stock/cash initial weights; avoid initially saturated cap.
            torch.nn.init.zeros_(self.stock[-1].weight);torch.nn.init.zeros_(self.stock[-1].bias)
            torch.nn.init.zeros_(self.cash[-1].weight);torch.nn.init.zeros_(self.cash[-1].bias)
        def forward(self,z):
            scores=torch.cat([self.stock(z).squeeze(-1),self.cash(z.mean(dim=1))],dim=-1)
            return cap_softmax(scores)

    tx = torch.from_numpy(x[train]).to(device)
    ty = torch.from_numpy(y[train]).to(device)
    px = torch.tensor(data['current_open'][train], dtype=torch.float32,device=device)

    def objective(weights, penalty):
        # Drift previous target positions with CURRENT execution quote ratios.
        # This includes retained-row gaps; no unobserved price creates execution.
        past=torch.cat([torch.zeros_like(weights[:1,:30]),weights[:-1,:30]],dim=0)
        cash=torch.cat([torch.ones_like(weights[:1,30:]),weights[:-1,30:]],dim=0)
        rel=torch.ones_like(px)
        rel[1:]=px[1:]/px[:-1]
        marked=past*rel
        nav=(cash+marked.sum(-1,keepdim=True)).clamp(min=1e-6)
        before=marked/nav
        turnover=(weights[:,:30]-before).abs().sum(-1)
        net=(weights[:,:30]*ty).sum(-1)-penalty*turnover
        utility=net.mean()-.5*GAMMA*net.var(unbiased=False)
        # Scalar scaling only for stable gradient magnitude, not utility change.
        return -utility*10000.,net,turnover

    # Actual model kernel smoke before meaningful fit, CPU vs MPS inference.
    torch.manual_seed(SEEDS[0])
    smoke_cpu=DirectPortfolio(x.shape[-1])
    smoke=DirectPortfolio(x.shape[-1]).to(device)
    smoke.load_state_dict(smoke_cpu.state_dict())
    with torch.no_grad():
        out_cpu=smoke_cpu(torch.from_numpy(x[train][:8])).numpy()
        out_mps=smoke(tx[:8]).cpu().numpy()
    if not np.allclose(out_cpu,out_mps,atol=2e-5,rtol=2e-5):
        raise RuntimeError('CPU/MPS model inference mismatch.')
    cpu_loss=-(smoke_cpu(torch.from_numpy(x[train][:8]))[:,:30]*torch.from_numpy(y[train][:8])).mean();cpu_loss.backward()
    tiny=smoke(tx[:8]);smoke_loss=-(tiny[:,:30]*ty[:8]).mean();smoke_loss.backward();torch.mps.synchronize()
    if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in smoke.parameters()):
        raise RuntimeError('MPS model gradient nonfinite.')
    gradient_delta=0.
    for cname,cparam in smoke_cpu.named_parameters():
        if '.4.' not in cname and not cname.startswith('cash.2.'):
            continue
        mparam=dict(smoke.named_parameters())[cname]
        if cparam.grad is None or mparam.grad is None:raise RuntimeError('Missing lastlayer gradients: '+cname)
        cg=cparam.grad.detach().numpy();mg=mparam.grad.detach().cpu().numpy()
        gradient_delta=max(gradient_delta,float(abs(cg-mg).max()))
        if not np.allclose(cg,mg,atol=2e-6,rtol=2e-4):raise RuntimeError('CPU/MPS lastlayer gradient mismatch: '+cname)
    atomic_json(run/'mps-smoke.json',{'time':utc(),'device':'mps','forward_backward':'PASS','max_cpu_mps_delta':float(abs(out_cpu-out_mps).max()),'max_last_layer_gradient_delta':gradient_delta,'source_fit':False})
    del smoke,smoke_cpu
    progress(actual_training_started=False,status='PREPARING_TRAINING',device='mps',current_model='dppp_adaptation',seed=SEEDS[0],epoch=0,train_loss=None,validation_loss=None)

    def sanitize(targets):
        stocks=np.asarray(targets,dtype='float64')[:,:30]
        if not np.isfinite(stocks).all() or (stocks < -1e-7).any():
            raise ValueError('Nonfinite/negative targetweights.')
        stocks=np.minimum(np.maximum(stocks,0.),CAP)
        totals=stocks.sum(axis=1,keepdims=True)
        stocks/=np.maximum(totals,1.)
        return np.c_[stocks,1.-stocks.sum(axis=1)]

    def evaluate(targets, mask):
        targets=sanitize(targets)
        # Independent validator engine owns share/cash/fill and metrics.
        return engine.replay(targets[:,:30], data, mask, cost=FEE)

    def get_metrics(result):
        return result['metrics']

    def save_result(name, targets, metadata):
        # This is the ONE final2025 evaluation of this frozen model.
        check_budget()
        targets=sanitize(targets)
        folder=run/name;folder.mkdir(exist_ok=True)
        val=evaluate(targets,valid)
        final=evaluate(targets,test)
        atomic_json(folder/'validation.json',val)
        atomic_json(folder/'metrics_input.json',{'metadata':metadata,'warning':WARNING,'test':final})
        atomic_json(folder/'ledger.json',final.get('ledger',[]))
        atomic_json(folder/'trace.json',final.get('trace',final.get('ledger',[])[:3]))
        np.save(folder/'targets.npy',targets)
        record={'model':name,'metadata':metadata,'validation':get_metrics(val),'test':get_metrics(final),'test_evaluations':1,'warning':WARNING}
        completed.append(record)
        atomic_json(run/'results.partial.json',{'status':'RUNNING','results':completed,'warning':WARNING})
        return folder

    try:
        for penalty in (FEE,0.):
            for seed in SEEDS:
                check_budget();torch.manual_seed(seed)
                name=f'dppp_penalty{penalty:g}_seed{seed}'
                model=DirectPortfolio(x.shape[-1]).to(device)
                opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
                best=None;best_state=None;history=[];failures=0
                for epoch in range(1,args.max_epochs+1):
                    check_budget();model.train();w=model(tx);loss,net,to=objective(w,penalty)
                    if not torch.isfinite(loss):raise RuntimeError('Nonfinite train loss.')
                    opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
                    torch.mps.synchronize();train_loss=float(loss.detach().cpu())
                    progress(actual_training_started=True,status='TRAINING',device='mps',current_model=name,seed=seed,epoch=epoch,max_epochs=args.max_epochs,train_loss=train_loss,validation_loss=None)
                    if epoch in CHECK_EPOCHS or epoch==args.max_epochs:
                        model.eval()
                        with torch.no_grad():vtargets=model(torch.from_numpy(x[valid]).to(device)).detach().cpu().numpy().astype('float64')
                        targets=np.zeros((len(x),31));targets[:,-1]=1.;targets[valid]=vtargets
                        val=evaluate(targets,valid);score=rank_objective(get_metrics(val))
                        validation_loss=-float(get_metrics(val)['sharpe_ratio']) if get_metrics(val).get('sharpe_ratio') is not None else None
                        history.append({'epoch':epoch,'train_loss':train_loss,'validation_loss_negative_proxy_sharpe':validation_loss,'validation_metrics':get_metrics(val),'time':utc()})
                        progress(validation_loss=validation_loss)
                        if best is None or score>best:
                            best=score;best_epoch=epoch;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};failures=0
                        else:failures+=1
                        if failures>=2:break
                if best_state is None:raise RuntimeError('No validation-selected checkpoint.')
                model.load_state_dict(best_state);model.eval()
                with torch.no_grad():targets=model(torch.from_numpy(x).to(device)).detach().cpu().numpy().astype('float64')
                with torch.no_grad():
                    surrogate_loss,surrogate_net,surrogate_turnover=objective(model(tx),penalty)
                    surrogate_net=surrogate_net.detach().cpu().numpy().astype('float64')
                exact_train=evaluate(targets,train)
                by_session={row['session']:row['nav_after_period']/row['nav_before']-1 for row in exact_train['ledger']}
                sessions=data['decision_time'][train].astype(str)
                diffs=np.array([float(surrogate_net[k])-by_session[t[:10]] for k,t in enumerate(sessions)])
                surrogate_report={'comparison_period':'training retained native sessions only','penalty':penalty,'prior_fee_correction':False,'exact_eval_fee':FEE,'max_abs_return_difference':float(abs(diffs).max()),'mean_abs_return_difference':float(abs(diffs).mean()),'mean_surrogate_minus_exact_return':float(diffs.mean()),'interpretation':'Includes currentfee approximation and ignored pastfee cash/holdings; penalty0 intentionally gross-trained while exact always fee.001. Gaps use currentexecutionprice drift; exact holds on missing origins.'}
                folder=save_result(name,targets,{'family':'DPPP-inspired adaptation','seed':seed,'penalty':penalty,'epochs_completed':epoch,'selected_epoch':best_epoch,'device':'mps','paper_reproduction':False})
                torch.save({'state_dict':best_state,'features':x.shape[-1],'selected_epoch':best_epoch,'seed':seed,'penalty':penalty,'fit_through':str(data['target_end'][train][-1]),'validation_through':str(data['target_end'][valid][-1]),'paper_reproduction':False},folder/'model.pt')
                atomic_json(folder/'history.json',history)
                atomic_json(folder/'surrogate_discrepancy.json',surrogate_report)
                del model,opt
        # Controls share official features/accounting and fixed targetscale,
        # but their prediction objective/allocator differ from directMLP.
        flat=x[train].reshape(-1,x.shape[-1]);truth=y[train].reshape(-1)/target_scale
        ridge_options=[]
        for alpha in (100.,1000.):
            check_budget();progress(current_model='ridge',device='cpu',seed=None,epoch=None,train_loss=None,validation_loss=None,status='CPU_CONTROL_FIT')
            m=Ridge(alpha=alpha,solver='cholesky').fit(flat,truth)
            mu=m.predict(x[valid].reshape(-1,x.shape[-1])).reshape(int(valid.sum()),30)*target_scale
            targets=np.zeros((len(x),31));targets[:,-1]=1.;targets[valid]=numpy_control_weights(mu);val=evaluate(targets,valid)
            ridge_options.append((rank_objective(get_metrics(val)),alpha,m,get_metrics(val)))
        best=max(ridge_options,key=lambda item:item[0]);mu=best[2].predict(x.reshape(-1,x.shape[-1])).reshape(len(x),30)*target_scale
        folder=save_result('ridge',numpy_control_weights(mu),{'family':'Ridge','alpha':best[1],'deterministic':True,'independent_seed_runs':1,'device':'cpu'})
        joblib.dump(best[2],folder/'model.joblib')
        atomic_json(folder/'validation_grid.json',[{'alpha':item[1],'metrics':item[3]} for item in ridge_options])
        lgbm_seed_targets=[]
        for seed in SEEDS:
            options=[]
            for leaves,lam in ((7,100.),(15,1000.)):
                check_budget();progress(current_model='shallow_lgbm',device='cpu',seed=seed,epoch=None,train_loss=None,validation_loss=None,status='CPU_CONTROL_FIT')
                m=lgb.LGBMRegressor(num_leaves=leaves,reg_lambda=lam,n_estimators=160,learning_rate=.03,min_child_samples=200,reg_alpha=.1,subsample=.8,subsample_freq=1,colsample_bytree=.8,n_jobs=4,device_type='cpu',random_state=seed,verbosity=-1)
                m.fit(flat,truth)
                mu=m.predict(x[valid].reshape(-1,x.shape[-1])).reshape(int(valid.sum()),30)*target_scale
                targets=np.zeros((len(x),31));targets[:,-1]=1.;targets[valid]=numpy_control_weights(mu);val=evaluate(targets,valid)
                options.append((rank_objective(get_metrics(val)),leaves,lam,m,get_metrics(val)))
            best=max(options,key=lambda item:item[0]);name=f'shallow_lgbm_seed{seed}'
            mu=best[3].predict(x.reshape(-1,x.shape[-1])).reshape(len(x),30)*target_scale
            chosen_targets=numpy_control_weights(mu)
            folder=save_result(name,chosen_targets,{'family':'LightGBM','seed':seed,'num_leaves':best[1],'reg_lambda':best[2],'device':'cpu'})
            joblib.dump(best[3],folder/'model.joblib')
            atomic_json(folder/'validation_grid.json',[{'num_leaves':i[1],'reg_lambda':i[2],'metrics':i[4]} for i in options])
            lgbm_seed_targets.append(chosen_targets)
        for family in ('dppp_penalty0.001','dppp_penalty0'):
            targets=np.mean([np.load(run/f'{family}_seed{s}'/'targets.npy') for s in SEEDS],axis=0)
            save_result(f'{family}_ensemble',targets,{'family':family,'seeds':list(SEEDS),'ensemble':'equalweight_all3_no_testseed_selection'})
        save_result('shallow_lgbm_ensemble',np.mean(lgbm_seed_targets,axis=0),{'family':'LightGBM','seeds':list(SEEDS),'ensemble':'equalweight_all3_no_testseed_selection'})
        targets=np.zeros((len(x),31));targets[:,-1]=1
        save_result('cash',targets,{'family':'cash','learned':False})
        targets=np.full((len(x),31),1/31.)
        save_result('equal31',targets,{'family':'equal30stocks_plus_cash','learned':False})
        status='COMPLETED'
    except TimeoutError as e:
        status='TIMEOUT_PARTIAL';atomic_json(run/'timeout.json',{'time':utc(),'error':str(e),'no_test_selection':True})
    finally:
        if digest(manifest['raw_path']) != RAW_SHA:raise RuntimeError('Officialraw changed duringrun.')
        for path in (args.data,args.manifest,HERE/'common_daily_replay.py'):
            key={args.data:'data_sha256',args.manifest:'manifest_sha256',HERE/'common_daily_replay.py':'engine_sha256'}[path]
            if digest(path)!=prereg[key]:raise RuntimeError('Read-only input changed during run: '+str(path))
    result={'status':status,'updated_at':utc(),'actual_training_started':True,'device':'mps','run_id':args.run_id,'elapsed_seconds':time.monotonic()-start,'paid_api_krw':0,'warning':WARNING,'results':completed,'preregister':prereg,'selection_used_test':False,'limitations':['Daily proxy, not official score','Previouslyinspected2025','Historical timing/adjustment semantics assumed in builder','Differentiated turnover is surrogate; previous post-fee holdings ignored, so priorfees modify drift/cash unlike exactengine; reported evaluation uses exactfees','Control prediction objective differs directMLP']}
    atomic_json(run/'results.json',result);atomic_json(HERE/'results.json',result)
    progress(actual_training_started=True,status=status,device='mps',current_model=None,seed=None,epoch=None,train_loss=None,validation_loss=None,run_id=args.run_id)
    print(json.dumps({'status':status,'results':str(run/'results.json'),'completed_models':len(completed)},ensure_ascii=False))


if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        progress(status='ERROR',error=str(exc))
        traceback.print_exc()
        sys.exit(1)
