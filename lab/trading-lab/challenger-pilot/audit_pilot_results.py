"""Independent, read-only verification of the frozen daily diagnostic outputs.

No training, common replay import, API call, or source/output-model mutation.
"""
from pathlib import Path
import hashlib, json, math, statistics, sys, os
from datetime import datetime, timezone
import numpy as np
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/trading-pilot-audit-mpl')

HERE=Path(__file__).resolve().parent
RUN=HERE/'runs'/'official_raw_mps_pilot_v1'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def score(m):return (m['sharpe_ratio'],m['cumulative_return'],-m['maximum_drawdown'],-m['turnover'])
def metrics(value):
    rows=value['periods'];r=[p['nav_after_period']/p['nav_before']-1 for p in rows]
    sd=statistics.stdev(r) if len(r)>1 else 0.;peak=value['initial_nav'];dd=0.
    for m in value['valuation_points']:
        peak=max(peak,m['nav']);dd=max(dd,1-m['nav']/peak)
    return dict(cumulative_return=value['valuation_points'][-1]['nav']/value['initial_nav']-1,
        sharpe_ratio=math.sqrt(252)*statistics.mean(r)/sd if sd else 0.,maximum_drawdown=dd,
        turnover=statistics.mean(p['traded_notional']/p['nav_before'] for p in rows))

def main():
    result=read(RUN/'results.json');prereg=read(RUN/'preregister.json');manifest=read(HERE/'data-manifest.json')
    data={k:v for k,v in np.load(HERE/'data.npz',allow_pickle=False).items()}
    model_folders=[RUN/r['model'] for r in result['results']]
    tracked=[p for f in model_folders for p in f.iterdir() if p.is_file()]+[RUN/'preregister.json',RUN/'results.json',RUN/'mps-smoke.json',RUN/'train_only_scaler.joblib',HERE/'data.npz',HERE/'data-manifest.json',HERE/'common_daily_replay.py',HERE/'train_challenger.py']
    hashes_before={str(p.relative_to(HERE)):sha(p) for p in tracked}
    for filename,key in [('data.npz','data_sha256'),('data-manifest.json','manifest_sha256'),('common_daily_replay.py','engine_sha256'),('train_challenger.py','runner_sha256')]:
        assert sha(HERE/filename)==prereg[key],filename
    assert sha(Path(manifest['raw_path']))==manifest['raw_sha256']==manifest['expected_raw_sha256']
    assert result['paid_api_krw']==0 and result['status']=='COMPLETED' and result['elapsed_seconds']<=prereg['max_seconds']
    assert result['selection_used_test'] is False
    assert len(result['results'])==15
    assert np.all(data['source_end'].astype(str)<data['decision_time'].astype(str))
    for split,limit in [('train','2024'),('valid','2025'),('test','2026')]:
        assert np.all(data['target_end'][data[split]].astype(str)<limit)
    # Read weights fitted by the runner, but reconstruct shares and cash
    # from stored ledger quotes without using its common replay module.
    max_metric=max_cash=max_fee=max_nav=max_weight=0.;models=[];total_periods=0
    cashflows=0;testsources=set();max_ensemble_difference=0.
    for record in result['results']:
        name=record['model'];folder=RUN/name;stored=read(folder/'metrics_input.json')['test'];validation=read(folder/'validation.json')
        target=np.load(folder/'targets.npy',allow_pickle=False)
        assert target.shape==(len(data['X']),31) and np.isfinite(target).all()
        assert (target[:,:30]>=0).all() and (target[:,:30]<=.3+1e-12).all() and np.allclose(target.sum(1),1,atol=1e-12)
        assert read(folder/'ledger.json')==stored['ledger'] and read(folder/'trace.json')==stored['trace']
        for split,value in [('test',stored),('valid',validation)]:
            metric=metrics(value)
            for key,v in metric.items():
                error=abs(v-value['metrics'][key]);max_metric=max(max_metric,error);assert error<1e-10
                assert abs(v-record['test' if split=='test' else 'validation'][key])<1e-10
            q=np.zeros(30);cash=1e6;mask=data['test' if split=='test' else 'valid'];origin={int(ci):w for ci,w in zip(data['calendar_index'][mask],target[mask,:30])}
            for row in value['ledger']:
                j=int(np.flatnonzero(data['calendar_dates']==row['session'])[0]);px=data['calendar_open'][j];npx=data['calendar_open'][j+1]
                assert np.isfinite(px).all() and np.isfinite(npx).all() and row['execution_stale_assets']==[] and row['endpoint_stale_assets']==[]
                before=cash+float(q@px);newq=np.array(row['shares']);gross=float(np.abs((newq-q)*px).sum())
                fee=.001*gross;newcash=cash-float((newq-q)@px)-fee;nav=newcash+float(newq@npx)
                max_cash=max(max_cash,abs(newcash-row['cash']));max_fee=max(max_fee,abs(fee-row['fee']));max_nav=max(max_nav,abs(nav-row['nav_after_period']),abs(before-row['nav_before']))
                assert abs(newcash-row['cash'])<1e-7 and abs(fee-row['fee'])<1e-7 and abs(nav-row['nav_after_period'])<1e-7 and abs(before-row['nav_before'])<1e-7
                assert abs(gross-row['traded_notional'])<1e-7
                if row['action']=='TRADE':
                    assert j in origin
                    expected=origin[j];post=before-fee;realized=newq*px/post
                    max_weight=max(max_weight,float(np.abs(realized-expected).max()))
                    assert np.allclose(realized,expected,atol=1e-12)
                    assert abs(post+fee-before)<1e-7
                else:assert np.array_equal(q,newq) and gross==0
                close_nav=newcash+float(newq@data['calendar_last_close'][j])
                marks=[m for m in value['valuation_points'] if m['kind']=='last_observed_close_proxy' and m['as_of']==str(data['calendar_last_close_time'][j])]
                assert len(marks)==1 and abs(marks[0]['nav']-close_nav)<1e-7
                q,cash=newq,newcash;cashflows+=1
            assert value['stale_valuation_periods']==0
        assert record['test_evaluations']==1
        if 'dppp_' in name and 'ensemble' not in name:
            hist=read(folder/'history.json');best=max(hist,key=lambda h:score(h['validation_metrics']))
            assert record['metadata']['selected_epoch']==best['epoch']
            assert record['metadata']['epochs_completed']<=40
            assert all(h['epoch'] in prereg['validation_check_epochs'] for h in hist)
            assert hist[-1]['time']<result['updated_at']
        if name=='ridge' or name.startswith('shallow_lgbm_seed'):
            grid=read(folder/'validation_grid.json');best=max(grid,key=lambda g:score(g['metrics']))
            for key in ('alpha','num_leaves','reg_lambda'):
                if key in best:assert record['metadata'][key]==best[key]
        if name.endswith('_ensemble'):
            base=name.removesuffix('_ensemble');members=[np.load(RUN/f'{base}_seed{s}'/'targets.npy',allow_pickle=False) for s in prereg['seeds']]
            delta=float(np.abs(np.mean(members,axis=0)-target).max());max_ensemble_difference=max(max_ensemble_difference,delta);assert delta<1e-12
        total_periods+=len(stored['ledger']);models.append({'model':name,'test':stored['metrics'],'total_test_fees':stored['total_fees'],'completed_test_periods':stored['completed_periods'],'selected_epoch':record['metadata'].get('selected_epoch'),'epochs_completed':record['metadata'].get('epochs_completed'),'seed':record['metadata'].get('seed'),'selection_check':'validation_history_or_grid_MATCH' if name!='cash' and name!='equal31' and not name.endswith('_ensemble') else 'fixed_control_or_equal_all3_ensemble'})
    # Independently verify scaler is fitted on training observations only.
    import joblib, torch
    bundle=joblib.load(RUN/'train_only_scaler.joblib');scaler=bundle['scaler'];train=data['train'];flat=data['X'][train].reshape(-1,18)
    mean_error=float(np.abs(scaler.mean_-flat.astype(float).mean(0)).max());var_error=float(np.abs(scaler.var_-flat.astype(float).var(0)).max())
    assert mean_error<1e-12 and var_error<1e-10
    assert int(scaler.n_samples_seen_)==int(train.sum())*30
    assert abs(bundle['target_scale']-float(np.std(data['returns'].astype('float32')[train])))<1e-12
    # CPU inference of the saved six neural models: no fit or GPU operation.
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__();self.stock=torch.nn.Sequential(torch.nn.Linear(18,32),torch.nn.Tanh(),torch.nn.Linear(32,16),torch.nn.Tanh(),torch.nn.Linear(16,1));self.cash=torch.nn.Sequential(torch.nn.Linear(18,16),torch.nn.Tanh(),torch.nn.Linear(16,1))
        def forward(self,z):
            w=torch.softmax(torch.cat([self.stock(z).squeeze(-1),self.cash(z.mean(1))],dim=-1),dim=-1);s=w[:,:30].clamp(max=.3);return torch.cat([s,(1-s.sum(-1,keepdim=True)).clamp(min=0)],dim=-1)
    x=np.clip(scaler.transform(data['X'].reshape(-1,18)).reshape(data['X'].shape),-8,8).astype('float32');cpu_delta=0.;surrogate=[];surrogate_report_error=0.;control_prediction_delta=0.
    for model in models:
        folder=RUN/model['model']
        if not (folder/'model.pt').exists():continue
        payload=torch.load(folder/'model.pt',map_location='cpu',weights_only=True);m=Model();m.load_state_dict(payload['state_dict']);m.eval()
        with torch.no_grad():allweights=m(torch.from_numpy(x));p=allweights.numpy().astype(float)
        p[:,:30]=np.clip(p[:,:30],0,.3);p[:,:30]/=np.maximum(1.,p[:,:30].sum(1))[:,None];p[:,30]=1-p[:,:30].sum(1)
        saved=np.load(folder/'targets.npy',allow_pickle=False);delta=float(np.abs(p-saved).max());cpu_delta=max(cpu_delta,delta);assert delta<2e-5
        assert payload['selected_epoch']==model['selected_epoch'] and payload['fit_through']==str(data['target_end'][train][-1])
        # Reconstruct train native-calendar holdings separately, including
        # dropped feature/label sessions and explicit stale NAV marks.
        indices=np.flatnonzero(train);mapping={int(data['calendar_index'][i]):saved[i,:30] for i in indices};q=np.zeros(30);cash=1e6;last=np.full(30,np.nan);exact={}
        first,lastj=min(mapping),max(mapping)
        for j in range(first):
            for quotes in (data['calendar_open'][j],data['calendar_last_close'][j]):
                ok=np.isfinite(quotes)&(quotes>0);last[ok]=quotes[ok]
        for j in range(first,lastj+1):
            raw=data['calendar_open'][j];ok=np.isfinite(raw)&(raw>0);last[ok]=raw[ok];px=last.copy();before=cash+float(q@px)
            if j in mapping and ok.all():
                w=mapping[j];lo,hi=0.,before
                for _ in range(80):
                    post=(lo+hi)/2;f=post+.001*np.abs(w*post-q*px).sum()-before
                    if f>0:hi=post
                    else:lo=post
                nq=w*((lo+hi)/2)/px;gross=float(np.abs((nq-q)*px).sum());cash-=float((nq-q)@px)+.001*gross;q=nq
            for raw in (data['calendar_last_close'][j],data['calendar_open'][j+1]):
                ok=np.isfinite(raw)&(raw>0);last[ok]=raw[ok]
            exact[str(data['calendar_dates'][j])]=(cash+float(q@last))/before-1
        w=allweights[torch.from_numpy(train)];prices=torch.from_numpy(data['current_open'][train].astype('float32'))
        prev=torch.cat([torch.zeros_like(w[:1,:30]),w[:-1,:30]]);pcash=torch.cat([torch.ones_like(w[:1,30:]),w[:-1,30:]])
        rel=torch.ones_like(prices);rel[1:]=prices[1:]/prices[:-1];marked=prev*rel;preweight=marked/(pcash+marked.sum(-1,keepdim=True)).clamp(min=1e-6)
        turn=(w[:,:30]-preweight).abs().sum(-1);net=(w[:,:30]*torch.from_numpy(data['returns'][train].astype('float32'))).sum(-1)-payload['penalty']*turn
        diff=net.numpy().astype(float)-np.array([exact[str(data['dates'][i])] for i in indices])
        independent={'max_abs_return_difference':float(abs(diff).max()),'mean_abs_return_difference':float(abs(diff).mean()),'mean_surrogate_minus_exact_return':float(diff.mean())}
        sr=read(folder/'surrogate_discrepancy.json');delta=max(abs(independent[k]-sr[k]) for k in independent);surrogate_report_error=max(surrogate_report_error,delta);assert delta<2e-7
        surrogate.append({'model':model['model'],**sr,'independent_cpu_recomputed':independent,'max_difference_vs_saved_report':delta})
    # Control checkpoint predictions reproduce saved target allocations too.
    lgb_directory=str(Path(prereg['libraries']['lightgbm_library_path']).parent.parent)
    if lgb_directory not in sys.path:sys.path.insert(0,lgb_directory)
    for model in models:
        folder=RUN/model['model']
        if not (folder/'model.joblib').exists():continue
        fitted=joblib.load(folder/'model.joblib');mu=fitted.predict(x.reshape(-1,18)).reshape(len(x),30)
        # Preserve the runner's finite-precision scale multiply/divide,
        # because Ridge predicts float32, despite algebraic cancellation.
        mu=mu*bundle['target_scale'];scores=np.c_[mu/bundle['target_scale'],np.zeros(len(mu))];scores-=scores.max(1,keepdims=True);ww=np.exp(scores);ww/=ww.sum(1,keepdims=True)
        s=np.clip(ww[:,:30],0,.3);s/=np.maximum(1.,s.sum(1))[:,None];p=np.c_[s,1-s.sum(1)]
        delta=float(abs(p-np.load(folder/'targets.npy',allow_pickle=False)).max());control_prediction_delta=max(control_prediction_delta,delta);assert delta<1e-12
    smoke=read(RUN/'mps-smoke.json');assert smoke['device']=='mps' and smoke['forward_backward']=='PASS' and smoke['max_cpu_mps_delta']<2e-5 and smoke['max_last_layer_gradient_delta']<2e-6
    hashes_after={str(p.relative_to(HERE)):sha(p) for p in tracked};assert hashes_before==hashes_after
    equal=next(m['test'] for m in models if m['model']=='equal31');cost=next(m['test'] for m in models if m['model']=='dppp_penalty0.001_ensemble')
    out={'status':'PASS','classification':'independent_saved_daily_proxy_audit_not_new_experiment','checked_at':datetime.now(timezone.utc).isoformat(),'run_id':result['run_id'],'models_checked':len(models),'test_periods_checked':total_periods,'validation_plus_test_cashflow_periods_checked':cashflows,'max_metric_error':max_metric,'max_cashflow_error_usd':max_cash,'max_fee_error_usd':max_fee,'max_nav_error_usd':max_nav,'max_realized_target_weight_error':max_weight,'max_ensemble_target_difference':max_ensemble_difference,'max_saved_neural_cpu_inference_difference':cpu_delta,'max_control_checkpoint_target_difference':control_prediction_delta,'max_training_surrogate_report_difference':surrogate_report_error,'train_only_scaler_mean_error':mean_error,'train_only_scaler_variance_error':var_error,'actual_mps_smoke':smoke,'elapsed_seconds':result['elapsed_seconds'],'paid_api_krw':0,'frozen_file_count':len(tracked),'hashes_unchanged':True,'input_hashes_match_preregistration':True,'selection_used_test':False,'selection_audit_basis':'Source control flow + each epoch/config validation-grid maximum + equal all3 seed mean; not an external sandbox information-flow proof. Each final recipe has one recorded test evaluation.','models':models,'surrogate_discrepancy':surrogate,'equal31_vs_cost_ensemble':{'equal31':equal,'cost_ensemble':cost,'ensemble_minus_equal31':{k:cost[k]-equal[k] for k in equal},'interpretation':'Cost ensemble has lower return and Sharpe, higher turnover, lower MDD. Neither Pareto-dominates the other. Learned models did not beat equal31 return.'},'limitations':['2025 already inspected: chronological OOS diagnostic, not fresh unseen holdout.','Daily proxy sqrt252/execution timing differs official7-round competition; do not compare with original6.02% result.','MPS execution evidence is contemporaneous smoke/outputs plus independent CPU saved-model inference; independent auditor did not repeat GPUtraining.','Bar label/adjustment/historical publication availability remain assumptions; no mixed TwelveData input.','No original candidate replacement or official submission.']}
    (HERE/'pilot-independent-audit.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:out[k] for k in ('status','models_checked','test_periods_checked','max_metric_error','max_cashflow_error_usd','max_nav_error_usd','max_saved_neural_cpu_inference_difference','hashes_unchanged')},ensure_ascii=False))
if __name__=='__main__':main()
