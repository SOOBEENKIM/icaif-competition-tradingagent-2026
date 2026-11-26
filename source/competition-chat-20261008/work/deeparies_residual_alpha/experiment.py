"""DeepAries-derived iTransformer + stock attention learns residual rank alpha.
Chronological 2023 calibration of alpha magnitude, then 2021-2023 final refit.
Learned training-period mean prior + daily residual forecast, cost-aware weights.
All 2024 variants are development, no 2025 or 2026 evaluation in this script.
"""
import importlib.util
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.covariance import LedoitWolf

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
OUT=ROOT/'outputs/DeepAries_잔차알파_개선실험'
s=importlib.util.spec_from_file_location('optimizer',ROOT/'work/deeparies_cost_aware_optimizer/experiment.py')
m=importlib.util.module_from_spec(s);s.loader.exec_module(m);m.old.HERE=HERE
dev=m.old.dev;base=m.base
HORIZON=20
EPOCHS=32
SEEDS=(20261008,20261009)
RISKS=(1.,3.)


class RankModel(torch.nn.Module):
    def __init__(self):
        super().__init__();self.encoder=dev.Policy()
        self.metadata=torch.nn.Sequential(torch.nn.Linear(38,128),torch.nn.Tanh())
        self.stock_attention=torch.nn.MultiheadAttention(128,4,batch_first=True)
        self.norm=torch.nn.LayerNorm(128)
        self.head=torch.nn.Sequential(torch.nn.Linear(128,64),torch.nn.GELU(),torch.nn.Linear(64,1))
    def forward(self,x,metadata):
        encoded=self.encoder.encode(x)[:,:30]+self.metadata(metadata)
        attended,_=self.stock_attention(encoded,encoded,encoded,need_weights=False)
        score=self.head(self.norm(encoded+attended)).squeeze(-1)
        return score-score.mean(1,keepdim=True)


def metadata(data):
    c=data['daily']['close'];n=len(c)
    result=np.zeros((n,30,38),dtype='float32');result[:,:,:30]=np.eye(30)
    daily=np.diff(np.log(c),axis=0,prepend=np.log(c[:1]))
    for t in range(1,n):
        for j,h in enumerate((5,20,60)):
            mom=np.log(c[t-1]/c[max(0,t-1-h)])
            result[t,:,30+j]=np.clip(mom,-1,1)
            result[t,:,33+j]=np.clip(mom-mom.mean(),-1,1)
        result[t,:,36]=daily[max(0,t-20):t].std(0)*np.sqrt(20)
        result[t,:,37]=c[t-1]/c[max(0,t-60):t].max(0)-1
    assert np.isfinite(result).all()
    return torch.from_numpy(result)


def prior(data,indices):
    c=data['daily']['close'];r=np.log(c[indices]/c[indices-1])
    return np.expm1(r.mean(0)*HORIZON),LedoitWolf().fit(r).covariance_*HORIZON


def target(data,indices,mean):
    c=data['daily']['close'];dates=data['daily']['dates']
    assert (dates[indices+HORIZON-1]<'2024-01-01').all()
    y=c[indices+HORIZON-1]/c[indices-1]-1
    excess=y-y.mean(1,keepdims=True)
    return excess-(mean-mean.mean())[None]


def fit(data,meta,indices,mean,seed,stage):
    torch.manual_seed(seed);np.random.seed(seed)
    model=RankModel();opt=torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=1e-3)
    truth=target(data,indices,mean)
    scale=max(.005,float(np.median(truth.std(1))))
    x=torch.from_numpy(data['daily']['X'][indices]);y=torch.from_numpy((truth/scale).astype('float32'));f=meta[indices]
    path=HERE/'fits'/f'{stage}_seed_{seed}';path.mkdir(parents=True,exist_ok=False)
    history=[];started=time.time()
    for epoch in range(EPOCHS):
        model.train();losses=[];ics=[]
        for b in torch.randperm(len(indices)).split(64):
            prediction=model(x[b],f[b])
            p=prediction-prediction.mean(1,keepdim=True);t=y[b]-y[b].mean(1,keepdim=True)
            corr=(p*t).sum(1)/(torch.sqrt((p*p).sum(1)*(t*t).sum(1))+1e-6)
            loss=torch.nn.functional.smooth_l1_loss(prediction,y[b])+.10*(1-corr.mean())+.001*prediction.square().mean()
            assert torch.isfinite(loss)
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
            losses.append(float(loss.detach()));ics.append(float(corr.mean().detach()))
        row=dict(stage=stage,seed=seed,epoch=epoch+1,loss=float(np.mean(losses)),batch_IC=float(np.mean(ics)),elapsed_seconds=time.time()-started)
        history.append(row);print(json.dumps(row),flush=True)
    config=dict(seed=seed,stage=stage,epochs=EPOCHS,source_sha256=base.sha(__file__),train_origins=len(indices),
        first_origin=str(data['daily']['dates'][indices[0]]),last_origin=str(data['daily']['dates'][indices[-1]]),
        last_label_endpoint=str(data['daily']['dates'][indices[-1]+HORIZON-1]),target='20-session cross-sectional excess return minus training stock prior',
        target_scale=scale,learning_rate=2e-4,IC_loss_coefficient=.10,
        pretrained_weights_loaded=False,origin_selection='Chronological cut; all labels before calibration start for calibration-stage model')
    torch.save(dict(state_dict=model.state_dict(),config=config),path/'checkpoint.pt')
    base.dump(path/'config.json',config);base.dump(path/'history.json',history)
    return model,scale,path


def predict(model,data,meta,indices,scale):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(torch.from_numpy(data['daily']['X'][indices[j:j+32]]),meta[indices[j:j+32]])
                          for j in range(0,len(indices),32)]).numpy()*scale


def main():
    torch.set_num_threads(4);data=m.old.prepare();controls=m.old.controls(data);meta=metadata(data)
    dates=data['daily']['dates'];indices=data['train_days'];calibration_start='2023-09-01'
    fit_indices=indices[dates[indices+HORIZON-1]<calibration_start]
    cal_indices=indices[dates[indices]>=calibration_start]
    assert len(cal_indices)>30 and dates[fit_indices[-1]+HORIZON-1]<dates[cal_indices[0]]
    plan=dict(source_sha256=base.sha(__file__),seeds=list(SEEDS),risk_penalties=list(RISKS),epochs=EPOCHS,
        fits=4,horizon=HORIZON,training='2021-2023 only',calibration_start=calibration_start,
        calibration='Fit before Sep1 with labels ending before Sep1; signed residual magnitude calibrated Sep-Dec2023; then from-scratch full refit',
        alpha_variants=['training_prior_only','prior_plus_calibrated_residual'],
        covariance='Frozen training-period Ledoit covariance; same as prior-only control',
        no_frequency_rule=True,no_notional_threshold=True,validation='2024 reused development',
        upstream='Private DeepAries iTransformer encoder reuse; added stock attention and residual IC loss, not paper reproduction',
        test_2025_executed=False,exact_competition_replay=False,API_calls=0,submissions=0)
    base.dump(HERE/'plan.json',plan);records=[];checks=[]
    full_mean,full_cov=prior(data,indices)
    covs={day:full_cov for day in np.unique(data['day_index'][data['val']])}
    for seed in SEEDS:
        fit_mean,_=prior(data,fit_indices)
        calibration_model,scale,_=fit(data,meta,fit_indices,fit_mean,seed,'calibration')
        p=predict(calibration_model,data,meta,cal_indices,scale);truth=target(data,cal_indices,fit_mean)
        raw_beta=float((p*truth).sum()/max(1e-12,(p*p).sum()))
        # Independent chronological calibration, not 2024 tuning. Negative
        # evidence disables this alpha instead of pretending it has skill.
        beta=max(0.,raw_beta)*len(cal_indices)/(len(cal_indices)+30)
        calibration=dict(seed=seed,sessions=len(cal_indices),raw_slope=raw_beta,shrinkage_slope=beta,
            first_origin=str(dates[cal_indices[0]]),last_label_endpoint=str(dates[cal_indices[-1]+HORIZON-1]),
            mean_IC=float(np.mean([np.corrcoef(a,b)[0,1] for a,b in zip(p,truth) if a.std()>1e-9 and b.std()>1e-9])),
            final_beta_frozen_before_2024_evaluation=True)
        base.dump(HERE/'calibration'/f'seed_{seed}.json',calibration);print(json.dumps(dict(calibration=calibration)),flush=True)
        model,scale,path=fit(data,meta,indices,full_mean,seed,'final')
        day_indices=np.arange(int(data['day_index'].max())+1)
        residual=predict(model,data,meta,day_indices,scale)
        for alpha in (False,True):
            prediction=np.tile(full_mean,(len(data['times']),1))
            if alpha:prediction+=beta*residual[data['day_index']]
            for risk in RISKS:
                rows,seconds=m.replay(prediction,data,covs,risk)
                name=f'{"residual" if alpha else "prior"}_risk_{risk}_seed_{seed}'
                result=m.old.summarize(data,rows,name);result.update(seed=seed,risk_penalty=risk,residual_alpha=alpha,replay_seconds=seconds,calibrated_alpha_slope=beta)
                result['cohort_ranks']=m.old.rank_cohort([controls[k]['metrics'] for k in ('cash','equal_buy_hold','LW_RISK25')]+[result])
                checks.append(dict(candidate=name,**m.audit(data,rows)))
                base.dump(HERE/'ledgers'/f'{name}.json',rows);records.append(result);base.dump(HERE/'progress.json',records)
                print(json.dumps(dict(evaluation=result),ensure_ascii=False),flush=True)
    summary=[]
    for alpha in (False,True):
        for risk in RISKS:
            g=[r for r in records if r['residual_alpha']==alpha and r['risk_penalty']==risk]
            fields=('cumulative_return','source_period_sharpe','source_grid_maximum_drawdown','mean_source_period_turnover','mean_daily_turnover','average_stock_exposure','mean_trade_rounds_per_day')
            summary.append(dict(residual_alpha=alpha,risk_penalty=risk,seeds=2,**{k:float(np.mean([r[k] for r in g])) for k in fields},
                return_range=[min(r['cumulative_return'] for r in g),max(r['cumulative_return'] for r in g)],
                mean_metric_rank=float(np.mean([next(x['mean_metric_rank'] for x in r['cohort_ranks'] if x['candidate']==r['candidate']) for r in g]))))
    base.dump(OUT/'결과.json',dict(plan=plan,records=records,summary=summary,controls={k:v['metrics'] for k,v in controls.items()},
        fresh_holdout=False,exact_competition_replay=False,live_submission_adapter_verified=False))
    base.dump(OUT/'검증.json',dict(checks=checks,chronological_calibration=True,training_labels_before_2024=True))
    pd.DataFrame(summary).to_csv(OUT/'설정별_비교.csv',index=False)
    pd.DataFrame([{k:v for k,v in r.items() if not isinstance(v,(dict,list))} for r in records]).to_csv(OUT/'seed별_비교.csv',index=False)
    shutil.copyfile(__file__,OUT/'experiment.py');shutil.copytree(HERE/'calibration',OUT/'calibration',dirs_exist_ok=True)
    for seed in SEEDS:
        p=HERE/'fits'/f'final_seed_{seed}';shutil.copytree(p,OUT/'checkpoints'/p.name,dirs_exist_ok=True)
    base.dump(OUT/'artifact_seal.json',{str(p.relative_to(OUT)):base.sha(p) for p in sorted(OUT.rglob('*')) if p.is_file() and p.name!='artifact_seal.json'})
    print(json.dumps(dict(completed=True,summary=summary)),flush=True)


if __name__=='__main__':main()
