"""Isolated DeepAries improvement policies; no original artifacts modified."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from policy import Agent as DeepAries, SYMBOLS
from base_optimizer import optimize
from nonlinear_head import NonlinearHead
ROOT=Path(__file__).resolve().parent;PREP=ROOT.parent/'DeepAries_본대회준비_20261010'

class CandidateAgent:
    def __init__(self,variant):
        self.variant=variant;cfg=json.loads((PREP/'agent/model_config.json').read_text());cfg['llm_enabled']=False
        self.margin=int(variant.split('_')[-1][1:])/100000 if variant.split('_')[-1].startswith('m') and variant.startswith('unitprior_') else 0.;cfg['uncertainty_margin']=self.margin
        if variant.startswith('ppo_'):
            _,seed,epoch=variant.split('_');cfg['candidate_checkpoint']=str(ROOT/'fits'/f'hybrid_202610{seed[1:]}_risk0.5_budget1_roundcost'/f'epoch_{int(epoch[1:])}.pt')
        self.base=DeepAries(config=cfg);self.head=None;self.daily=pd.read_csv(PREP/'agent/context/daily_history.csv');self.covcache={}
        self.original_prior=self.base.model.statistical_prior.numpy().copy();self.prior_cache={}
        self.prior_variance={}
        if variant.startswith(('recentprior_','consistentprior_','consistentllm_','unitprior_')):self.prior_blend=int(variant.split('_')[1][1:])/100
        if variant.startswith(('nonlinear_','llm2_','llm3_','deterministic_')):
            parts=variant.split('_');self.h=int(parts[1][1:]);self.blend=int(parts[2][1:])/100;self.head=NonlinearHead(ROOT/f'head_h{self.h}.joblib');self.center=parts[3]=='rank';self.residual=parts[3]=='residual';self.daily_cov=parts[-1]=='daily'
        self.rank_encoder=None;self.rank_cache={}
        self.rank_tree=None
        if variant.startswith('ranktree_'):
            from rank_tree_bridge import RankTree
            parts=variant.split('_');self.rank_tree=RankTree(int(parts[1][1:]));self.rank_gain=int(parts[2][1:])/100
        if variant.startswith(('rankencoder_','anchor_')):
            import torch
            from model import Encoder
            self.rank_encoder=Encoder();path=ROOT/'anchor_training/rank_encoder.pt' if variant.startswith('anchor_') else ROOT/'rank_encoder.pt';self.rank_spec=torch.load(path,weights_only=False,map_location='cpu');self.rank_encoder.load_state_dict(self.rank_spec['state_dict']);self.rank_encoder.eval();self.blend=int(variant.split('_')[1][1:])/100
    def decide(self,o):
        exposure_reference=None
        if '_matched_' in self.variant or '_exposureb' in self.variant:
            import torch
            self.base.model.statistical_prior.copy_(torch.tensor(self.original_prior,dtype=torch.float32));exposure_reference=self.base.decide(o)
        if self.variant.startswith('contract_') or self.variant.endswith('_nomask'):
            o=dict(o);current_ex=np.array(o['hourly_intraday']);past_ex=np.array(o['legacy_hourly_intraday'])
            if self.variant=='contract_legacy':current_ex=past_ex
            else:current_ex[:30,1:4]=past_ex[:30,1:4]
            o['hourly_intraday']=current_ex.tolist();o['model_hour_contract']='Latest fully completed past candle with age; no current-session claim'
        if self.variant.startswith(('recentprior_','consistentprior_','consistentllm_','unitprior_','precisionprior_')):
            import torch
            cutoff='2026-09-17' if '_frozen' in self.variant else o['session_date']
            if cutoff not in self.prior_cache:
                panel=self.daily[self.daily.session_date<cutoff].pivot(index='session_date',columns='symbol',values='close').sort_index().reindex(columns=SYMBOLS);p=panel.to_numpy();r=np.log(p[20:]/p[:-20])[-60:]
                if len(r)<60 or not np.isfinite(r).all():raise ValueError('Insufficient causal60-window prior observations')
                self.prior_cache[cutoff]=r.mean(0)
                self.prior_variance[cutoff]=r.var(0,ddof=1)/(60/20)
            if self.variant.startswith('precisionprior_'):
                historical=np.load(ROOT.parents[1]/'work/deeparies_joint_v2/data.npz')['days'];n=((historical>='2021-02-02')&(historical<='2023-12-01')).sum();variance=np.diag(self.base.model.statistical_cov.numpy())/(n/20);blend=np.minimum(.5,variance/(variance+self.prior_variance[cutoff]));self.prior_blend=blend
            else:blend=np.full(30,self.prior_blend)
            if self.variant.startswith(('consistentprior_','consistentllm_','unitprior_','precisionprior_')):
                m=np.array(o['joint_metadata']);sign=np.where(abs(m[:,:3])<=1e-6,0,np.sign(m[:,:3]));stable=np.all(sign==sign[:,:1],axis=1)&(sign[:,0]!=0)
                if self.variant.startswith('consistentllm_'):
                    result=json.loads((ROOT/'llm_v3'/(o['session_date']+'.json')).read_text());llmstable=np.array([r['regime']=='stable_trend' and r['confidence']=='high' for r in result['assets']]);stable=stable&llmstable
                blend=blend*stable
            if '_gateh' in self.variant:
                import joblib
                from train_unit_prior_gate import gate_features
                h=int(self.variant.split('_gateh')[1].split('_')[0]);spec=joblib.load(ROOT/f'unit_prior_gate_h{h}.joblib');rw,_=optimize(np.expm1((1-blend)*np.log1p(self.original_prior)+blend*self.prior_cache[cutoff])/20,spec['covariance'],np.zeros(30),.5,1.);rw=spec['baseline_weights'] if rw is None else rw
                score=float(spec['model'].predict(gate_features(o['joint_metadata'],spec['baseline_weights'],rw)[None])[0]);blend=blend*(score>0)
            if self.variant.startswith(('unitprior_','precisionprior_')):updated=np.expm1((1-blend)*np.log1p(self.original_prior)+blend*self.prior_cache[cutoff])
            else:updated=(1-blend)*self.original_prior+blend*self.prior_cache[cutoff]
            self.base.model.statistical_prior.copy_(torch.tensor(updated,dtype=torch.float32))
        answer=self.base.decide(o);mu=np.array(answer['detail']['predicted_returns']);cov=self.base.model.statistical_cov.numpy()/20
        px=np.array(o['known_prices']);q=np.array(o['shares']);nav=float(o['cash']+q@px);current=q*px/nav
        d=dict(answer['detail'])
        if '_gateh' in self.variant:d.update(prior_gate_expected_net_advantage=score,prior_gate_horizon_days=h,prior_gate_training='2021-2025 only; 2024 selected; 2025 retrospective audit',prior_gate_proxy_not_full_neural_backtest=True)
        if self.variant.startswith(('recentprior_','consistentprior_','consistentllm_','unitprior_','precisionprior_')):d.update(prior_source='last60 observed20-session close returns',prior_cutoff_exclusive=cutoff,prior_blend=blend.tolist(),posterior_statistical_prior=updated.tolist(),same_neural_weights=True,log_space_posterior=self.variant.startswith(('unitprior_','precisionprior_')))
        if self.variant.startswith('horizon_'):
            import torch
            from joint_model import HD
            z,p=next(iter(self.base.cache.values()));f=torch.zeros((1,31,147));f[:,:30,:128]=z;f[:,:30,128:131]=p;f[:,:30,131:141]=torch.tensor(o['joint_metadata']);f[:,:,141:147]=torch.tensor(o['hourly_intraday']);st=np.column_stack([np.r_[current,float(o['cash'])/nav],np.full(31,float(o['cash'])/nav),np.full(31,1-nav/self.base.peak),np.full(31,np.log(nav/1e6))]).astype('float32')
            heads=[]
            actions=[2] if self.variant=='horizon_5' else [3] if self.variant=='horizon_20' else [0,2,3]
            for a in actions:
                with torch.no_grad():_,_,mean,_=self.base.model.heads(f,torch.from_numpy(st)[None],torch.tensor([a]));hm=mean[0].numpy()
                hc=self.base.model.statistical_cov.numpy()*HD[a]/20;w,detail=optimize(hm,hc,current,.5,1.)
                heads.append(dict(action_index=a,horizon_days=float(HD[a]),weights=w,detail=detail,expected=hm,normalized_gain=detail['net_utility_gain']/HD[a]))
            chosen=max(heads,key=lambda h:h['normalized_gain']);w=chosen['weights'];d.update(chosen['detail'],candidate=self.variant,selected_horizon_days=chosen['horizon_days'],predicted_returns=chosen['expected'].tolist(),horizon_comparison=[{k:v for k,v in h.items() if k not in ['weights','expected']} for h in heads],frequency_constraint=False)
            return dict(action='HOLD' if w is None else 'TRADE',weights=None if w is None else dict(zip(SYMBOLS,w.tolist())),cash_weight=None if w is None else float(1-w.sum()),known_nav=nav,detail=d)
        if self.head is not None:
            p=self.head.predict(o['hourly_intraday'],o['joint_metadata'],o['deep_X'])
            if self.center:p=p-p.mean()+mu.mean()
            blend=self.blend
            if self.variant.startswith(('llm2_','llm3_','deterministic_')):
                m=np.asarray(o['joint_metadata']);signals=[];rejected=[]
                folder='llm_v3' if self.variant.startswith('llm3_') else 'llm_v2';result=json.loads((ROOT/folder/(o['session_date']+'.json')).read_text())
                sign=lambda x:0 if abs(x)<=1e-6 else 1 if x>0 else -1
                for i,row in enumerate(result['assets']):
                    a,b,c=map(sign,m[i,:3]);regime='stable_trend' if a==b==c and a!=0 else 'reversal' if a*b==-1 and b==c else 'unclear'
                    if self.variant.startswith(('llm2_','llm3_')) and row['regime']!=regime:rejected.append(i);signals.append(0.)
                    else:signals.append({'stable_trend':self.blend,'reversal':min(.5,self.blend*2),'unclear':0.}[regime])
                blend=np.array(signals);d.update(llm_status=result['status'],llm_semantically_rejected_assets=rejected,llm_prompt_sha256=result['prompt_sha256'],regime_weights=signals)
            if self.residual:mu=mu+blend*(p-p.mean())
            else:mu=(1-blend)*mu+blend*p
            hc=self.head.covariance*(self.h/7 if self.daily_cov else 1.)
            if np.ndim(blend):
                left=np.diag(np.sqrt(1-blend));right=np.diag(np.sqrt(blend));cov=left@cov@left+right@hc@right
            else:cov=(1-blend)*cov+blend*hc
            d.update(nonlinear_horizon_steps=self.h,nonlinear_blend=np.broadcast_to(blend,(30,)).tolist(),nonlinear_prediction=p.tolist(),rank_centered=self.center,residual_expert=self.residual,daily_covariance_units=self.daily_cov or self.h==7)
        if self.rank_encoder is not None:
            import torch
            key=o['session_date']
            if key not in self.rank_cache:
                with torch.no_grad():p=self.rank_encoder(torch.tensor(o['deep_X'],dtype=torch.float32)[None],torch.tensor(o['joint_metadata'],dtype=torch.float32)[None])[1][0].numpy()
                self.rank_cache[key]=p
            allp=self.rank_cache[key]
            if self.variant.startswith('anchor_'):
                h=int(self.variant.split('_')[2][1:]);k={1:0,5:1,20:2}[h];realized=np.log1p(np.asarray(o['hourly_intraday'])[:30,0]);correction=-realized
                if '_assimilated_' in self.variant:
                    specs=json.loads((ROOT/'quote_assimilation.json').read_text());cal=next(v for v in specs if v['horizon_days']==h);correction=cal['asset_quote_coefficient']*realized+cal['market_quote_coefficient']*realized.mean();d['quote_assimilation_training']=cal
                p=(allp[:,k]*np.sqrt(h)+correction)/h;d.update(forecast_price_anchor='previous completed daily close',remaining_return_rebased_to_current_quote=True,horizon_days=h,realized_log_return_from_anchor=realized.tolist())
            else:p=allp[:,2]/np.sqrt(20) if '_h20_' in self.variant else (.5*allp[:,0]+.5*allp[:,1]/np.sqrt(5))
            if self.variant.endswith('residual'):mu=mu+self.blend*(p-p.mean())
            else:mu=(1-self.blend)*mu+self.blend*p
            cov=(1-self.blend)*cov+self.blend*self.rank_spec['covariance'];d.update(rank_encoder_prediction=p.tolist(),rank_encoder_blend=self.blend)
        if self.rank_tree is not None:
            p=self.rank_tree.predict(o);mu=mu+self.rank_gain*p;d.update(rank_tree_residual=p.tolist(),rank_gain=self.rank_gain,calibration_source=self.rank_tree.spec['beta_calibration_period'],absolute_deeparies_mean_preserved=True)
        if self.variant=='fresh_covariance' or '_cov' in self.variant:
            day=o['session_date']
            covparts=[v for v in self.variant.split('_') if v.startswith('cov') or v.startswith('w')];window=126 if self.variant=='fresh_covariance' else int(covparts[1][1:]);key=(day,window)
            if key not in self.covcache:
                f=self.daily[self.daily.session_date<day].pivot(index='session_date',columns='symbol',values='close').sort_index().reindex(columns=SYMBOLS);r=np.diff(np.log(f.to_numpy()),axis=0)[-window:]
                if len(r)!=window or not np.isfinite(r).all():raise ValueError('Incomplete causal covariance history')
                self.covcache[key]=LedoitWolf().fit(r).covariance_
            cov_blend=1. if self.variant=='fresh_covariance' else int(covparts[0][3:])/100
            cov=(1-cov_blend)*cov+cov_blend*self.covcache[key];d.update(covariance_source=f'{window} completed sessions, LedoitWolf',covariance_blend=cov_blend)
        risk=.5
        if '_risk' in self.variant and self.variant.startswith('unitprior_'):risk=float(self.variant.split('_risk')[1])
        if self.variant.startswith('meanunits_'):
            log_mu=mu-self.original_prior/20+np.log1p(self.original_prior)/20
            mu=np.expm1(log_mu+(.5*np.diag(cov) if 'lognormal' in self.variant else 0.));d.update(log_to_simple_return_conversion=True,lognormal_variance_assumption='lognormal' in self.variant)
            if self.variant.endswith('risk1'):risk=1.
        if self.variant.startswith('allocationrisk_'):risk=float(self.variant.split('_')[1])
        if self.variant.startswith('allocationridge_'):
            concentration=float(self.variant.split('_')[1]);cov=cov+np.eye(30)*concentration/risk;d['concentration_penalty']=concentration
        if exposure_reference is not None:
            from allocation import fixed_exposure
            exposure=sum(exposure_reference['weights'].values()) if exposure_reference['action']=='TRADE' else float(current.sum())
            if '_exposureb' in self.variant:
                control_blend=int(self.variant.split('_exposureb')[1])/100;upgraded,_=optimize(mu,cov,current,risk,.95);upgraded_mass=float(upgraded.sum()) if upgraded is not None else float(current.sum());exposure=min(.95,(1-control_blend)*exposure+control_blend*upgraded_mass);premium=0.;d.update(exposure_control_blend=control_blend,upgraded_mass=upgraded_mass)
            else:premium=int(self.variant.split('_')[-1][1:])/100000
            w,detail=fixed_exposure(mu,cov,current,risk,exposure,premium);d.update(exposure_controller='original DeepAries on the same current account',exposure_reference_action=exposure_reference['action'])
        elif '_rot' in self.variant:
            from rotation_allocation import optimize_rotation
            premium=int(self.variant.split('_rot')[1])/100000;w,detail=optimize_rotation(mu,cov,current,risk,premium)
        elif self.variant.endswith('_exact'):
            from exact_allocation import optimize_exact
            w,detail=optimize_exact(mu,cov,current,risk,1.)
        else:
            budget=int(self.variant.split('_budget')[1])/100 if '_budget' in self.variant else 1.
            w,detail=optimize(mu,cov,current,risk,budget,uncertainty_margin=self.margin);d['stock_budget_limit']=budget
        d.update(detail,predicted_returns=mu.tolist(),candidate=self.variant)
        return dict(action='HOLD' if w is None else 'TRADE',weights=None if w is None else dict(zip(SYMBOLS,w.tolist())),cash_weight=None if w is None else float(1-w.sum()),known_nav=nav,detail=d)
