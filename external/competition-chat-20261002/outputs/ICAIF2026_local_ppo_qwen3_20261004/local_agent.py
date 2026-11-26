"""Local integration pilot. No submission client, team credentials, or hosted API.

This trains basic PPO, not a reproduction of ReCAP. The original project is
read-only. All historical availability/execution clocks below are proxies.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, math, os, platform, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE/'deps'))
os.environ['MPLCONFIGDIR'] = str(HERE/'matplotlib_cache')
os.environ['HF_HUB_DISABLE_IMPLICIT_TOKEN'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
import numpy as np
import pandas as pd
import torch
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

ROOT = Path('/Users/soobeenkim/Projects/ICAIF2026')
CONFIG = json.loads((HERE/'preregistration.json').read_text())
SEED = CONFIG['seed']
torch.set_num_threads(2)

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()

def dump(path, obj):
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_suffix(p.suffix+'.partial')
    t.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False, default=str)+'\n')
    t.replace(p)

def import_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod

SOURCE = ROOT/'experiments/model_comparison_v1_20261003'
REPLAY = import_file('preserved_replay', SOURCE/'replay.py')
LEDGER = import_file('preserved_ledger', SOURCE/'ledger.py')

def load_replay():
    cfg = json.loads((SOURCE/'config.json').read_text())
    return REPLAY.Replay(cfg)

def fingerprints():
    paths = [ROOT/CONFIG['source_data'], SOURCE/'replay.py', SOURCE/'ledger.py',
        SOURCE/'config.json', ROOT/'vendor/starter-kit/universe.json',
        ROOT/'experiments/research_v5_20261004/research_state.json']
    return {str(p):sha(p) for p in paths}

def prepare():
    if (HERE/'prepared.json').exists(): return
    before = fingerprints()
    assert before[str(ROOT/CONFIG['source_data'])] == CONFIG['source_sha256']
    r = load_replay()
    all_days = sorted(set(r.days))
    pilot_days = [d for d in all_days if d.startswith('2024-01')][:15]
    assert len(pilot_days)==15
    end_day = all_days[all_days.index(pilot_days[-1])+1]
    daily = np.array([i for i in range(len(r.labels)) if r.rounds[i]==1 and r.days[i]<=end_day])
    features = np.zeros((len(daily),300), np.float64)
    valid = np.zeros(len(daily),bool)
    history = []
    for j, i in enumerate(daily):
        cutoff = pd.Timestamp(r.days[i]+' 09:09').tz_localize('America/New_York')
        k = r.completions.searchsorted(cutoff,side='right')
        h = np.arange(max(0,k-140),k)
        _,_,old_h,reason = r.window(int(i))
        # For R1, 09:09 and the preserved 09:29 cutoff select the same history.
        assert np.array_equal(h,old_h)
        valid[j] = reason=='VALID' and r.valid_rows[i] and len(h)==140
        if valid[j]:
            features[j] = r.feature(int(i))[REPLAY.NUMERIC[:-1]].to_numpy().reshape(-1)
        history.append({'day':r.days[i], 'round_index':int(i), 'as_of':cutoff.isoformat(),
            'history_first':r.labels[h[0]].isoformat() if len(h) else None,
            'last_completed_bar':r.completions[h[-1]].isoformat() if len(h) else None,
            'history_bars':len(h),'valid':bool(valid[j])})
        assert len(h)==0 or (r.completions[h]<cutoff).all()
    train = np.array([r.days[i]<='2023-12-31' for i in daily])
    mean = features[train & valid].mean(axis=0)
    std = features[train & valid].std(axis=0)
    std[std<1e-8] = 1.
    scaled = np.clip((features-mean)/std,-10,10).astype(np.float32)
    eligible_starts = np.array([j for j in range(len(daily)-15)
        if train[j:j+16].all() and valid[j:j+16].all()])
    assert len(eligible_starts)>0
    np.savez_compressed(HERE/'prepared.npz', daily=daily, features=scaled,
        mean=mean, std=std, valid=valid, train=train, starts=eligible_starts)
    dump(HERE/'prepared.json',{'tickers':r.symbols,'pilot_days':pilot_days,
        'train_days':int((train & valid).sum()), 'eligible_episode_starts':len(eligible_starts),
        'feature_count':300,'account_feature_count':31,'context_bars':140,
        'scaler_fit_max_day':max(r.days[i] for i,t,v in zip(daily,train,valid) if t and v),
        'training_endpoint_max_day':max(r.days[daily[j+15]] for j in eligible_starts),
        'protected_sha256':before,'assumptions':CONFIG['research_assumptions']})
    pd.DataFrame(history).to_csv(HERE/'input_clock_audit.csv',index=False)
    print('PREPARED',len(eligible_starts),len(pilot_days),flush=True)

def weights_from_action(action):
    logits = np.asarray(action,dtype=np.float64)
    assert logits.shape==(31,) and np.isfinite(logits).all()
    logits = np.clip(logits,-4,4); p = np.exp(logits-logits.max()); p /= p.sum()
    # Cash is index 0. Any stock amount over the cap is retained as cash.
    w = np.minimum(p[1:],.3)
    validate_weights(w)
    return w

def validate_weights(w):
    w = np.asarray(w,dtype=np.float64)
    if w.shape!=(30,) or not np.isfinite(w).all() or (w<0).any() or (w>.3+1e-12).any() or w.sum()>1+1e-12:
        raise ValueError('Invalid 30-stock weight vector')
    return w

def obs_for(r, idx, scaled_features, cash, shares):
    cutoff = pd.Timestamp(r.days[idx]+' 09:09').tz_localize('America/New_York')
    k = r.completions.searchsorted(cutoff,side='right')
    last_price = r.values[k-1,:,3]
    assert r.completions[k-1]<cutoff and np.isfinite(last_price).all()
    nav = LEDGER.nav(cash,shares,last_price)
    account = np.r_[cash/nav, shares*last_price/nav]
    return np.r_[scaled_features,account].astype(np.float32)

class PortfolioEnv(gym.Env):
    metadata = {'render_modes':[]}
    def __init__(self,r,arrays):
        super().__init__(); self.r=r; self.a=arrays
        self.action_space=spaces.Box(-4,4,shape=(31,),dtype=np.float32)
        self.observation_space=spaces.Box(-np.inf,np.inf,shape=(331,),dtype=np.float32)
        self.cash=1e6;self.q=np.zeros(30);self.pos=0;self.stop=0
    def observation(self):
        i=int(self.a['daily'][self.pos])
        return obs_for(self.r,i,self.a['features'][self.pos],self.cash,self.q)
    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed)
        self.pos=int(self.np_random.choice(self.a['starts']));self.stop=self.pos+15
        self.cash=1e6;self.q=np.zeros(30)
        return self.observation(),{}
    def step(self,action):
        i=int(self.a['daily'][self.pos]);end=int(self.a['daily'][self.pos+1])
        assert self.a['train'][self.pos:self.pos+2].all()
        price=self.r.values[i,:,0];next_price=self.r.values[end,:,0]
        before=LEDGER.nav(self.cash,self.q,price)
        self.cash,self.q,delta,gross,fee=LEDGER.rebalance(self.cash,self.q,price,weights_from_action(action),.001)
        after=LEDGER.nav(self.cash,self.q,next_price)
        reward=100*math.log(after/before)
        self.pos+=1
        terminated=self.pos>=self.stop
        return self.observation(),reward,terminated,False,{'fee':fee,'gross_notional':gross}

class ClockBudget(BaseCallback):
    def __init__(self): super().__init__();self.started=time.monotonic()
    def _on_step(self): return time.monotonic()-self.started<CONFIG['limits']['training_seconds']

def policy_hash(model):
    h=hashlib.sha256()
    for name,value in model.policy.state_dict().items():
        h.update(name.encode());h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()

def train():
    prepare()
    if (HERE/'training.json').exists(): return
    if (HERE/'ppo.zip').exists(): raise RuntimeError('Incomplete fit: checkpoint preserved, inspect before retrying')
    r=load_replay();a=np.load(HERE/'prepared.npz')
    env=PortfolioEnv(r,a)
    from stable_baselines3.common.env_checker import check_env
    check_env(env,warn=True)
    model=PPO('MlpPolicy',env,learning_rate=.0003,n_steps=512,batch_size=128,n_epochs=5,
        gamma=.99,gae_lambda=.95,clip_range=.2,policy_kwargs={'net_arch':{'pi':[64,64],'vf':[64,64]}},
        seed=SEED,device='cpu',verbose=0)
    before=policy_hash(model);started=time.monotonic();clock=ClockBudget()
    model.learn(total_timesteps=CONFIG['limits']['ppo_steps'],callback=clock)
    model.save(HERE/'ppo');after=policy_hash(model)
    assert before!=after
    dump(HERE/'training.json',{'model':'basic PPO (not full ReCAP)','fit_count':1,
        'actual_steps':model.num_timesteps,'seconds':time.monotonic()-started,
        'initial_policy_sha256':before,'trained_policy_sha256':after,
        'checkpoint_sha256':sha(HERE/'ppo.zip'),'device':'cpu','seed':SEED,
        'training_cutoff':'2023-12-31','future_test_rewards_used_for_fit':False,
        'parameters':CONFIG['ppo'],'software':{'torch':torch.__version__,'python':platform.python_version()},
        'status':'COMPLETED' if model.num_timesteps==CONFIG['limits']['ppo_steps'] else 'BUDGET_STOPPED'})
    print('TRAINED',model.num_timesteps,round(time.monotonic()-started,2),flush=True)

RISK_PROMPT = '''You review risk for a simulated portfolio using only anonymous historical numbers.
Return exactly one JSON object, no markdown: {"risk_mode":"normal|cautious|defensive","reason_codes":["BASELINE|HIGH_VOLATILITY|HIGH_CORRELATION|HIGH_CONCENTRATION|NEGATIVE_TREND"]}.
Select ONE valid risk_mode and 1 to 3 valid reason_codes. Do not output the | choices literally.
normal permits at most 100% total stock exposure, cautious at most 50%, defensive at most 25%.
Consider hourly volatility, average pairwise correlation, recent broad-market return, and largest target position.
These are historical risk observations, not forecasts or future outcomes. Do not claim knowledge of future prices.
There are no tools. You cannot choose stock names, alter relative stock weights, or submit anything.
Example valid output: {"risk_mode":"cautious","reason_codes":["HIGH_VOLATILITY"]}.'''

CAPS={'normal':1.,'cautious':.5,'defensive':.25}
REASONS={'BASELINE','HIGH_VOLATILITY','HIGH_CORRELATION','HIGH_CONCENTRATION','NEGATIVE_TREND'}

def parse_risk(raw):
    def pairs(xs):
        d={}
        for k,v in xs:
            if k in d: raise ValueError('Duplicate JSON key')
            d[k]=v
        return d
    d=json.loads(raw,object_pairs_hook=pairs,parse_constant=lambda _:(_ for _ in ()).throw(ValueError('Nonfinite JSON')))
    if type(d)!=dict or set(d)!={'risk_mode','reason_codes'} or d['risk_mode'] not in CAPS:
        raise ValueError('Invalid risk response keys or mode')
    codes=d['reason_codes']
    if type(codes)!=list or not 1<=len(codes)<=3 or not all(type(x)==str and x in REASONS for x in codes) or len(set(codes))!=len(codes):
        raise ValueError('Invalid reason codes')
    return d

def risk_payload(r,i,weights,cash,q):
    cutoff=pd.Timestamp(r.days[i]+' 09:09').tz_localize('America/New_York')
    k=r.completions.searchsorted(cutoff,side='right');h=np.arange(k-140,k)
    c=r.values[h,:,3];returns=c[1:]/c[:-1]-1
    corr=np.corrcoef(returns[-35:],rowvar=False);upper=corr[np.triu_indices(30,1)]
    nav=LEDGER.nav(cash,q,c[-1])
    return {'mean_hourly_volatility':float(returns[-35:].std(axis=0,ddof=1).mean()),
        'average_pairwise_correlation':float(np.nanmean(upper)),
        'mean_stock_return_last_35_bars':float((c[-1]/c[-36]-1).mean()),
        'largest_target_stock_weight':float(max(weights)),
        'numeric_target_total_stock_weight':float(sum(weights)),
        'current_cash_fraction_at_last_completed_prices':float(cash/nav)}

class LocalQwen:
    def __init__(self):
        from transformers import AutoTokenizer,AutoModelForCausalLM
        self.tokenizer=AutoTokenizer.from_pretrained(HERE/'qwen3',local_files_only=True,trust_remote_code=False)
        self.model=AutoModelForCausalLM.from_pretrained(HERE/'qwen3',local_files_only=True,
            trust_remote_code=False,dtype=torch.float32).eval()
        self.calls=0
    def query(self,payload):
        from transformers import StoppingCriteria,StoppingCriteriaList
        assert self.calls<CONFIG['limits']['real_local_llm_calls'];self.calls+=1
        started=time.monotonic();limit=CONFIG['limits']['llm_call_seconds']
        class Deadline(StoppingCriteria):
            def __call__(self,input_ids,scores,**kwargs): return time.monotonic()-started>limit
        messages=[{'role':'system','content':RISK_PROMPT},{'role':'user','content':json.dumps(payload,sort_keys=True)}]
        text=self.tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
        inputs=self.tokenizer(text,return_tensors='pt')
        torch.manual_seed(SEED+self.calls)
        with torch.inference_mode():
            out=self.model.generate(**inputs,max_new_tokens=160,do_sample=False,
                stopping_criteria=StoppingCriteriaList([Deadline()]))
        raw=self.tokenizer.decode(out[0,inputs['input_ids'].shape[-1]:],skip_special_tokens=True).strip()
        record={'request':messages,'input_sha256':hashlib.sha256(text.encode()).hexdigest(),
            'raw_response':raw,'elapsed_seconds':time.monotonic()-started,
            'input_tokens':int(inputs['input_ids'].shape[-1]),'output_tokens':int(out.shape[-1]-inputs['input_ids'].shape[-1]),
            'actual_local_inference':True,'actual_hosted_api_calls':0,
            'settings':{'enable_thinking':False,'do_sample':False,'max_new_tokens':160,'device':'cpu','dtype':'float32'}}
        try:
            if record['elapsed_seconds']>limit: raise ValueError('Local inference deadline exceeded')
            record['parsed']=parse_risk(raw);record['status']='VALID'
        except (ValueError,TypeError): record['status']='NUMERIC_FALLBACK'
        return record

def apply_risk(numeric_weights,record):
    w=validate_weights(numeric_weights).copy()
    if record is None or record.get('status')!='VALID':return w,'NUMERIC_ONLY_OR_FALLBACK'
    cap=CAPS[record['parsed']['risk_mode']]
    if w.sum()>cap:w*=cap/w.sum()
    return validate_weights(w),record['parsed']['risk_mode']

def pilot():
    train()
    if (HERE/'pilot_summary.json').exists():return
    if (HERE/'pilot_started.json').exists(): raise RuntimeError('Partial pilot preserved: inspect its logs, do not silently repeat calls')
    dump(HERE/'pilot_started.json',{'started_utc':pd.Timestamp.now(tz='UTC').isoformat(),'limits':CONFIG['limits']})
    r=load_replay();a=np.load(HERE/'prepared.npz');prep=json.loads((HERE/'prepared.json').read_text())
    days=prep['pilot_days'];indices=np.flatnonzero(np.isin(r.days,days));assert len(indices)==105
    assert all(r.window(int(i))[3]=='VALID' for i in indices if r.rounds[i]==1)
    model=PPO.load(HERE/'ppo.zip',device='cpu');daily_pos={int(i):j for j,i in enumerate(a['daily'])}
    llm=LocalQwen();summaries=[];all_marks=[];max_error=0.
    for candidate in ['cash','equal_weight_buy_hold','ppo','ppo_qwen3']:
        cash=1e6;q=np.zeros(30);rows=[];valuations=[1e6];returns=[];turnovers=[];fees=[]
        out=HERE/'results'/candidate;out.mkdir(parents=True,exist_ok=True)
        for step,i0 in enumerate(indices):
            i=int(i0);px=r.values[i,:,0];assert np.isfinite(px).all()
            pre=LEDGER.nav(cash,q,px);pre_cash=cash;pre_q=q.copy();w=None;record=None;reason='HOLD_SHARES'
            if candidate=='equal_weight_buy_hold' and step==0:w=np.full(30,1/30);reason='INITIAL_EQUAL_WEIGHT'
            elif candidate.startswith('ppo') and r.rounds[i]==1:
                j=daily_pos[i];obs=obs_for(r,i,a['features'][j],cash,q)
                action,_=model.predict(obs,deterministic=True);numeric=weights_from_action(action)
                if candidate=='ppo_qwen3':
                    record=llm.query(risk_payload(r,i,numeric,cash,q))
                    dump(out/f'llm_{r.days[i]}.json',record)
                w,reason=apply_risk(numeric,record)
                snapshot={'mode':'LOCAL_HISTORICAL_REPLAY','broker_or_submission_enabled':False,
                    'as_of_et':pd.Timestamp(r.days[i]+' 09:09').tz_localize('America/New_York').isoformat(),
                    'context_bars':140,'last_bar_completion':r.mapping(i)['last_history_completion'],
                    'model':'basic PPO','ppo_stock_weights':dict(zip(r.symbols,numeric.tolist())),
                    'llm_status':record['status'] if record else 'NOT_USED','risk_decision':reason,
                    'stock_weights':dict(zip(r.symbols,w.tolist())),'cash_weight':float(1-w.sum()),
                    'format_validation_passed':True,'performance_qualification_passed':False,
                    'not_a_live_decision_json':True}
                dump(out/f'weights_{r.days[i]}.json',snapshot)
                if step==0 and candidate=='ppo_qwen3':dump(HERE/'local_weight_preview.json',snapshot)
            gross=fee=0.;delta=np.zeros(30)
            if w is not None:cash,q,delta,gross,fee=LEDGER.rebalance(cash,q,px,w,.001)
            post=LEDGER.nav(cash,q,px);max_error=max(max_error,abs(post-pre+fee))
            final=step==len(indices)-1
            end_px=r.values[i,:,3] if final else r.values[i+1,:,0]
            end_time=r.completions[i] if final else r.labels[i+1]
            end=LEDGER.nav(cash,q,end_px)
            # R7's close is an additional MDD point before its overnight endpoint.
            if r.rounds[i]==7:
                close_nav=LEDGER.nav(cash,q,r.values[i,:,3]);valuations.append(close_nav)
                all_marks.append({'candidate':candidate,'time':r.completions[i].isoformat(),'kind':'market_close_proxy','nav':close_nav})
            if not (final and r.rounds[i]==7):valuations.append(end)
            returns.append(end/pre-1);turnovers.append(gross/pre);fees.append(fee)
            all_marks.append({'candidate':candidate,'time':end_time.isoformat(),'kind':'period_endpoint_proxy','nav':end})
            rows.append({'time':r.labels[i].isoformat(),'round':int(r.rounds[i]),'reason':reason,
                'nav_before':pre,'nav_after_fee':post,'endpoint_nav':end,'endpoint_time':end_time.isoformat(),
                'cash_before':pre_cash,'cash_after':cash,'gross_notional':gross,'fee':fee,
                'shares_before':json.dumps(pre_q.tolist()),'shares_after':json.dumps(q.tolist()),
                'execution_prices':json.dumps(px.tolist()),'endpoint_prices':json.dumps(end_px.tolist()),
                'target_weights':json.dumps(w.tolist()) if w is not None else '',
                'llm_status':record['status'] if record else 'NOT_CALLED'})
        ret=np.array(returns);v=np.array(valuations);std=ret.std(ddof=1)
        summary={'candidate':candidate,'net_cumulative_return':end/1e6-1,
            'sharpe_proxy':float(42*ret.mean()/std) if std>0 else 0.,
            'maximum_drawdown_proxy':float((1-v/np.maximum.accumulate(v)).max()),
            'average_turnover_proxy':float(np.mean(turnovers)),'fees_usd':sum(fees),'final_nav':end,
            'scheduled_proxy_rounds':105,'rebalance_rounds':sum(x['gross_notional']>1e-7 for x in rows),
            'llm_valid_responses':sum(x['llm_status']=='VALID' for x in rows),
            'llm_fallbacks':sum(x['llm_status']=='NUMERIC_FALLBACK' for x in rows)}
        pd.DataFrame(rows).to_csv(out/'ledger.csv',index=False);dump(out/'summary.json',summary);summaries.append(summary)
        print('PILOT_COMPLETE',candidate,round(summary['net_cumulative_return']*100,4),flush=True)
    pd.DataFrame(summaries).to_csv(HERE/'pilot_comparison.csv',index=False)
    pd.DataFrame(all_marks).to_csv(HERE/'valuation_points.csv',index=False)
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(10,4.5))
    for candidate in [x['candidate'] for x in summaries]:
        m=pd.DataFrame([x for x in all_marks if x['candidate']==candidate]).sort_values('time')
        ax.plot(pd.to_datetime(m.time,utc=True),m.nav,label=candidate)
    ax.set(title='Local integration pilot — hourly proxy, fees included',ylabel='USD',xlabel='January 2024 (UTC)')
    ax.legend();ax.grid(alpha=.2);fig.tight_layout();fig.savefig(HERE/'pilot_nav.png',dpi=150);plt.close(fig)
    after=fingerprints();assert after==prep['protected_sha256']
    dump(HERE/'pilot_summary.json',{'scope':'integration smoke, one previously viewed development window',
        'pilot_days':days,'accounts':4,'real_local_llm_calls':llm.calls,'hosted_api_calls':0,'uploads':0,
        'max_fee_conservation_error_usd':max_error,'protected_files_unchanged':True,'performance_qualified':False,
        'model_manifest':json.loads((HERE/'qwen_model_manifest.json').read_text()),'summaries':summaries})

def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['prepare','train','pilot','all'],default='all');args=p.parse_args()
    if args.stage=='prepare':prepare()
    elif args.stage=='train':train()
    else:pilot()

if __name__=='__main__':main()
