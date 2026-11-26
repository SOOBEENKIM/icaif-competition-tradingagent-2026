"""No optimizer updates/accounts. Measure original loss, horizon overlap and seed behavior."""
from pathlib import Path
import json,hashlib,time
import numpy as np,pandas as pd,torch
from fgdpo_core import AttentionLSTM
from fgdpo_loss import smooth_omega_objective, smooth_rockafellar_cvar_regularizer, risk_parity_regularizer
H=Path(__file__).resolve().parent;R=H.parents[1];A=R/'experiments/attention_lstm_v1_20261006'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(name,v):(H/name).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def cap(w):
    original=w;fixed=torch.zeros_like(w,dtype=torch.bool)
    for _ in range(30):
        new=(~fixed)&(w>.3)
        if not bool(new.any()):break
        fixed |= new;base=torch.where(fixed,torch.zeros_like(w),original)
        w=torch.where(fixed,torch.full_like(w,.3),base*(1-.3*fixed.sum(-1,keepdim=True))/base.sum(-1,keepdim=True))
    return w

def terms(w,y):
    p=(w[:,None]*y).sum(-1)
    return {'omega':smooth_omega_objective(p),'cvar':.01*smooth_rockafellar_cvar_regularizer(p),
            'risk_parity':.1*risk_parity_regularizer(w,y)}

def nonoverlap(ids,length):
    selected=[];last=-1
    for i in ids:
        if i>=last:selected.append(int(i));last=i+length
    return len(selected)

def main():
    assert not (H/'diagnosis.json').exists(),'Completed diagnosis must not repeat'
    contract=json.loads((H/'diagnostic_contract.json').read_text());assert all(sha(H/n)==s for n,s in contract['source_hashes'].items())
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    start=time.monotonic();z=np.load(H/'data.npz');cfg=json.loads((A/'config.json').read_text());days=z['days'];forward=0
    rows=[];sensitivity=[];allw={};sector={s:group for group,names in {
        'Technology':['AAPL','MSFT','NVDA','INTC','CRM'],'Finance':['JPM','BAC','GS','V','PYPL'],
        'Healthcare':['LLY','JNJ','UNH','PFE','TMO'],'Consumer':['AMZN','TSLA','WMT','NKE','KO'],
        'IndustrialEnergy':['CAT','GE','BA','XOM','CVX'],'CommunicationUtilities':['GOOGL','META','DIS','T','NEE']}.items() for s in names}
    sectorrows=[]
    for seed in cfg['seeds']:
        model=AttentionLSTM(input_size=181,num_stocks=30,**cfg['model']);model.load_state_dict(torch.load(A/'fits'/str(seed)/'checkpoint.pt',weights_only=True));model.eval()
        for split in ['train','val']:
            ids=z[split];x=torch.tensor(np.stack([z['scaled_features'][i-180:i] for i in ids]));y=torch.tensor(np.stack([z['returns'][i:i+60] for i in ids]))
            with torch.no_grad():w=cap(model(x));forward+=len(ids)
            allw[(seed,split)]=w.numpy();ww=w.detach().requires_grad_(True)
            t=terms(ww,y)
            for name,loss in t.items():
                grad=torch.autograd.grad(loss,ww,retain_graph=True)[0]
                # Simplex-tangent gradient removes irrelevant all-assets shift.
                tangent=grad-grad.mean(-1,keepdim=True)
                rows.append({'seed':seed,'split':split,'component':name,'weighted_loss':float(loss.detach()),
                             'simplex_gradient_L2':float(tangent.norm()),'gradient_abs_max':float(tangent.abs().max())})
            if split=='val':
                with torch.no_grad():
                    constant=cap(model(torch.zeros_like(x)));reverse=cap(model(x.flip(1)));forward+=2*len(ids)
                sensitivity.append({'seed':seed,'val_mean_L1_to_zero_input':float((w-constant).abs().sum(-1).mean()),
                                    'val_mean_L1_to_reversed_time':float((w-reverse).abs().sum(-1).mean()),
                                    'val_mean_weight_range_per_asset':float((w.max(0).values-w.min(0).values).mean())})
        for year in [2024,2025]:
            f=np.load(A/'forecasts'/str(seed)/'weights.npz');ww=f['weights'][np.array([d.startswith(str(year)) for d in f['days']])]
            for group in sorted(set(sector.values())):
                ix=[i for i,s in enumerate(z['symbols']) if sector[s]==group]
                sectorrows.append({'seed':seed,'year':year,'sector':group,'average_weight':float(ww[:,ix].sum(-1).mean())})
    pd.DataFrame(rows).to_csv(H/'loss_gradient_components.csv',index=False);pd.DataFrame(sectorrows).to_csv(H/'sector_exposure.csv',index=False)
    ids=z['val'];y=torch.tensor(np.stack([z['returns'][i:i+60] for i in ids]));uniform=y.mean(-1)
    scaling=[]
    # Hold each example's mean fixed; only spread around it changes.
    for scale in [.5,1.,2.]:
        p=uniform.mean(-1,keepdim=True)+scale*(uniform-uniform.mean(-1,keepdim=True))
        soft=float(smooth_rockafellar_cvar_regularizer(p));loss=-p
        k=int(np.ceil(.05*p.shape[1]));tail=torch.topk(loss,k=k,dim=1).values.mean(-1)
        scaling.append({'volatility_scale_same_mean':scale,'original_normalized_soft_cvar':soft,
                        'empirical_worst_5pct_loss_raw':float(tail.mean()),'portfolio_sd':float(p.std(-1).mean()),
                        'mean_return':float(p.mean())})
    overlap=[]
    for split in ['train','val']:
        ids=z[split]
        for horizon in [60,15]:
            overlap.append({'split':split,'horizon':horizon,'origins':len(ids),'nonoverlapping_label_windows':nonoverlap(ids,horizon),
                            'adjacent_window_label_reuse_fraction':(horizon-1)/horizon})
    between=[]
    for split in ['train','val']:
        between.append({'split':split,'mean_L1_seed_difference':float(np.abs(allw[(cfg['seeds'][0],split)]-allw[(cfg['seeds'][1],split)]).sum(-1).mean())})
    # Gradient checks on a fixed candidate's CVaR tail: per-sample tangent changes.
    syms=z['symbols'];seed_gap=[]
    for year in [2024,2025]:
        p={}
        for seed in cfg['seeds']:
            f=np.load(A/'forecasts'/str(seed)/'weights.npz');p[seed]=f['weights'][np.array([d.startswith(str(year)) for d in f['days']])]
        m1=p[cfg['seeds'][0]].mean(0);m2=p[cfg['seeds'][1]].mean(0)
        for i,s in enumerate(syms):seed_gap.append({'year':year,'symbol':s,'seed04_mean_weight':float(m1[i]),'seed05_mean_weight':float(m2[i]),'difference':float(m2[i]-m1[i])})
    pd.DataFrame(seed_gap).to_csv(H/'seed_asset_weight_difference.csv',index=False)
    assert forward<=contract['limits']['diagnostic_forward_windows'];assert time.monotonic()-start<contract['limits']['wall_seconds']
    changed=[p for p,s in contract['protected_hashes'].items() if sha(R/p)!=s];assert not changed
    out={'passed':True,'new_fit':0,'new_accounts':0,'diagnostic_forward_windows':forward,'diagnostic_backward_no_update':True,
         'loss_components':rows,'volatility_scaling_same_mean':scaling,'label_overlap':overlap,
         'input_sensitivity':sensitivity,'seed_weight_difference':between,
         'risk_loss_incentive_problem_observed':scaling[2]['original_normalized_soft_cvar']<scaling[0]['original_normalized_soft_cvar'] and scaling[2]['empirical_worst_5pct_loss_raw']>scaling[0]['empirical_worst_5pct_loss_raw'],
         'no_implementation_mismatch_claim':'Original author function bodies and units retained; objective incentives may mismatch ICAIF raw drawdown risk.',
         'protected_files_unchanged':len(contract['protected_hashes']),'wall_seconds':time.monotonic()-start}
    dump('diagnosis.json',out);print(json.dumps(out,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
