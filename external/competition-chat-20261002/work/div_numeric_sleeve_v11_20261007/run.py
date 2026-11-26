"""Actual-price simulation. No future price/label is passed to the agent policy."""
import argparse,sys
import numpy as np
import pandas as pd
from study import HERE,common,replay,KINDS,check,reserve
POL=common.load('rank_alignment_policy',HERE/'policy.py')
sys.path.append(str(HERE.parent/'div_execution_consistent_v3_20261007'))
MET=common.load('rank_alignment_metrics',HERE.parent/'div_execution_consistent_v3_20261007/run.py')
LED=common.load('rank_alignment_preserved_ledger',common.PROJECT/'experiments/model_comparison_v1_20261003/ledger.py')
def inputs(year,z):
    p=common.MODEL/'inputs/features.npz' if year<2026 else common.LATEST/'neural_inputs.npz'
    with np.load(p) as f:
        days=f['days'] if year<2026 else f['origins'];assert np.array_equal(days,z['origins'])
        history=f['asset'][:,:,:,0].copy()
    alt={}
    if year<2026:
        root=common.PROJECT/'experiments/attention_lstm_learning_v4_20261006/forecasts'
        for seed in common.SEEDS:
            with np.load(root/f'H60_CVAR_{seed}'/'weights.npz') as f:alt[seed]=dict(zip(f['days'].tolist(),f['weights'].copy()))
    else:
        for seed in common.SEEDS:
            alt[seed]={}
            for d in z['origins']:
                p=common.LATEST/'forecasts'/f'ALSTM_{seed}'/(str(d)+'.npz')
                info=common.read(p.with_suffix('.json'));assert common.sha(p)==info['data_sha256']
                with np.load(p) as f:alt[seed][str(d)]=f['weights'].copy()
    return history,alt
def account(kind,seed,window,days,z,signals,hist,alt):
    out=HERE/'accounts'/f'{kind}_{seed}_{window}'
    if (out/'sealed.json').exists():
        for n,h in common.read(out/'sealed.json').items():assert common.sha(out/n)==h
        return common.read(out/'summary.json')
    assert not out.exists(),'Partial account needs inspection'
    reserve(out.name);out.mkdir(parents=True)
    dates=np.array([str(t)[:10] for t in z['times']]);ix=np.flatnonzero(np.isin(dates,days))
    origin={str(d):i for i,d in enumerate(z['origins'])};year=int(days[0][:4])
    q=np.zeros(30);cash=1e6;rows=[];marks=[]
    for pos,i in enumerate(ix):
        if pos%200==0:check()
        d=str(dates[i]);first=pos==0 or dates[ix[pos-1]]!=d
        px=z['quotes'][i,:,0];pre=float(cash+q@px);w=None;detail={};action='INTRADAY_QUANTITY_HOLD'
        if first:
            j=origin[d];past=z['lastclose'][j];held=q!=0
            old=q*np.nan_to_num(past)/(cash+np.dot(q[held],past[held]));s=signals[d]
            if kind=='cash':w=np.zeros(30);detail={'action':'CASH'}
            elif kind=='equal_buy_hold':
                if pos==0:w=np.full(30,1/30);detail={'action':'INITIAL_EQUAL'}
            elif not z['valid'][j] or not s['valid'] or not np.isfinite(past[held]).all():detail={'action':'INVALID_PAST_HOLD'}
            else:
                assert s['signal_end']<d
                samples=replay.prediction(year,seed,d) if kind in ('BASE','FIXED','SLEEVE') else np.concatenate([replay.prediction(year,v,d) for v in common.SEEDS])
                if kind=='BASE':w,detail=POL.DIV.risk_target('DIV',samples,old,s)
                elif kind=='AL_ONLY':
                    a=(alt[common.SEEDS[0]][d]+alt[common.SEEDS[1]][d])/2
                    w=POL.safe(.25*a+.75*old) if s['binary_cap'] else np.zeros(30)
                    detail={'action':'ATTENTION_MEAN_TARGET','independent_signal':True}
                else:
                    a=(alt[common.SEEDS[0]][d]+alt[common.SEEDS[1]][d])/2
                    w,detail=POL.target(kind,samples,old,s,history=hist[j],attention=a,known_nav=float(cash+np.dot(q[held],past[held])))
                detail.update(signal_end=s['signal_end'],decision_day=d,model_samples=int(len(samples)),
                    forecast_inputs_frozen=True,future_label_read=False,llm_role='SHADOW_NO_WEIGHT_OVERRIDE',new_llm_calls=0)
            action=detail['action'] if detail else action
            if w is not None:w=POL.VALIDATE(w)
        cb=cash;qb=q.copy();gross=fee=0.;delta=np.zeros(30)
        if w is not None:cash,q,delta,gross,fee=LED.rebalance(cash,q,px,w,.001)
        final=pos==len(ix)-1;dayend=final or dates[ix[pos+1]]!=d
        close=d+(' 13:00:00' if z['times'][i][11:16]=='12:30' else ' 16:00:00')
        ep=z['quotes'][i,:,3] if final else z['quotes'][ix[pos+1],:,0];et=close if final else z['times'][ix[pos+1]]
        end=float(cash+q@ep)
        if dayend:marks.append({'time':close,'nav':end if final else float(cash+q@z['quotes'][i,:,3])})
        rows.append({'day':d,'time':z['times'][i],'action':action,'policy':detail,'cash_before':cb,'cash':cash,
            'shares_before':qb,'shares':q.copy(),'delta':delta,'execution_prices':px,'target_weights':w,
            'pre_nav':pre,'end_nav':end,'return':end/pre-1,'gross':gross,'fee':fee,
            'stock_exposure':float(q@px/(cash+q@px)),'endpoint_prices':ep,'endpoint_time':et})
        marks.append({'time':et,'nav':end})
    result={'candidate':kind,'seed':seed,'window':window,'year':year,**MET.official_metrics(rows,marks),
      'K':len(rows),'fees':sum(r['fee'] for r in rows),'avg_stock_exposure':float(np.mean([r['stock_exposure'] for r in rows])),
      'trade_rounds':sum(r['gross']>1e-6 for r in rows),'solver_fail_days':sum(r['policy'].get('solver_failed',False) for r in rows)}
    for n,v in [('rounds',rows),('marks',marks),('summary',result)]:common.dump(out/(n+'.json'),v)
    common.dump(out/'sealed.json',{n:common.sha(out/n) for n in ('rounds.json','marks.json','summary.json')})
    print('ACCOUNT',out.name,round(result['CR']*100,3),round(result['Sharpe'],3),round(result['MDD']*100,3),round(result['turnover']*100,3),flush=True)
    return result
def main():
    p=argparse.ArgumentParser();p.add_argument('--year',type=int,required=True);p.add_argument('--kinds',nargs='+',default=list(KINDS));p.add_argument('--expand',action='store_true');args=p.parse_args()
    z,s,windows=replay.source(args.year);hist,alt=inputs(args.year,z)
    if args.expand:
        days=next(ds for name,ds in windows.items() if name.endswith('annual') or name=='2026_ytd')
        windows={f'{args.year}_block{j//15+1:02d}':days[j:j+15] for j in range(0,len(days)-14,15)}
    out=[]
    for kind in args.kinds:
        seeds=common.SEEDS if kind in ('BASE','FIXED','SLEEVE') else (0,)
        for seed in seeds:
            for name,days in windows.items():out.append(account(kind,seed,name,days,z,s,hist,alt))
    pd.DataFrame(out).to_csv(HERE/f'comparison_{args.year}_{"blocks" if args.expand else "core"}.csv',index=False)
if __name__=='__main__':main()
