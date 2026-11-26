"""Policy-only development of frozen AttentionLSTM, no fit/inference/LLM."""
import json
import numpy as np
import pandas as pd
from common import H,R,read,write,sha
from signals import compute,close_matrix
import engine

A=R/'experiments/attention_lstm_v1_20261006'

def main():
    reg=read('preregistration.json')
    assert reg['source_hashes'] and all(sha(H/n)==s for n,s in reg['source_hashes'].items())
    z=np.load(H/'quotes.npz');days,closes=close_matrix(z['times'],z['quotes']);signals=compute(days,closes)
    # Prove risk state at several origins cannot depend on that day's future.
    tests=[]
    for origin in ['2024-01-02','2024-04-02','2025-01-02']:
        altered=closes.copy();altered[days>=origin] *= 7
        alt=compute(days,altered)
        assert alt[origin]==signals[origin]
        assert all(alt[d]==signals[d] for d in days if d<=origin)
        tests.append({'origin':origin,'future_close_mutation_invariant':True})
    write('signal_causality.json',tests);write('signals.json',signals)
    windows=json.loads((R/'experiments/diffolio_risk_attribution_v6_20261005/evaluation_windows.json').read_text())
    paths={}
    for seed in reg['seeds']:
        seal=json.loads((A/'forecasts'/str(seed)/'sealed.json').read_text())
        assert sha(A/'forecasts'/str(seed)/'weights.npz')==seal['weights_hash']
        f=np.load(A/'forecasts'/str(seed)/'weights.npz');paths[seed]=dict(zip(f['days'],f['weights']))
    rows=[]
    baseline=pd.read_csv(R/'experiments/attention_lstm_risk_v2_20261006/comparison.csv')
    names=['B0','B1','B2','DIV','ALSTM_DAILY','ALSTM_QUARTERLY','ALSTM_RISK','EW_RISK']
    for r in baseline[baseline.candidate.isin(names)].to_dict('records'):
        folder=__import__('pathlib').Path(r['source_dir']);seal=json.loads((folder/'sealed.json').read_text())
        assert all(sha(folder/n)==s for n,s in seal['artifact_hashes'].items());r['reused']=True;rows.append(r)
    for key,ds in windows.items():
        for candidate,seeds in [('EW_SLOW',[0]),('ALSTM_SLOW',reg['seeds'])]:
            for seed in seeds:
                weights={}
                for d in ds:
                    s=signals[d]
                    assert s['valid'] and s['signal_end'] < d, (d,s)
                    allocation=np.full(30,1/30) if candidate=='EW_SLOW' else paths[seed][d]
                    weights[d]=allocation
                tag=f'{candidate}_{seed}_{key}';folder=H/'accounts'/tag
                if (folder/'sealed.json').exists():
                    seal=json.loads((folder/'sealed.json').read_text());assert all(sha(folder/n)==v for n,v in seal['artifact_hashes'].items())
                    result=json.loads((folder/'summary.json').read_text())
                else:
                    engine.SIGNALS=signals
                    result=engine.account(tag,ds,model=candidate,samples=weights)
                result.update(candidate=candidate,seed=seed,year=int(key[:4]),window=key.split('_')[1],source_dir=str(folder),reused=False)
                rows.append(result)
                print('ACCOUNT',tag,round(result['CR']*100,3),round(result['Sharpe'],3),round(result['MDD']*100,3),flush=True)
    frame=pd.DataFrame(rows);frame.to_csv(H/'comparison.csv',index=False)
    annual=frame[frame.window=='annual'].groupby(['candidate','year'])[['CR','Sharpe','MDD','turnover','fees','exposure']].mean().reset_index()
    annual.to_csv(H/'annual_aggregate.csv',index=False)
    rankrows=[]
    for (year,window),part in frame[frame.window!='annual'].groupby(['year','window']):
        for seed in reg['seeds']:
            p=part[(part.candidate.isin(['B0','B1','B2','EW_RISK','EW_SLOW']))|(part.seed==seed)].copy()
            assert len(p)==10 and p.candidate.nunique()==10
            for c,asc in [('CR',False),('Sharpe',False),('MDD',True),('turnover',True)]:p[c+'_rank']=p[c].rank(method='average',ascending=asc)
            p['mean_rank']=p[[c+'_rank' for c in ['CR','Sharpe','MDD','turnover']]].mean(axis=1)
            p['comparison_seed']=seed;rankrows.append(p)
    ranks=pd.concat(rankrows,ignore_index=True);ranks.to_csv(H/'short_window_ranks.csv',index=False)
    ranks.groupby(['candidate','year']).mean_rank.mean().reset_index().to_csv(H/'short_rank_aggregate.csv',index=False)
    fee0=[]
    for r in frame[(frame.candidate=='ALSTM_SLOW')&(frame.window=='annual')].itertuples():
        source=__import__('pathlib').Path(r.source_dir);path=json.loads((source/'target_path.json').read_text())
        ds=windows[str(r.year)+'_annual'];weights={d:np.asarray(path[d]) if path[d] is not None else None for d in ds}
        tag=f'ALSTM_SLOW_FEE0_{r.seed}_{r.year}_annual';folder=H/'accounts'/tag
        if (folder/'sealed.json').exists():result=json.loads((folder/'summary.json').read_text())
        else:result=engine.account(tag,ds,weights=weights,fee=0.)
        result.update(seed=r.seed,year=r.year,candidate='ALSTM_SLOW_FEE0');fee0.append(result)
    pd.DataFrame(fee0).to_csv(H/'fee0_diagnostic.csv',index=False)
    print('ANNUAL\n'+annual.to_string(index=False),flush=True)

if __name__=='__main__':main()
