"""Validate each exact input window independently; never impute missing bars."""
from pathlib import Path
import hashlib,json
import numpy as np,pandas as pd
from aligned_source import ReplayAlignedSource,ROOT,SYMBOLS

def build_partial(o,bars,previous_close):
    cutoff=pd.Timestamp(o['decision_cutoff_utc_exclusive']);asof=pd.Timestamp(o['as_of'])
    execution=cutoff+pd.Timedelta(minutes=20 if o['round_number']==1 else 5)
    anchor=execution-pd.Timedelta(minutes=30);ex=np.zeros((31,6),np.float32)
    valid=np.zeros(30,bool);ends=[None]*30;reasons={}
    for i,s in enumerate(SYMBOLS):
        try:
            f=pd.DataFrame(bars.get(s,[]))
            if f.empty:raise ValueError('missing_raw_source')
            f['t']=pd.to_datetime(f.bar_start_utc,utc=True)
            f=f[(f.t+pd.Timedelta(minutes=1)<=anchor)&(f.t+pd.Timedelta(minutes=1)<=asof)].sort_values('t')
            if f.empty:raise ValueError('no_bar_before_anchor')
            end=anchor.floor('30min')
            if o['round_number']==1:
                day=f.t.iloc[-1].tz_convert('America/New_York').strftime('%Y-%m-%d')
                if day!=o['aligned_expected_previous_session']:raise ValueError('stale_previous_session')
                end=pd.Timestamp(day+' 16:00',tz='America/New_York').tz_convert('UTC')
            start=end-pd.Timedelta(minutes=30);g=f[(f.t>=start)&(f.t<end)]
            if len(g)!=30 or g.t.duplicated().any() or not np.array_equal(g.t.to_numpy(),pd.date_range(start,periods=30,freq='min').to_numpy()):raise ValueError('incomplete_exact_source_window')
            if end>=cutoff or end>asof:raise ValueError('future_source_window')
            v=g[['open','high','low','close','volume']].to_numpy(float)
            if not np.isfinite(v).all() or (v[:,:4]<=0).any() or (v[:,4]<0).any() or (v[:,2]>np.minimum(v[:,0],v[:,3])).any() or (v[:,1]<np.maximum(v[:,0],v[:,3])).any():raise ValueError('invalid_source_ohlcv')
            op=float(g.open.iloc[0]);cl=float(g.close.iloc[-1])
            if not np.isfinite(previous_close[i]) or previous_close[i]<=0:raise ValueError('invalid_previous_close')
            ex[i,:4]=[np.clip(cl/previous_close[i]-1,-.5,.5),np.clip(cl/op-1,-.5,.5),np.clip((float(g.high.max())-float(g.low.min()))/op,0,.5),np.clip(np.log1p(float(g.volume.sum()))/20,0,2)]
            ex[i,4]=np.clip((cutoff-end).total_seconds()/3600/16,0,1)
            valid[i]=True;ends[i]=end.isoformat()
        except (ValueError,KeyError,AttributeError) as error:reasons[s]=str(error)
    ex[:,5]=(o['round_number']-1)/6
    return dict(partial_status='ok' if valid.all() else 'partial' if valid.any() else 'unavailable',partial_valid_mask=valid.tolist(),partial_intraday=ex.tolist(),partial_source_ends_utc=ends,partial_missing_reasons=reasons,partial_prices_imputed=False)

class PartialSource(ReplayAlignedSource):
    def __init__(self):super().__init__();self.partial_cache={}
    def enrich(self,o):
        key=o['round_id'];p=ROOT/'private/partial_features'/f'{key}.json'
        daily=self.daily[self.daily.session_date<o['session_date']]
        prev=daily[daily.session_date==daily.session_date.max()].set_index('symbol').reindex(SYMBOLS)
        signature=hashlib.sha256(json.dumps(dict(input={k:o[k] for k in ['round_id','session_date','round_number','as_of','decision_cutoff_utc_exclusive']},past=prev[['session_date','close']].to_dict('split'),code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),sort_keys=True).encode()).hexdigest()
        if p.exists():
            saved=json.loads(p.read_text())
            if saved['signature']==signature:return dict(o,**saved['features'])
        if key.startswith('mock-'):
            if self.mock is None:
                self.mock={s:[] for s in SYMBOLS}
                source=Path('/Users/soobeenkim/Projects/ICAIF2026/data_preparation/mock_2026_15sessions_20260917_20261007/twelvedata_user_runs/20261008T081847404121Z_collect/inputstore/minute_ohlcv.jsonl')
                for line in source.open():
                    r=json.loads(line)
                    if r.get('status')=='success':self.mock[r['symbol']].append({k:r[k] for k in ['bar_start_utc','open','high','low','close','volume']})
            bars=self.mock
        else:
            bars={s:[] for s in SYMBOLS};folder=ROOT.parent/'DeepAries_지속개선/agent/manual_private/validation/source'
            for s in SYMBOLS:
                raw=folder/f'{key}_{s}.json'
                if raw.exists():bars[s]=json.loads(raw.read_text()).get('bars',[])
                reconstructed=ROOT.parent/'DeepAries_정렬개선_20261010/private/validation_input_minutes'/f'{s}.json'
                if not bars[s] and reconstructed.exists():
                    for row in json.loads(reconstructed.read_text())['values']:
                        t=pd.Timestamp(row['datetime']).tz_localize('America/New_York').tz_convert('UTC')
                        bars[s].append(dict(bar_start_utc=t.isoformat(),**{k:float(row[k]) for k in ['open','high','low','close','volume']}))
        features=build_partial(dict(o,aligned_expected_previous_session=prev.session_date.iloc[0]),bars,prev.close.to_numpy())
        p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(dict(signature=signature,features=features))+'\n')
        return dict(o,**features)
