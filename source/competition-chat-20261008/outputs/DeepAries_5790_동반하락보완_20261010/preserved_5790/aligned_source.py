"""Same coarse feature contract for historical fit, mock replay and live bars."""
from pathlib import Path
import sys,json,hashlib
import numpy as np,pandas as pd,joblib
ROOT=Path(__file__).resolve().parent;OLD=ROOT.parent/'DeepAries_추가개선_20261010';WS=ROOT.parents[1]
sys.path.append(str(OLD))
from features import features
SYMBOLS='AAPL MSFT NVDA INTC CRM JPM BAC GS V PYPL LLY JNJ UNH PFE TMO AMZN TSLA WMT NKE KO CAT GE BA XOM CVX GOOGL META DIS T NEE'.split()

class AlignedHead:
    def __init__(self,horizon):
        self.spec=joblib.load(ROOT/f'aligned_h{horizon}.joblib');self.model=self.spec['model']
    def predict(self,o):
        return self.model.predict(features(o['aligned_intraday'],o['joint_metadata'],o['deep_X']))*self.spec['target_scale']*self.spec['calibration_beta']/self.spec['horizon_days']

def build_feature_bars(o,bars,previous_close,previous_volume):
    """Only exact, complete30-minute source windows; never fill missing minutes."""
    deadline=pd.Timestamp(o['decision_cutoff_utc_exclusive']);execution=deadline+pd.Timedelta(minutes=20 if o['round_number']==1 else 5);anchor=execution-pd.Timedelta(minutes=30);asof=pd.Timestamp(o['as_of']);ex=np.zeros((31,6),np.float32);sources=[]
    for i,s in enumerate(SYMBOLS):
        values=bars.get(s,[])
        if not values:return dict(aligned_status='fallback',aligned_reason='missing_raw_source')
        f=pd.DataFrame(values);f['t']=pd.to_datetime(f.bar_start_utc,utc=True);f=f[(f.t+pd.Timedelta(minutes=1)<=anchor)&(f.t+pd.Timedelta(minutes=1)<=asof)].sort_values('t')
        if f.empty:return dict(aligned_status='fallback',aligned_reason='no_bar_before_anchor')
        # Select the most recent scheduled half-hour, never a shifted substitute.
        end=anchor.floor('30min')
        if o['round_number']==1:
            lastday=f.t.iloc[-1].tz_convert('America/New_York').strftime('%Y-%m-%d');end=pd.Timestamp(lastday+' 16:00',tz='America/New_York').tz_convert('UTC')
            expected_previous=o.get('aligned_expected_previous_session',o.get('daily_last_session'))
            if expected_previous and lastday!=expected_previous:return dict(aligned_status='fallback',aligned_reason='stale_previous_session')
        start=end-pd.Timedelta(minutes=30);g=f[(f.t>=start)&(f.t<end)]
        expected=pd.date_range(start,periods=30,freq='min')
        if len(g)!=30 or g.t.duplicated().any() or not np.array_equal(g.t.to_numpy(),expected.to_numpy()):return dict(aligned_status='fallback',aligned_reason='incomplete_exact_source_window')
        if end>=deadline or end>asof:return dict(aligned_status='fallback',aligned_reason='future_source_window')
        values=g[['open','high','low','close','volume']].to_numpy(float)
        if not np.isfinite(values).all() or (values[:,:4]<=0).any() or (values[:,4]<0).any() or (values[:,2]>np.minimum(values[:,0],values[:,3])).any() or (values[:,1]<np.maximum(values[:,0],values[:,3])).any():return dict(aligned_status='fallback',aligned_reason='invalid_source_ohlcv')
        op=float(g.open.iloc[0]);hi=float(g.high.max());lo=float(g.low.min());cl=float(g.close.iloc[-1]);vol=float(g.volume.sum())
        ex[i,:4]=[np.clip(cl/previous_close[i]-1,-.5,.5),np.clip(cl/op-1,-.5,.5),np.clip((hi-lo)/op,0,.5),np.clip(np.log1p(vol)/20,0,2)]
        ex[i,4]=np.clip((deadline-end).total_seconds()/3600/16,0,1);sources.append(end.isoformat())
    ex[30,4]=ex[0,4];ex[:,5]=(o['round_number']-1)/6
    if not np.isfinite(ex).all():return dict(aligned_status='fallback',aligned_reason='invalid_values')
    return dict(aligned_status='ok',aligned_intraday=ex.tolist(),aligned_source_ends_utc=sources,aligned_anchor_contract='execution_minus30minutes',aligned_volume_contract='log1p(complete30min raw share volume)/20',aligned_future_prices_used=False)

class ReplayAlignedSource:
    def __init__(self):self.cache={};self.mock=None;self.daily=pd.read_csv(OLD.parent/'DeepAries_본대회준비_20261010/agent/context/daily_history.csv')
    def enrich(self,o):
        rid=o['round_id']
        if rid in self.cache:return dict(o,**self.cache[rid])
        cached=ROOT/'private/aligned_features'/f'{rid}.json'
        past=self.daily[self.daily.session_date<o['session_date']];last=past[past.session_date==past.session_date.max()].sort_values('symbol')
        reconstructed_files=sorted((ROOT.parent/'DeepAries_정렬개선_20261010/private/validation_input_minutes').glob('*.json'))
        reconstruction=[(p.name,p.stat().st_size,p.stat().st_mtime_ns) for p in reconstructed_files] if not rid.startswith('mock-') else []
        signature=hashlib.sha256(json.dumps({**{k:o[k] for k in ['round_id','session_date','round_number','as_of','decision_cutoff_utc_exclusive']},'past_close_volume':last[['symbol','close','volume']].to_dict('records'),'feature_code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'reconstruction_version':reconstruction},sort_keys=True).encode()).hexdigest()
        if cached.exists():
            saved=json.loads(cached.read_text())
            if saved['observation_sha256']==signature:
                self.cache[rid]=saved['features'];return dict(o,**saved['features'])
        day=o['session_date'];daily=self.daily[self.daily.session_date<day];prev=daily[daily.session_date==daily.session_date.max()].set_index('symbol').reindex(SYMBOLS);bars={s:[] for s in SYMBOLS}
        if rid.startswith('mock-'):
            if self.mock is None:
                p=Path('/Users/soobeenkim/Projects/ICAIF2026/data_preparation/mock_2026_15sessions_20260917_20261007/twelvedata_user_runs/20261008T081847404121Z_collect/inputstore/minute_ohlcv.jsonl');self.mock={s:[] for s in SYMBOLS}
                with p.open() as source:
                    for line in source:
                        r=json.loads(line)
                        if r.get('status')=='success':self.mock[r['symbol']].append({k:r[k] for k in ['bar_start_utc','open','high','low','close','volume']})
            bars=self.mock
        else:
            folder=OLD.parent/'DeepAries_지속개선/agent/manual_private/validation/source'
            for s in SYMBOLS:
                p=folder/f'{rid}_{s}.json'
                if p.exists():bars[s]=json.loads(p.read_text()).get('bars',[])
                reconstructed=ROOT.parent/'DeepAries_정렬개선_20261010/private/validation_input_minutes'/f'{s}.json'
                if not bars[s] and reconstructed.exists():
                    raw=json.loads(reconstructed.read_text())
                    for v in raw['values']:
                        t=pd.Timestamp(v['datetime']).tz_localize('America/New_York').tz_convert('UTC');bars[s].append(dict(bar_start_utc=t.isoformat(),**{k:float(v[k]) for k in ['open','high','low','close','volume']}))
        result=build_feature_bars(dict(o,aligned_expected_previous_session=prev.session_date.iloc[0]),bars,prev.close.to_numpy(),prev.volume.to_numpy());self.cache[rid]=result
        if not rid.startswith('mock-'):result['aligned_input_provenance']='later reconstructed historical minute payload; original receipt and publication version unverified'
        cached.parent.mkdir(parents=True,exist_ok=True);cached.write_text(json.dumps(dict(observation_sha256=signature,features=result))+'\n')
        return dict(o,**result)
