"""Causal daily features; forecasts never load this script's separate label file."""
from pathlib import Path
import sys,json,hashlib,zipfile,io,datetime
import numpy as np,pandas as pd
H=Path(__file__).resolve().parent;R=H.parents[1];sys.path.insert(0,str(H/'deps'))
def out(name,x): (H/name).write_text(json.dumps(x,ensure_ascii=False,indent=2,default=str)+'\n')
def yahoo(name,field='close'):
 z=json.loads((H/'history'/f'{name}.json').read_text())['chart']['result'][0]
 dates=pd.to_datetime(z['timestamp'],unit='s',utc=True).tz_convert('America/New_York').normalize().tz_localize(None)
 return pd.Series(z['indicators']['quote'][0][field],index=dates,dtype=float)
syms=json.loads((R/'vendor/starter-kit/schedule.json').read_text())['symbols'];raw=pd.read_parquet(R/'data/raw/hourly_market_data_2021_2026.parquet');raw=raw.sort_values('timestamp_et')
cfg=json.loads((R/'experiments/model_comparison_v1_20261003/config.json').read_text());days=pd.DatetimeIndex(sorted(raw.trading_date.unique()));early=set(cfg['early_close_dates']);cols=['open','high','low','close','volume'];grid=pd.DatetimeIndex([pd.Timestamp(str(d.date())+' '+t) for d in days for t in cfg['core_labels'] if str(d.date()) not in early or t<'13:00'])
quotes=np.stack([raw.pivot(index='timestamp_et',columns='ticker',values=f).reindex(index=grid,columns=syms).to_numpy(float) for f in cols],axis=-1)
# Daily close is last observed COMPLETED regular research bar. No invented16:00 row.
reg=raw[raw.timestamp_et.dt.strftime('%H:%M').isin(cfg['core_labels'])].copy();reg=reg[~reg.trading_date.dt.strftime('%Y-%m-%d').isin(early)|(reg.timestamp_et.dt.strftime('%H:%M')<'13:00')]
closing=reg.groupby(['trading_date','ticker']).tail(1).pivot(index='trading_date',columns='ticker',values='close').reindex(index=days,columns=syms)
opening=raw[raw.timestamp_et.dt.strftime('%H:%M')=='09:30'].pivot(index='trading_date',columns='ticker',values='open').reindex(index=days,columns=syms)
preclose=pd.concat({s:yahoo(s) for s in syms},axis=1);preopen=pd.concat({s:yahoo(s,'open') for s in syms},axis=1)
anchors={}
for s in ['GE','T']:
 y=json.loads((H/'history'/(s+'_unit_anchor.json')).read_text())['chart']['result'][0]['indicators']['quote'][0]['close'][0];factor=float(closing.loc[days[0],s]/y);preclose[s]*=factor;preopen[s]*=factor;anchors[s]=factor
fullclose=pd.concat([preclose,closing]);fullopen=pd.concat([preopen,opening]);fullclose=fullclose[~fullclose.index.duplicated(keep='last')].sort_index();fullopen=fullopen.reindex(fullclose.index)
missing=fullclose.isna();filled=fullclose.ffill(limit=1);filledopen=fullopen.ffill(limit=1);ret=filled.pct_change(fill_method=None);r1=(filledopen.shift(-1)/filledopen-1).shift(1) # At index t: open_(t-1)->open_t is fully known aftertR1.
with zipfile.ZipFile(H/'history/ff3_daily.zip') as z: txt=z.read(z.namelist()[0]).decode()
lines=[x for x in txt.splitlines() if x.split(',')[0].strip().isdigit() and len(x.split(',')[0].strip())==8]
ff=pd.read_csv(io.StringIO('\n'.join(lines)),header=None,names=['date','Mkt','SMB','HML','RF']);ff.index=pd.to_datetime(ff.pop('date').astype(str),format='%Y%m%d');ff=ff/100.;ff=ff.reindex(fullclose.index)
features=np.full((len(fullclose),30,10),np.nan)
excess=ret.sub(ff.RF,axis=0);wealth=(1+excess).cumprod()
for a,k in enumerate([21,126,252,756]):features[:,:,a]=(wealth/wealth.shift(k)-1).to_numpy()
features[:,:,4]=features[:,:,1]-pd.DataFrame(features[:,:,1],index=filled.index).shift(126).to_numpy()
excess=ret.sub(ff.RF,axis=0);features[:,:,5]=excess.rolling(21,min_periods=21).std().to_numpy();features[:,:,6]=excess.rolling(21,min_periods=21).max().to_numpy()
for t in range(252,len(filled)):
 f=ff[['Mkt','SMB','HML']].iloc[t-251:t+1].to_numpy();y=excess.iloc[t-251:t+1].to_numpy()
 if not np.isfinite(f).all() or not np.isfinite(y).all():continue
 A=np.column_stack([np.ones(252),f]);b=np.linalg.lstsq(A,y,rcond=None)[0];b1=np.linalg.lstsq(A[:,:2],y,rcond=None)[0][1];features[t,:,7]=b1;features[t,:,8]=b1**2;features[t,:,9]=(y-A@b).std(axis=0,ddof=1)
g=pd.read_excel(H/'history/goyal.xlsx',sheet_name='Monthly');g=g[g.yyyymm.between(201601,202512)].copy();g['d/p']=np.log(g.D12/g.Index);g['e/p']=np.log(g.E12/g.Index);g['tms']=g.lty-g.tbl;g['dfy']=g.BAA-g.AAA;g['available_at']=(pd.to_datetime(g.yyyymm.astype(str),format='%Y%m')+pd.offsets.MonthEnd(0)+pd.Timedelta(days=45)).astype('datetime64[ns]')
names=['tbl','d/p','e/p','b/m','tms','dfy','ntis','svar'];mac=pd.merge_asof(pd.DataFrame({'date':fullclose.index}),g[['available_at']+names].sort_values('available_at'),left_on='date',right_on='available_at',direction='backward');m=mac[names].to_numpy(float)
levels=pd.concat({n:yahoo(n) for n in ['SPY','UUP','VIX','GLD']},axis=1).reindex(fullclose.index).ffill(limit=3);levels['termspread']=mac['tms'].to_numpy();levels=levels[['SPY','UUP','termspread','VIX','GLD']]
# termspread may be negative: signed difference, never log of negativevalue.
z=(levels-levels.rolling(120,min_periods=60).mean())/levels.rolling(120,min_periods=60).std();delta=np.log(levels[['SPY','UUP','VIX','GLD']]).diff();delta['termspread']=levels.termspread.diff();dm=np.column_stack([z.to_numpy(),delta[['SPY','UUP','termspread','VIX','GLD']].to_numpy()]);dm=np.nan_to_num(dm,nan=0.,posinf=0.,neginf=0.)
# Recursive FILTER, no smoother. Q/R fixed before any2024results.
betas=np.zeros((len(filled),30,10));b=np.zeros((30,10));P=np.repeat(np.eye(10)[None],30,axis=0)*.1
for t in range(1,len(filled)):
 x=dm[t];yy=np.log(filled.iloc[t].to_numpy()/filled.iloc[t-1].to_numpy());P+=np.eye(10)[None]*1e-5;px=np.einsum('aij,j->ai',P,x);den=np.einsum('ai,i->a',px,x)+.01;gain=px/den[:,None];res=yy-b@x;ok=np.isfinite(res);b[ok]+=gain[ok]*res[ok,None];P[ok]-=np.einsum('ai,aj->aij',gain[ok],px[ok]);betas[t]=b
pricez=(filled-filled.rolling(120,min_periods=60).mean())/filled.rolling(120,min_periods=60).std();logret=np.log(filled/filled.shift(1))
asset=np.full((len(days),63,30,11),np.nan,dtype=np.float32);market=np.full((len(days),63,8),np.nan,dtype=np.float32);sm=np.zeros((len(days),10),np.float32);sc=np.zeros((len(days),30,12),np.float32);history=np.full((len(days),120,30),np.nan,np.float32);valid=np.zeros(len(days),bool)
for j,d in enumerate(days):
 t=fullclose.index.get_loc(d);idx=np.arange(t-63,t);asset[j]=np.concatenate([r1.iloc[idx].to_numpy()[:,:,None],features[idx]],axis=-1);market[j]=m[idx];sm[j]=dm[t-1];sc[j]=np.column_stack([betas[t-1],pricez.iloc[t-1].to_numpy(),logret.iloc[t-1].to_numpy()]);history[j]=r1.iloc[t-120:t].to_numpy();valid[j]=np.isfinite(asset[j]).all() and np.isfinite(market[j]).all() and np.isfinite(sc[j]).all() and np.isfinite(history[j]).all()
op=opening.to_numpy();target1=np.full_like(op,np.nan);target1[:-1]=op[1:]/op[:-1]-1;path=np.full((len(days),20,30),np.nan)
for j in range(len(days)-20):path[j]=np.log(op[j+1:j+21]/op[j:j+20])
valid[0]=False # unitanchor unavailableuntilfirstJan4completedclose
np.savez_compressed(H/'features.npz',days=days.strftime('%Y-%m-%d').to_numpy(dtype=str),symbols=np.array(syms),asset=asset,market=market,stable_macro=sm,stable_corporate=sc,history=history,valid=valid,lastclose=closing.ffill(limit=1).shift(1).to_numpy())
np.savez_compressed(H/'labels.npz',target1=target1,path=path)
np.savez_compressed(H/'quotes.npz',times=grid.astype(str).to_numpy(dtype=str),symbols=np.array(syms),quotes=quotes)
windows={}
for yr in [2024,2025]:
 yd=days[days.year==yr];windows[str(yr)+'_annual']=yd.strftime('%Y-%m-%d').tolist()
 for month in [1,4,7,10]:windows[f'{yr}_{month:02}']=yd[yd.month==month][:15].strftime('%Y-%m-%d').tolist()
out('evaluation_windows.json',windows)
audit={'raw_sha256':hashlib.sha256((R/'data/raw/hourly_market_data_2021_2026.parquet').read_bytes()).hexdigest(),'symbols':syms,'days':len(days),'history_unit_anchors':anchors,'anchor_available_after':'2021-01-04 completedclose, Jan4row excluded','history_days':len(preclose),'valid_days_by_year':{str(y):int(valid[days.year==y].sum()) for y in range(2021,2026)},'without_history_756_feature_plus63_context_eligible_train':max(0,753-756-63),'train_labels_1':int(np.isfinite(target1[days.year<2024]).all(axis=1).sum()),'train_labels_20':int(np.isfinite(path[:734]).all(axis=(1,2)).sum()),'missing_daily_close_cells':int(missing.loc[days].to_numpy().sum()),'historical_close_policy':'Yahoo split-adjusted quoteclose; noadjclose/dividend adjustment; rawprovidedclose retained; splice no future price rescaling','corporate_action_observation':'NVDA2024/TSLA2022/AMZN2022/GOOGL2022 no rawsplitjump; researchassumeprices splitadjusted, constant syntheticshareunits; dividendpolicy unverified','feature_missing_policy':'past-only forwardcarry maximum1day, nofuturebackfill; masklogged; price execution neverimputed','macro_vintage':'Latest revised history; monthly conservative45days aftermonthend, notcertified pointintime','STABLE_variant':'SPY market, UUP dollar ETF, GLD gold ETF, VIX; daily FRED acquisition404 -> lagged Goyalmonthlytermspread; rolling120z levels+logdiff only, noadditionalrawlevels exceptsignedtermspread','feature_names':['mom21','mom126','mom252','mom756','chmom126','retvol21','maxret21','beta252','betasq','idiovol_ff3_252'],'diffolio_macro':names,'kalman':{'Q':1e-5,'R':.01,'P0':.1,'filter_only':True},'R1_latest_return':'open_(d-2) toopen_(d-1)','price_completion':'ETbarstart+60researchassumption; finalclose regularlastobservedbar proxy; officialclose valuationtimestamp16:00or13:00, quote sourcekept','financial_llm':0}
out('data_contract.json',audit);print(json.dumps(audit,indent=2))
