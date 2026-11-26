"""One registered D information-time correction. Preserve originalderiveddata.
Recompute ONLY original10 feature definitions from cached sources, then conservative asofgate.
Monthly factor availability is a registered monthend+45 assumption, not vintage certification.
"""
from pathlib import Path
import json,time,hashlib
import numpy as np,pandas as pd
H=Path(__file__).resolve().parent
start=time.monotonic();source=(H/'prepare_data.py').read_text();prefix=source.split('g=pd.read_excel',1)[0]
assert 'np.savez' not in prefix
scope={'__file__':str(H/'prepare_data.py'),'__name__':'_targeted_factor_features'};exec(compile(prefix,'original10featuredefinitions','exec'),scope)
index=scope['fullclose'].index;original_features=scope['features'];availability=(index+pd.offsets.MonthEnd(0)+pd.Timedelta(days=45)).to_numpy(dtype='datetime64[ns]');z=np.load(H/'features.npz');payload={k:z[k].copy() for k in z.files};obsdates=[];selecteddates=[];availabledates=[]
for j,day in enumerate(z['days']):
 t=index.get_loc(pd.Timestamp(str(day)));observations=np.arange(t-63,t);selected=np.searchsorted(availability,index[observations].to_numpy(dtype='datetime64[ns]'),side='right')-1
 assert (selected>=0).all()
 payload['asset'][j,:,:,1:]=original_features[selected].astype(np.float32)
 payload['valid'][j]=bool(payload['valid'][j] and np.isfinite(payload['asset'][j]).all())
 assert (availability[selected]<=index[observations].to_numpy(dtype='datetime64[ns]')).all()
 assert (index[selected]<index[observations]).all()
 obsdates.append(index[observations].strftime('%Y-%m-%d').to_numpy(dtype=str));selecteddates.append(index[selected].strftime('%Y-%m-%d').to_numpy(dtype=str));availabledates.append(availability[selected].astype('datetime64[D]').astype(str))
np.savez_compressed(H/'features_factor_asof.npz',**payload)
np.savez_compressed(H/'factor_availability_map.npz',context_observation_dates=np.asarray(obsdates),feature_economic_dates=np.asarray(selecteddates),assumed_available_dates=np.asarray(availabledates),decision_days=z['days'])
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
y=np.load(H/'labels.npz');days=z['days'];end=np.concatenate([days[1:],['9999-12-31']]);mask=(days>='2021-01-01')&(days<='2023-12-31')&(end<='2023-12-31')&payload['valid']&np.isfinite(y['target1']).all(axis=1)
report={'source_original_feature_definitions_sha256':sha(H/'prepare_data.py'),'source_original_features_sha256':sha(H/'features.npz'),'corrected_features_sha256':sha(H/'features_factor_asof.npz'),'availability_map_sha256':sha(H/'factor_availability_map.npz'),'asset_tensor_shape':list(payload['asset'].shape),'valid_by_year':{str(yr):int(payload['valid'][np.char.startswith(days,str(yr))].sum()) for yr in range(2021,2026)},'actual_D2021_2023_train_rows':int(mask.sum()),'feature_names_unchanged':True,'mom756_preserved':True,'R1_history_channel_unchanged':bool(np.array_equal(payload['asset'][:,:,:,0],z['asset'][:,:,:,0],equal_nan=True)),'other_model_inputs_unchanged':all(np.array_equal(payload[k],z[k],equal_nan=True) for k in ['market','stable_macro','stable_corporate','history','lastclose']),'all_assumed_available_dates_before_context_observation':True,'availability_assumption':'monthend(economicdate)+45calendar days; latest eligible complete originalfeaturevector at each historicalcontextdate','vintage':'latest revised factors, not certifiedpointintime','example2024Jan2':{'context_end':str(obsdates[list(days).index('2024-01-02')][-1]),'feature_economicdate':str(selecteddates[list(days).index('2024-01-02')][-1]),'assumed_available_at':str(availabledates[list(days).index('2024-01-02')][-1])},'seconds':time.monotonic()-start}
(H/'factor_availability_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print(json.dumps(report,ensure_ascii=False,indent=2))
