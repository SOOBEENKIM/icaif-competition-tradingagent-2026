from pathlib import Path
import sys,json,numpy as np,pandas as pd,torch
H=Path(__file__).resolve().parent;R=H.parents[1];A=R/'outputs/ICAIF2026_모의대회/agent';sys.path.insert(0,str(A))
import replay
from policy import SYMBOLS
from model import Encoder

def metadata(C,t):
 m=np.zeros((30,10),np.float32);lr=np.diff(np.log(C),axis=0)
 for k,h in enumerate((5,20,60,126)):
  mo=np.log(C[t-1]/C[t-1-h]);m[:,k]=np.clip(mo,-1,1);m[:,k+4]=np.clip(mo-mo.mean(),-1,1)
 m[:,8]=lr[t-21:t-1].std(0)*np.sqrt(20);m[:,9]=C[t-1]/C[t-60:t].max(0)-1
 return m

def prepare(seed):
 replay.OUT=H/'mock';scenarios,e,c,snaps=replay.load_data()
 frames={s:pd.read_csv(R/f'work/twelve_mock/icaif2026_validation_raw_twelve/{s}_1day_eligible.csv',index_col=0).close for s in SYMBOLS};panel=pd.DataFrame(frames).sort_index();C=panel.to_numpy(float)
 model=Encoder();model.load_state_dict(torch.load(H/f'fits/forecast_{seed}/checkpoint.pt',weights_only=False)['state_dict']);model.eval();cache={}
 with torch.no_grad():
  for o in snaps.values():
   day=o['session_date']
   if day not in cache:
    t=panel.index.get_loc(day);m=metadata(C,t);x=torch.tensor(o['deep_X'],dtype=torch.float32)[None];enc,pred=model(x,torch.from_numpy(m)[None]);cache[day]=dict(encoded=enc[0].numpy(),forecasts=pred[0].numpy(),meta=m)
   o['joint_metadata']=cache[day]['meta'].tolist()
 torch.save(cache,H/f'fits/forecast_{seed}/mock_features.pt')
 replay.dump(H/'mock/snapshots.json',snaps)
 for day in [min(cache),max(cache)]:
  y=cache[day]['forecasts'][:,2]*np.sqrt(20);ix=np.argsort(y)[-8:][::-1];print(day,[(SYMBOLS[i],round(float(y[i]),4)) for i in ix])
 return scenarios,e,c,snaps,cache
if __name__=='__main__':torch.set_num_threads(4);prepare(20261010)
