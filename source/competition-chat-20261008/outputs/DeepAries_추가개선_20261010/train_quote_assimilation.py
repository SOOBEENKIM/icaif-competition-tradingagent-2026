"""Learn price pass-through from causal2024 forecast errors, not2026 outcomes."""
from pathlib import Path
import sys,json
import numpy as np,torch
from sklearn.linear_model import Ridge
ROOT=Path(__file__).resolve().parent;WS=ROOT.parents[1];PREP=ROOT.parent/'DeepAries_본대회준비_20261010';sys.path.insert(0,str(PREP/'agent'))
from model import Encoder
torch.set_num_threads(4)
def main():
 d=np.load(WS/'work/deeparies_joint_v2/data.npz');spec=json.loads((ROOT/'anchor_training/rank_encoder_training.json').read_text());setting=spec['selection'];m=Encoder();m.load_state_dict(torch.load(ROOT/'anchor_training'/f"rank_pre_w{setting['rank_weight']}_e{setting['epoch']}.pt",weights_only=True));m.eval();forecast=[]
 with torch.no_grad():
  for i in torch.arange(len(d['days'])).split(48):forecast.append(m(torch.from_numpy(d['X'][i]),torch.from_numpy(d['meta'][i]))[1].numpy())
 prediction=np.concatenate(forecast);first=np.searchsorted(d['day_index'],np.arange(len(d['days'])));previous=np.vstack([d['close'][:1],d['close'][:-1]]);output=[]
 for h,k in [(1,0),(5,1),(20,2)]:
  ids=[i for i in d['events'] if d['days'][d['day_index'][i]]>='2024-01-01' and d['day_index'][i]+h<len(d['days']) and d['days'][d['day_index'][i]+h]<'2025-01-01' and d['valid'][i] and d['valid'][first[d['day_index'][i]+h]]];di=d['day_index'][ids]
  x=np.log(d['known'][ids]/previous[di]);market=np.broadcast_to(x.mean(1,keepdims=True),x.shape);design=np.stack([x,market],axis=-1).reshape(-1,2);actual=np.log(d['opening'][first[di+h]]/d['known'][ids]);residual=actual-prediction[di,:,k]*np.sqrt(h)
  # Ridge shrinks weak price innovations. Bounds encode a declared pass-through
  # range; they never depend on mock-period returns or a particular stock.
  fit=Ridge(alpha=.1,fit_intercept=False).fit(design,residual.ravel());coef=np.clip(fit.coef_,-.5,.5)
  output.append(dict(horizon_days=h,asset_quote_coefficient=float(coef[0]),market_quote_coefficient=float(coef[1]),raw_coefficients=fit.coef_.tolist(),ridge_alpha=.1,fit_period='2024 only; underlying encoder fit2021-2023',last_target=str(max(d['days'][di+h])),events=len(ids),forecast_warmstart=str(ROOT/'anchor_training'/f"rank_pre_w{setting['rank_weight']}_e{setting['epoch']}.pt"),training_hourly_grid_proxy=True,uses_2026_targets=False))
 (ROOT/'quote_assimilation.json').write_text(json.dumps(output,indent=2)+'\n');print('Historical quote-assimilation coefficients fitted',flush=True)
if __name__=='__main__':main()
