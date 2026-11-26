"""Pinned TimesFM2.5 adapter, independent channels; zero-shot and local weights only."""
import sys
import numpy as np
class TimesPipeline:
 quantiles=[None,.1,.2,.3,.4,.5,.6,.7,.8,.9]
 def __init__(self,path,source):
  sys.path.insert(0,str(source/'src'))
  import timesfm,torch
  self.torch=torch
  self.model=timesfm.TimesFM_2p5_200M_torch.from_pretrained(str(path),torch_compile=False,token=False,local_files_only=True)
  assert str(self.model.model.device)=='cpu'
  self.model.compile(timesfm.ForecastConfig(max_context=160,max_horizon=128,
   per_core_batch_size=60,normalize_inputs=True,use_continuous_quantile_head=True,
   force_flip_invariance=False,infer_is_positive=True,fix_quantile_crossing=True))
 def predict(self,arrays,prediction_length,context_length,batch_size,cross_learning):
  assert len(arrays)==30 and context_length==140 and batch_size==60 and cross_learning is False
  inputs=[a.detach().cpu().numpy()[c].copy() for a in arrays for c in range(2)]
  assert all(len(v)==140 and np.isfinite(v).all() for v in inputs)
  # Only20leading masked backend padding points; no invented trading bars or context extension.
  with self.torch.inference_mode():point,raw=self.model.forecast(horizon=prediction_length,inputs=inputs)
  assert point.shape==(60,prediction_length) and raw.shape==(60,prediction_length,10)
  raw=np.asarray(raw).reshape(30,2,prediction_length,10).transpose(0,1,3,2)
  return [self.torch.from_numpy(v.copy()) for v in raw]
