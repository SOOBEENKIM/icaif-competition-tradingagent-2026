"""Destination lookup and endpoint purging independent of model selection."""
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
def target(d,h):
    calendar=np.load(ROOT.parents[1]/'work/deeparies_joint_v2/data.npz')['days'].tolist();daymap={v:i for i,v in enumerate(calendar)};lookup={v:i for i,v in enumerate(d['times'].tolist())};days=d['days']
    if h==1:
        indices=np.minimum(np.arange(len(days))+1,len(days)-1);exists=np.arange(len(days))+1<len(days)
    else:
        indices=[]
        for day,t in zip(days,d['times']):
            k=daymap[day]+h//7;dest=calendar[k]+t[10:] if k<len(calendar) else 'unavailable';indices.append(lookup.get(dest,-1))
        indices=np.array(indices);exists=indices>=0;indices=np.maximum(indices,0)
    valid=exists&d['valid']&d['valid'][indices];end=days[indices];y=np.log(d['execution'][indices]/d['execution']);y-=y.mean(1,keepdims=True)
    return y,valid,end
