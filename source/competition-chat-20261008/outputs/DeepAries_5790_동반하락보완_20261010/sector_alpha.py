"""Replace individual identifier by official sector; transferable return features."""
import numpy as np
from features import features
def sector_features(ex,meta,daily,codes):
    x=features(ex,meta,daily).copy();x[:,65]=np.asarray(codes)
    return x
