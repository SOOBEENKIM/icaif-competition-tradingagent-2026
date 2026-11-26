"""Separate native ranking runtime from the PyTorch/OpenMP process on macOS."""
import sys,json,hashlib
import numpy as np
from rank_tree import RankTree,standardized
model=RankTree(int(sys.argv[1]))
for line in sys.stdin:
    message=json.loads(line);x=np.array(message['features'],dtype='float32')
    if x.shape!=(30,95) or not np.isfinite(x).all():raise ValueError('Invalid ranking input')
    score=model.model.predict(x);p=standardized(score)*model.spec['oos_calibration_beta']
    print(json.dumps(dict(input_identity=message['input_identity'],prediction=p.tolist())),flush=True)
