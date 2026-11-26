"""Regularized, horizon-labelled forecast; the frozen DeepAries remains a baseline."""
import numpy as np
from pathlib import Path
import json

FEATURES = ['day_return','completed_bar_return','completed_bar_range','volume_z',
            'hour_age','round_fraction'] + ['daily_metadata_' + str(i) for i in range(10)] + ['relative_day_return']

def features(ex, metadata):
    ex, metadata = np.asarray(ex, float)[:30], np.asarray(metadata, float)
    relative = ex[:, :1] - ex[:, :1].mean()
    x = np.concatenate([ex, metadata, relative, np.eye(30)], axis=1)
    if x.shape != (30, 47) or not np.isfinite(x).all():
        raise ValueError('Invalid intraday forecast features')
    return x

class IntradayHead:
    def __init__(self, path):
        self.spec = json.loads(Path(path).read_text())
        self.mean = np.asarray(self.spec['feature_mean'])
        self.scale = np.asarray(self.spec['feature_scale'])
        self.coef = np.asarray(self.spec['coefficient'])
        self.covariance = np.asarray(self.spec['target_covariance'])
        self.rmse = float(self.spec['retrospective_2025_rmse'])

    def predict(self, ex, metadata):
        x = features(ex, metadata)
        return (x - self.mean) / self.scale @ self.coef + self.spec['intercept']
