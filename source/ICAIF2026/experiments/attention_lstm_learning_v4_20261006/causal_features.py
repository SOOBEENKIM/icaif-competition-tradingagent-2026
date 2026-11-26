"""Original v1 feature functions unchanged."""
import numpy as np
import pandas as pd

def daily_arrays(quotes, times):
    labels = np.array([x[:10] for x in times])
    days = np.unique(labels)
    result = np.full((len(days), 30, 5), np.nan)
    complete = np.zeros((len(days), 30), bool)
    for j, d in enumerate(days):
        q = quotes[labels == d]
        ok = np.isfinite(q).all(axis=(0, 2)) & (q[:, :, :4] > 0).all(axis=(0, 2)) & (q[:, :, 4] >= 0).all(axis=0)
        complete[j] = ok
        result[j, ok, 0] = q[0, ok, 0]
        result[j, ok, 1] = q[:, ok, 1].max(axis=0)
        result[j, ok, 2] = q[:, ok, 2].min(axis=0)
        result[j, ok, 3] = q[-1, ok, 3]
        result[j, ok, 4] = q[:, ok, 4].sum(axis=0)
    return days, result, complete

def features(daily, complete):
    """Every row uses only that completed session and earlier sessions."""
    o, high, low, close, volume = (daily[:, :, i] for i in range(5))
    prev_c = np.vstack([np.full((1, 30), np.nan), close[:-1]])
    prev_v = np.vstack([np.full((1, 30), np.nan), volume[:-1]])
    with np.errstate(divide='ignore', invalid='ignore'):
        ret = close / prev_c - 1
        vchange = np.log1p(volume) - np.log1p(prev_v)
        range_proxy = (high - low) / close
        trailing_v = pd.DataFrame(volume).rolling(20, min_periods=5).median().to_numpy()
        volume_proxy = volume / trailing_v - 1
        illiquidity = np.abs(ret) / (close * volume) * 1e8
    per_stock = np.stack([ret, vchange, range_proxy, volume_proxy, illiquidity], axis=-1)
    per_stock[~np.isfinite(per_stock)] = np.nan
    # Availability itself is observed when the session ends. No future fills.
    availability = np.isfinite(per_stock).all(axis=-1).astype(float)
    market_proxy = pd.DataFrame(ret).mean(axis=1).to_numpy()[:, None]
    x = np.concatenate([per_stock.reshape(len(daily), -1), market_proxy, availability], axis=1)
    x[~np.isfinite(x)] = np.nan
    return x
