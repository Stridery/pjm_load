"""The challenge's scores: MAE, RMSE, F1 on extreme-price hours, Winkler score of the interval.

Extreme hour (challenge wording): price above the 95th or below the 5th percentile of the
prices observed during the preceding week. "Preceding week" is read here as the 168 h before
the forecast cutoff -- the most recent week a forecaster has. The organizers have not said
whether the thresholds roll per task or per day; per cutoff is the version a daily model can
reproduce, and with one task per week the two coincide.

F1 is direction-aware: a predicted spike on a true price crash is a false positive and a
false negative, not a hit.
"""

import numpy as np

from comp import config as C


def extreme_labels(values, past):
    """+1 above the past week's q95, -1 below its q05, 0 otherwise. values (N, H), past (N, 168)."""
    lo = np.quantile(past, 0.05, axis=1, keepdims=True)
    hi = np.quantile(past, 0.95, axis=1, keepdims=True)
    return np.where(values > hi, 1, np.where(values < lo, -1, 0))


def extreme_f1(y, pred, past):
    t, p = extreme_labels(y, past), extreme_labels(pred, past)
    tp = np.sum((t != 0) & (p == t))
    fp = np.sum((p != 0) & (p != t))
    fn = np.sum((t != 0) & (p != t))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return f1, prec, rec, int(np.sum(t != 0))


def winkler(y, lo, hi, alpha=C.PI_ALPHA):
    width = hi - lo
    pen = (2 / alpha) * (np.clip(lo - y, 0, None) + np.clip(y - hi, 0, None))
    return float(np.mean(width + pen))


def score(y, pred, past, lo=None, hi=None):
    err = pred - y
    f1, prec, rec, n_ext = extreme_f1(y, pred, past)
    out = {'MAE': float(np.mean(np.abs(err))),
           'RMSE': float(np.sqrt(np.mean(err ** 2))),
           'ME': float(np.mean(err)),
           'F1_ext': float(f1), 'prec_ext': float(prec), 'rec_ext': float(rec),
           'n_ext': n_ext}
    # Day 1 vs day 2 of the horizon: the second day should be harder; if it is not, something
    # in the window construction is off.
    out['MAE_d1'] = float(np.mean(np.abs(err[:, :24])))
    out['MAE_d2'] = float(np.mean(np.abs(err[:, 24:])))
    if lo is not None:
        out['Winkler'] = winkler(y, lo, hi)
        out['coverage'] = float(np.mean((y >= lo) & (y <= hi)))
        out['PI_width'] = float(np.mean(hi - lo))
    return out
