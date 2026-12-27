"""90 % prediction intervals from validation residuals (split-conformal style, first version).

Bounds = point forecast + empirical alpha/2 and 1-alpha/2 quantiles of (y - prediction) on
validation, grouped by CLOCK HOUR (both forecast days pooled: ~2 x 70 residuals per hour). Per
clock hour because the error scale differs a lot between the solar trough and the evening ramp;
pooled over the two days because 70 points per step makes a 5 % quantile mostly noise.

Scored honestly by 2-fold cross-fitting: each half of the validation days gets bounds
calibrated on the other half, so the reported coverage and Winkler score are out-of-sample.
A submission uses bounds calibrated on all of validation.
"""

import numpy as np

from comp import config as C

_HOUR = np.arange(C.HORIZON) % 24


def calibrate(y, pred, alpha=C.PI_ALPHA):
    """(lo_off, hi_off), each (48,): residual quantiles per clock hour, laid out per step."""
    res = y - pred
    lo, hi = np.empty(24), np.empty(24)
    for h in range(24):
        r = res[:, _HOUR == h].ravel()
        lo[h], hi[h] = np.quantile(r, alpha / 2), np.quantile(r, 1 - alpha / 2)
    return lo[_HOUR], hi[_HOUR]


def apply(pred, offsets):
    lo_off, hi_off = offsets
    return pred + lo_off, pred + hi_off


def cross_fit(y, pred, alpha=C.PI_ALPHA):
    """(lo, hi) for every validation sample, each half calibrated on the other half."""
    n = len(y)
    halves = (np.arange(n) < n // 2), (np.arange(n) >= n // 2)
    lo, hi = np.empty_like(pred), np.empty_like(pred)
    for this, other in (halves, halves[::-1]):
        lo[this], hi[this] = apply(pred[this], calibrate(y[other], pred[other], alpha))
    return lo, hi
