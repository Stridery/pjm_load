"""Prediction interval calibration via Locally-Normalized Conformalized Quantile Regression.

Because 90% Winkler Score equals 20 * (Pinball_0.05(y, L) + Pinball_0.95(y, U)), directly
optimizing the normalized CQR multipliers on Rolling OOF residuals minimizes Winkler Score
exact to the competition metric.

Supports 6 calibration modes:
  1. raw                 : uncalibrated [q05, q95]
  2. sym_horizon         : [q05 - Q*s, q95 + Q*s], separate Q for Day+1 / Day+2
  3. asym_horizon        : [q05 - Q_lo*s, q95 + Q_hi*s], separate (Q_lo, Q_hi) per horizon
  4. asym_regime         : (Q_lo, Q_hi) per (horizon, 3 diurnal regimes)
  5. asym_horizon_winter : asymmetric per-horizon calibration with mild winter weighting
  6. rolling_asym        : strictly causal trailing-window (last 24 origins) asymmetric CQR
"""

import numpy as np
from scipy.optimize import minimize_scalar

from comp import config as C


def hour_to_regime(hours):
    """Map clock hour 0..23 -> 0 (Overnight), 1 (Daytime solar), 2 (Evening peak)."""
    h = np.asarray(hours, dtype='int64')
    reg = np.ones(len(h), dtype='int64')
    reg[np.isin(h, list(C.OVERNIGHT_HOURS))] = 0
    reg[np.isin(h, list(C.EVENING_HOURS))] = 2
    return reg


def _scale_width(q05, q95, s_min=0.10):
    return np.maximum(q95 - q05, s_min)


def _fit_sym_q(y, q05, q95, pt, alpha=C.PI_ALPHA, weights=None, s_min=0.10):
    s = _scale_width(q05, q95, s_min=s_min)
    w = np.ones_like(y) if weights is None else np.asarray(weights, dtype='float64')
    w = w / np.mean(w)

    def obj(q):
        lo = np.minimum(q05 - q * s, pt)
        hi = np.maximum(q95 + q * s, pt)
        pen = (2.0 / alpha) * (np.clip(lo - y, 0.0, None) + np.clip(y - hi, 0.0, None))
        return float(np.mean(w * ((hi - lo) + pen)))

    res = minimize_scalar(obj, bounds=(-0.6, 1.5), method='bounded')
    return float(res.x)


def _fit_asym_q(y, q05, q95, pt, alpha=C.PI_ALPHA, weights=None, s_min=0.10):
    s = _scale_width(q05, q95, s_min=s_min)
    w = np.ones_like(y) if weights is None else np.asarray(weights, dtype='float64')
    w = w / np.mean(w)
    inv_a = 2.0 / alpha

    def obj_lo(q_lo):
        lo = np.minimum(q05 - q_lo * s, pt)
        return float(np.mean(w * ((pt - lo) + inv_a * np.clip(lo - y, 0.0, None))))

    def obj_hi(q_hi):
        hi = np.maximum(q95 + q_hi * s, pt)
        return float(np.mean(w * ((hi - pt) + inv_a * np.clip(y - hi, 0.0, None))))

    r_lo = minimize_scalar(obj_lo, bounds=(-0.6, 1.8), method='bounded')
    r_hi = minimize_scalar(obj_hi, bounds=(-0.6, 1.8), method='bounded')
    return float(r_lo.x), float(r_hi.x)


class NormalizedCQR:
    """Fits and applies locally-normalized CQR multipliers on (q05, q95, point)."""

    def __init__(self, mode='sym_horizon', alpha=C.PI_ALPHA, s_min=0.10):
        self.mode = mode
        self.alpha = alpha
        self.s_min = s_min
        self.params = {}

    def fit(self, df):
        y = df['y'].to_numpy(dtype='float64')
        pt = df['pred'].to_numpy(dtype='float64')
        q05 = df['q05'].to_numpy(dtype='float64')
        q95 = df['q95'].to_numpy(dtype='float64')
        hday = df['horizon_day'].to_numpy(dtype='int64')
        reg = hour_to_regime(df['hour'].to_numpy())

        w_all = None
        if self.mode == 'asym_horizon_winter':
            is_win = df['origin_week'].isin(C.WINTER_WEEKS).to_numpy(dtype='float64')
            w_all = 1.0 + 1.5 * is_win

        self.params = {}
        if self.mode == 'raw':
            return self

        for d in C.HORIZONS:
            md = hday == d
            if not md.any():
                continue
            wd = None if w_all is None else w_all[md]
            if self.mode == 'sym_horizon':
                q = _fit_sym_q(y[md], q05[md], q95[md], pt[md], self.alpha, wd, self.s_min)
                self.params[d] = (q, q)
            elif self.mode in ('asym_horizon', 'asym_horizon_winter', 'rolling_asym'):
                self.params[d] = _fit_asym_q(y[md], q05[md], q95[md], pt[md], self.alpha, wd, self.s_min)
            elif self.mode == 'asym_regime':
                fallback = _fit_asym_q(y[md], q05[md], q95[md], pt[md], self.alpha, wd, self.s_min)
                self.params[d] = {'_default': fallback}
                for r in (0, 1, 2):
                    mr = md & (reg == r)
                    if mr.sum() >= 60:
                        self.params[d][r] = _fit_asym_q(
                            y[mr], q05[mr], q95[mr], pt[mr], self.alpha,
                            None if w_all is None else w_all[mr], self.s_min
                        )
                    else:
                        self.params[d][r] = fallback
            else:
                raise ValueError(f"Unknown CQR mode: {self.mode}")
        return self

    def apply(self, df):
        pt = df['pred'].to_numpy(dtype='float64')
        q05 = df['q05'].to_numpy(dtype='float64')
        q95 = df['q95'].to_numpy(dtype='float64')
        if self.mode == 'raw':
            return np.minimum(q05, pt), np.maximum(q95, pt)

        s = _scale_width(q05, q95, s_min=self.s_min)
        hday = df['horizon_day'].to_numpy(dtype='int64')
        reg = hour_to_regime(df['hour'].to_numpy())
        lo = q05.copy()
        hi = q95.copy()

        for d in C.HORIZONS:
            md = hday == d
            if not md.any() or d not in self.params:
                continue
            if self.mode == 'asym_regime':
                for r in (0, 1, 2):
                    mr = md & (reg == r)
                    if not mr.any():
                        continue
                    q_lo, q_hi = self.params[d][r]
                    lo[mr] = q05[mr] - q_lo * s[mr]
                    hi[mr] = q95[mr] + q_hi * s[mr]
            else:
                q_lo, q_hi = self.params[d]
                lo[md] = q05[md] - q_lo * s[md]
                hi[md] = q95[md] + q_hi * s[md]

        return np.minimum(lo, pt), np.maximum(hi, pt)


def cross_fit_cqr(oof_df, mode='sym_horizon', n_blocks=5, alpha=C.PI_ALPHA):
    """Strictly out-of-sample CQR evaluation on Rolling OOF."""
    origins = np.sort(oof_df['origin_t'].unique())
    out = oof_df.copy()
    lo_all = np.empty(len(oof_df), dtype='float64')
    hi_all = np.empty(len(oof_df), dtype='float64')

    if mode == 'rolling_asym':
        # Strictly causal trailing window (last 24 origins) for each origin; earliest 10 use
        # block cross-fit fallback so all 52 origins remain directly comparable.
        for i, orig in enumerate(origins):
            is_val = (oof_df['origin_t'] == orig).to_numpy()
            if i >= 12:
                hist_orig = origins[max(0, i - 24):i]
                cal_df = oof_df.loc[oof_df['origin_t'].isin(hist_orig)]
            else:
                # Avoid peeking at adjacent weeks; use remaining origins far from i
                far_orig = origins[i + 6:]
                cal_df = oof_df.loc[oof_df['origin_t'].isin(far_orig)]
            cal = NormalizedCQR(mode='asym_horizon', alpha=alpha).fit(cal_df)
            lo_b, hi_b = cal.apply(oof_df.loc[is_val])
            lo_all[is_val] = lo_b
            hi_all[is_val] = hi_b
    else:
        blocks = np.array_split(origins, n_blocks)
        for blk in blocks:
            is_val = oof_df['origin_t'].isin(blk).to_numpy()
            cal = NormalizedCQR(mode=mode, alpha=alpha).fit(oof_df.loc[~is_val])
            lo_b, hi_b = cal.apply(oof_df.loc[is_val])
            lo_all[is_val] = lo_b
            hi_all[is_val] = hi_b

    out['lo'] = lo_all
    out['hi'] = hi_all
    return out
