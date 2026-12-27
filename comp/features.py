"""Samples: one per midnight cutoff c, built from ONE window of rows c-168 .. c+47.

3D (nets), (N, 216, C), channels in config.CHANNELS order:
    numeric   lmp, fuel_price, load_local, load_system, solar_local, solar_system   standardized
    calendar  hour, day-of-week, weekend, week-of-year                              as-is
    flag      is_future (0 for the 168 past steps, 1 for the 48 forecast steps)
  In the forecast steps lmp is set to 0 (the training mean, after scaling) and fuel_price is
  carried forward from the last known hour: neither is given for the horizon. Every channel
  is time-varying, so n_static = 0 and the nets have no static skip.

2D (trees), one row per sample, raw values (trees are scale-invariant):
    {ch}_p0..p167   past window of every numeric channel
    {ch}_f0..f47    forecast-step values of the four known-future channels
    d1_/d2_ dow_sin, dow_cos, is_weekend   the two forecast days' calendar
    woy_sin, woy_cos                       season at the cutoff
  Hour-of-day needs no column: there is one booster per forecast step.

Both views come from the same index arithmetic, so they carry the same information.
"""

import numpy as np
import pandas as pd

from comp import config as C

_STEPS = np.arange(-C.LOOKBACK, C.HORIZON)          # window offsets relative to the cutoff
_NUM_IDX = [C.CHANNELS.index(c) for c in C.NUMERIC]
_LMP = C.CHANNELS.index('lmp')
_FUEL = C.CHANNELS.index('fuel_price')
_FLAG = C.CHANNELS.index('is_future')


# --- Cutoffs and split -----------------------------------------------------------------------

def cutoffs(n_rows, labelled=True):
    """Every midnight with a full lookback before it (and, if `labelled`, a full 48 h target)."""
    last = n_rows - C.HORIZON if labelled else n_rows
    return np.array([c for c in range(C.LOOKBACK, last + 1, 24)])


def val_start(n_labelled):
    """First hour of the validation period: the start of the last VAL_DAYS days."""
    return (n_labelled // 24 - C.VAL_DAYS) * 24


def split(cuts, n_labelled):
    """(train_pos, val_pos). Train targets end before validation starts, so no val label is
    ever trained on; val lookbacks may reach back into train, which is not a leak."""
    vs = val_start(n_labelled)
    train = np.where(cuts + C.HORIZON <= vs)[0]
    val = np.where(cuts >= vs)[0]
    return train, val


# --- Scaling ---------------------------------------------------------------------------------

def fit_scaler(df, fit_end):
    """Per-channel mean / std of the numeric channels over rows [0, fit_end)."""
    v = df[C.NUMERIC].to_numpy()[:fit_end]
    return {'mean': v.mean(axis=0), 'std': v.std(axis=0)}


# --- Builders --------------------------------------------------------------------------------

def residual_baseline(lmp_past):
    """(N, 168) raw lmp -> (N, 48): mean of the 7 past days at each clock hour, both days.

    The window starts at a midnight, so position k is clock hour k % 24 and [:, h::24] is the
    seven values for hour h.
    """
    day = np.stack([lmp_past[:, h::24].mean(axis=1) for h in range(24)], axis=1)
    return np.tile(day, (1, C.HORIZON // 24))


def build(df, cuts, scaler):
    """Every view of the samples at cutoffs `cuts`.

    Returns a dict:
      X3    (N, 216, C) float32   nets
      X2    DataFrame (N, ~1208)  trees
      y     (N, 48)  raw lmp      NaN where the target is beyond the data (a submission)
      base  (N, 48)  raw lmp      residual baseline
      past  (N, 168) raw lmp      the lookback's prices (extreme-hour thresholds)
      cut   (N,)     cutoff row index
      ts    (N,)     cutoff timestamp (synthetic)
    """
    cuts = np.asarray(cuts)
    idx = cuts[:, None] + _STEPS[None, :]                         # (N, 216)
    raw = df[C.CHANNELS[:-1]].to_numpy(dtype='float64')[idx]       # (N, 216, C-1), no flag yet
    n = len(cuts)
    L = C.LOOKBACK

    # --- 3D -----------------------------------------------------------------------------
    x = raw.copy()
    x[:, :, _NUM_IDX] = (x[:, :, _NUM_IDX] - scaler['mean']) / scaler['std']
    x[:, L:, _LMP] = 0.0                                          # unknown: the training mean
    x[:, L:, _FUEL] = x[:, L - 1:L, _FUEL]                        # unknown: carry last value
    flag = np.zeros((n, C.SEQ_LEN, 1))
    flag[:, L:, 0] = 1.0
    X3 = np.concatenate([x, flag], axis=2).astype('float32')
    if np.isnan(X3).any():
        raise ValueError("NaN in the 3D inputs: a known-future covariate is missing.")

    # --- 2D -----------------------------------------------------------------------------
    cols = {}
    for ch in C.NUMERIC:
        j = C.CHANNELS.index(ch)
        for k in range(L):
            cols[f'{ch}_p{k}'] = raw[:, k, j]
    for ch in C.KNOWN_FUTURE:
        j = C.CHANNELS.index(ch)
        for k in range(C.HORIZON):
            cols[f'{ch}_f{k}'] = raw[:, L + k, j]
    for d, pos in (('d1', L), ('d2', L + 24)):
        for ch in ('dow_sin', 'dow_cos', 'is_weekend'):
            cols[f'{d}_{ch}'] = raw[:, pos, C.CHANNELS.index(ch)]
    for ch in ('woy_sin', 'woy_cos'):
        cols[ch] = raw[:, L, C.CHANNELS.index(ch)]
    ts = df.index[cuts]
    X2 = pd.DataFrame(cols, index=ts)

    # --- targets and baseline -------------------------------------------------------------
    lmp = df['lmp'].to_numpy(dtype='float64')
    y = lmp[cuts[:, None] + np.arange(C.HORIZON)[None, :]]
    base = residual_baseline(raw[:, :L, _LMP])

    return {'X3': X3, 'X2': X2, 'y': y, 'base': base, 'past': raw[:, :L, _LMP],
            'cut': cuts, 'ts': ts}


def subset(d, pos):
    """The samples at positions `pos` of a build() dict."""
    return {'X3': d['X3'][pos], 'X2': d['X2'].iloc[pos], 'y': d['y'][pos],
            'base': d['base'][pos], 'past': d['past'][pos], 'cut': d['cut'][pos],
            'ts': d['ts'][pos]}
