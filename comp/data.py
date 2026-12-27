"""Load and clean the competition hourly dataset (train.csv + optional 48h test.csv).

Key data-forensics fixes applied consistently to concatenated train + test exogenous columns
(never touching future lmp or fuel_price):
  1. Isolated 1-hour midday solar dropouts (61 in Year 2 solar_system, 48 in solar_local)
     repaired via immediate-neighbor linear interpolation.
  2. Nighttime deep negative solar offsets (Weeks 42-47) clipped at lower=0.0.
"""

import os
import numpy as np
import pandas as pd

from comp import config as C

ORIGIN = pd.Timestamp('2000-01-02')     # Sunday: aligns week=1, weekday=1, hour=0


def _hour_index(df):
    return ((df['week'] - 1) * 7 + (df['weekday'] - 1)) * 24 + df['hour']


def _check_contiguous(df, name, start=0):
    idx = _hour_index(df).to_numpy()
    want = np.arange(start, start + len(df))
    if not np.array_equal(idx, want):
        bad = int(np.argmax(idx != want))
        raise ValueError(
            f"{name}: rows are not one contiguous hourly sequence; first break at row {bad} "
            f"(week {df['week'].iloc[bad]}, weekday {df['weekday'].iloc[bad]}, "
            f"hour {df['hour'].iloc[bad]})."
        )
    return idx


def clean_solar_series(s, drop_thr, nbr_min):
    """Repair isolated 1-hour midday dropouts and clip negative standby/offset values to 0."""
    vals = s.to_numpy(dtype='float64', copy=True)
    prev_v = np.empty_like(vals)
    next_v = np.empty_like(vals)
    prev_v[0] = np.nan
    prev_v[1:] = vals[:-1]
    next_v[-1] = np.nan
    next_v[:-1] = vals[1:]
    nbr = 0.5 * (prev_v + next_v)

    dropout_mask = (
        np.isfinite(nbr)
        & ((nbr - vals) > drop_thr)
        & (prev_v > nbr_min)
        & (next_v > nbr_min)
    )
    vals[dropout_mask] = nbr[dropout_mask]
    neg_mask = vals < 0.0
    vals[neg_mask] = 0.0
    return vals, int(dropout_mask.sum()), int(neg_mask.sum())


def add_calendar(df):
    """Bounded calendar features (never feed raw monotonic week 1..105 to trees)."""
    t = df['t'].to_numpy(dtype='float64')
    hour = df['hour'].to_numpy(dtype='float64')
    dow = df['weekday'].to_numpy(dtype='int64') - 1         # 0=Sun .. 6=Sat
    woy = ((df['week'].to_numpy(dtype='float64') - 1.0) % 52.0) + 1.0

    df['day_idx'] = (df['t'].to_numpy(dtype='int64') // C.DAY_HOURS)
    df['hour_sin'] = np.sin(2.0 * np.pi * hour / 24.0)
    df['hour_cos'] = np.cos(2.0 * np.pi * hour / 24.0)
    df['dow_sin'] = np.sin(2.0 * np.pi * dow / 7.0)
    df['dow_cos'] = np.cos(2.0 * np.pi * dow / 7.0)
    df['is_weekend'] = np.isin(dow, (0, 6)).astype('float64')
    # Smooth annual cycle using continuous day index (handles 731-day leap span cleanly)
    day = t / 24.0
    df['woy_sin'] = np.sin(2.0 * np.pi * day / 365.25)
    df['woy_cos'] = np.cos(2.0 * np.pi * day / 365.25)
    df['woy_52'] = woy
    return df


def load(train_csv=C.TRAIN_CSV, test_csv=None, clean_solar=True):
    """Load train (and optional 48h test) into a contiguous hourly DataFrame.

    Returns (df, n_train, stats) where:
      - rows [0, n_train) are training observations
      - rows [n_train, n_train + 48) are test hours (lmp and fuel_price = NaN)
      - stats records solar cleaning counts for reproducibility & reporting
    """
    tr = pd.read_csv(train_csv)
    _check_contiguous(tr, train_csv)
    req_cols = list(C.TIME_COLS) + list(C.PAST_ONLY) + list(C.KNOWN_FUTURE)
    if tr[req_cols].isna().any().any():
        raise ValueError(f"{train_csv} contains missing values.")
    n_train = len(tr)
    frames = [tr]

    if test_csv is not None:
        te = pd.read_csv(test_csv)
        _check_contiguous(te, test_csv, start=n_train)
        if len(te) != C.HORIZON:
            raise ValueError(f"{test_csv} has {len(te)} rows, expected {C.HORIZON}.")
        missing = [c for c in C.KNOWN_FUTURE if c not in te.columns]
        if missing:
            raise ValueError(f"{test_csv} lacks known-future columns {missing}.")
        for c in C.PAST_ONLY:
            te[c] = np.nan
        frames.append(te[tr.columns])

    df = pd.concat(frames, ignore_index=True)
    df['t'] = np.arange(len(df), dtype='int64')
    df.index = ORIGIN + pd.to_timedelta(df['t'], unit='h')
    df.index.name = 'ts'
    df = add_calendar(df)

    stats = {'clean_solar': clean_solar}
    if clean_solar:
        s_sys, n_drop_sys, n_neg_sys = clean_solar_series(
            df['solar_system'], C.SOLAR_SYS_DROP_THR, C.SOLAR_SYS_NBR_MIN
        )
        s_loc, n_drop_loc, n_neg_loc = clean_solar_series(
            df['solar_local'], C.SOLAR_LOC_DROP_THR, C.SOLAR_LOC_NBR_MIN
        )
        df['solar_system'] = s_sys
        df['solar_local'] = s_loc
        stats.update({
            'solar_sys_dropouts_fixed': n_drop_sys,
            'solar_loc_dropouts_fixed': n_drop_loc,
            'solar_sys_neg_clipped': n_neg_sys,
            'solar_loc_neg_clipped': n_neg_loc,
        })

    return df, n_train, stats


def default_test_csv():
    return C.TEST_CSV if os.path.exists(C.TEST_CSV) else None
