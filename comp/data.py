"""Load the challenge CSVs into one contiguous hourly frame.

The files carry no dates, only (week, weekday, hour) with weekday 1 = Sunday. Each row gets a
synthetic timestamp, ORIGIN + hour index, so pandas calendar arithmetic and plots work. ORIGIN
is a Sunday so that the synthetic dayofweek agrees with the given weekday. The year is fiction:
seasonality comes from the day index (woy_sin/cos), whose phase is relative to the record start.
"""

import os

import numpy as np
import pandas as pd

from comp import config as C

ORIGIN = pd.Timestamp('2000-01-02')     # a Sunday: week 1, weekday 1, hour 0


def _hour_index(df):
    return ((df['week'] - 1) * 7 + (df['weekday'] - 1)) * 24 + df['hour']


def _check_contiguous(df, name, start=0):
    idx = _hour_index(df).to_numpy()
    want = np.arange(start, start + len(df))
    if not np.array_equal(idx, want):
        bad = int(np.argmax(idx != want))
        raise ValueError(f"{name}: rows are not one contiguous hourly sequence; first break at "
                         f"row {bad} (week {df['week'].iloc[bad]}, weekday "
                         f"{df['weekday'].iloc[bad]}, hour {df['hour'].iloc[bad]}).")
    return idx


def add_calendar(df):
    """Calendar channels, all bounded, none fitted."""
    t = df['t'].to_numpy()
    hour = df['hour'].to_numpy()
    dow = df['weekday'].to_numpy() - 1                     # 0 = Sunday
    day = t / 24.0
    df['hour_sin'] = np.sin(2 * np.pi * hour / 24)
    df['hour_cos'] = np.cos(2 * np.pi * hour / 24)
    df['dow_sin'] = np.sin(2 * np.pi * dow / 7)
    df['dow_cos'] = np.cos(2 * np.pi * dow / 7)
    df['is_weekend'] = np.isin(dow, (0, 6)).astype(float)
    df['woy_sin'] = np.sin(2 * np.pi * day / 365.25)
    df['woy_cos'] = np.cos(2 * np.pi * day / 365.25)
    return df


def load(train_csv=C.TRAIN_CSV, test_csv=None):
    """(frame, n_train): train rows, then test rows if a test file is given.

    Test rows carry the known-future covariates and NaN for lmp / fuel_price, which the
    challenge withholds for the horizon. `n_train` is the index of the first test hour, i.e.
    the forecast cutoff for a submission.
    """
    tr = pd.read_csv(train_csv)
    _check_contiguous(tr, train_csv)
    if tr[C.NUMERIC].isna().any().any():
        raise ValueError(f"{train_csv} has missing values in {C.NUMERIC}.")
    n_train = len(tr)
    frames = [tr]

    if test_csv is not None:
        te = pd.read_csv(test_csv)
        _check_contiguous(te, test_csv, start=n_train)
        if len(te) != C.HORIZON:
            raise ValueError(f"{test_csv} has {len(te)} rows, expected {C.HORIZON}.")
        missing = [c for c in C.KNOWN_FUTURE if c not in te.columns]
        if missing:
            raise ValueError(f"{test_csv} lacks known-future column(s) {missing}.")
        for c in C.PAST_ONLY:
            te[c] = np.nan
        frames.append(te[tr.columns])

    df = pd.concat(frames, ignore_index=True)
    df['t'] = np.arange(len(df))
    df.index = ORIGIN + pd.to_timedelta(df['t'], unit='h')
    df.index.name = 'ts'
    return add_calendar(df), n_train


def default_test_csv():
    return C.TEST_CSV if os.path.exists(C.TEST_CSV) else None
