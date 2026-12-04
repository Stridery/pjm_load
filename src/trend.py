# src/trend.py
"""Linear load trend: removed before the matrices are built, added back to every MW output.

Active for the zones in config.TREND_CONFIG. The parameters are fitted on
the train set when a matrix is BUILT and saved beside its scalers (trend_lb168_h0.pkl, so
bundle_serving.sh ships it with them). Whether a set of matrices is detrended is decided by
that file alone, never by the config: a matrix cached before the trend existed has no file and
is read as raw MW, and so does a serving bundle trained before it. The config only matters at
build time.

    offset(day) = slope_mw_per_year * (day - anchor) / 365.25

detrended = raw - offset, restored = detrended + offset. The anchor is val_start, so the
detrended series keeps the level at the end of training.
"""

import os

import joblib
import numpy as np
import pandas as pd

from src.config import (DATASET, EMBARGO_DAYS, MATRIX_DIR, TRANSFORMER_FEATURE_CONFIG, TREND_CONFIG,
                        split_dates)

# Every column that carries the load LEVEL. Load is the target, Load_Estimated the lookback
# channel, the residual baseline and the source of the macro block.
LOAD_COLS = ('Load', 'Load_Estimated')


def enabled():
    """Whether the configured zone gets a trend when its matrices are built."""
    return DATASET in TREND_CONFIG


def params_path(matrix_dir=None):
    lb = TRANSFORMER_FEATURE_CONFIG['lookback_hours']
    hh = TRANSFORMER_FEATURE_CONFIG['latest_info_hour']
    return os.path.join(matrix_dir or MATRIX_DIR, f'trend_lb{lb}_h{hh}.pkl')


def load_params(matrix_dir=None):
    """The trend the matrices in `matrix_dir` were built with, or None if they are raw MW.

    The file has to agree with config.TREND_CONFIG. Without that check, a detrended zone whose
    trend file went missing (e.g. left out of the serving bundle) would skip both the detrend
    and the add-back without a word, and publish every model off by the trend.
    """
    p = params_path(matrix_dir)
    has = os.path.exists(p)
    if has != enabled():
        raise FileNotFoundError(
            f"config.TREND_CONFIG says {DATASET!r} is "
            f"{'detrended' if enabled() else 'not detrended'}, but {p} "
            f"{'is missing' if enabled() else 'exists'}. "
            + ("Rebuild the matrices, or check that bundle_serving.sh shipped it."
               if enabled() else f"Delete {os.path.dirname(p)}* and rebuild."))
    return joblib.load(p) if has else None


def _ept_days(df):
    return pd.to_datetime(df['Datetime_EPT']).dt.normalize()


def fit(df):
    """OLS of the daily mean Load on time + annual harmonics, over the last fit_years of train."""
    tc = TREND_CONFIG[DATASET]
    d = split_dates()
    train_end = pd.Timestamp(d['val_start']) - pd.Timedelta(days=EMBARGO_DAYS)   # exclusive
    start = (pd.Timestamp.min if tc.get('fit_years') is None
             else train_end - pd.Timedelta(days=round(365.25 * tc['fit_years'])))
    valid = df['is_valid'] == 1 if 'is_valid' in df.columns else pd.Series(True, index=df.index)
    days = _ept_days(df)
    daily = df.loc[valid.values, 'Load'].groupby(days[valid.values].values).mean()
    daily = daily[(daily.index >= start) & (daily.index < train_end)].dropna()

    t = (daily.index - daily.index[0]).days.values / 365.25
    cols = [np.ones_like(t), t]
    for k in range(1, tc.get('harmonics', 3) + 1):
        cols += [np.sin(2 * np.pi * k * t), np.cos(2 * np.pi * k * t)]
    coef, *_ = np.linalg.lstsq(np.column_stack(cols), daily.values, rcond=None)
    params = {'slope_mw_per_year': float(coef[1]), 'anchor': str(pd.Timestamp(d['val_start']).date()),
              'fit_start': str(daily.index[0].date()), 'fit_end': str(daily.index[-1].date()),
              'n_days': int(len(daily))}
    print(f"Trend ({DATASET}): {params['slope_mw_per_year']:+,.0f} MW/yr, fitted on "
          f"{params['fit_start']} -> {params['fit_end']} ({params['n_days']} days), "
          f"anchored at {params['anchor']}")
    return params


def offset(days, params):
    """The trend in MW for each day in `days` (0 at the anchor)."""
    d = pd.DatetimeIndex(pd.to_datetime(pd.Series(np.asarray(days).ravel()).astype(str))).normalize()
    return (params['slope_mw_per_year'] * (d - pd.Timestamp(params['anchor'])).days.values
            / 365.25)


def detrend_frame(df, params):
    """Subtract the trend from every load column of an hourly frame, in place; returns df."""
    if params is None:
        return df
    off = offset(_ept_days(df).values, params)
    for c in LOAD_COLS:
        if c in df.columns:
            df[c] = df[c].values - off
    return df


def prepare_frame(df, matrix_dir):
    """Matrix builders: fit + save the trend and detrend `df` when the zone has one; otherwise
    make sure no stale trend file is left to mislabel these matrices as detrended."""
    path = params_path(matrix_dir)
    if not enabled():
        if os.path.exists(path):
            os.remove(path)
        return df
    params = fit(df)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(params, path)
    return detrend_frame(df, params)


def check_cache(matrix_dir):
    """Refuse a cached matrix whose trend state disagrees with the config.

    The builders cache on filename alone, so a matrix built before a zone got its trend (or
    after one was removed) would otherwise be reused silently -- a model trained on raw load
    while every metric adds a trend back, or the reverse.
    """
    has = os.path.exists(params_path(matrix_dir))
    if has != enabled():
        raise RuntimeError(
            f"The cached matrices in {matrix_dir} were built {'with' if has else 'without'} a load "
            f"trend, but config.TREND_CONFIG now says {'yes' if enabled() else 'no'} for "
            f"{DATASET!r}. Delete {matrix_dir.rstrip('/')}* and rebuild.")


def restore(values, days, params=None, matrix_dir=None):
    """Add the trend back to (N, H) or (N,) MW values whose rows are the forecast days `days`.

    `params` defaults to the trend of the configured matrices; with none, values pass through.
    """
    if params is None:
        params = load_params(matrix_dir)
    if params is None:
        return values
    v = np.asarray(values, dtype=float)
    off = offset(days, params)
    return v + (off[:, None] if v.ndim == 2 else off)
