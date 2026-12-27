"""Write and strictly validate a 48-row competition submission CSV."""

import os
import numpy as np
import pandas as pd

from comp import config as C

EXPECTED_COLS = ['week', 'weekday', 'hour', 'point forecast', 'lower bound', 'upper bound']


def validate(sub_df, expected_time_df=None):
    """Raise ValueError on any format, alignment, NaN, or quantile-crossing defect."""
    if list(sub_df.columns) != EXPECTED_COLS:
        raise ValueError(f"Submission columns {list(sub_df.columns)} != {EXPECTED_COLS}")
    if len(sub_df) != C.HORIZON:
        raise ValueError(f"Submission has {len(sub_df)} rows, expected {C.HORIZON}")
    if sub_df[EXPECTED_COLS].isna().any().any():
        raise ValueError("Submission contains NaN values.")
    for c in EXPECTED_COLS[3:]:
        if not np.isfinite(sub_df[c].to_numpy(dtype='float64')).all():
            raise ValueError(f"Submission column {c!r} contains non-finite values.")
    lo = sub_df['lower bound'].to_numpy(dtype='float64')
    pt = sub_df['point forecast'].to_numpy(dtype='float64')
    hi = sub_df['upper bound'].to_numpy(dtype='float64')
    if np.any(lo > pt + 1e-12) or np.any(pt > hi + 1e-12):
        raise ValueError("Interval crossing detected: lower bound <= point <= upper bound violated.")
    if expected_time_df is not None:
        for c in ('week', 'weekday', 'hour'):
            if not np.array_equal(sub_df[c].to_numpy(), expected_time_df[c].to_numpy()):
                raise ValueError(f"Timestamp mismatch in column {c!r} vs test file.")
    return True


def write(path, df, cut, point, lo, hi):
    """Write validated 48-row submission starting at row `cut` of `df`."""
    rows = df.iloc[cut:cut + C.HORIZON]
    point = np.asarray(point, dtype='float64')
    lo = np.minimum(np.asarray(lo, dtype='float64'), point)
    hi = np.maximum(np.asarray(hi, dtype='float64'), point)

    out = pd.DataFrame({
        'week': rows['week'].to_numpy(dtype='int64'),
        'weekday': rows['weekday'].to_numpy(dtype='int64'),
        'hour': rows['hour'].to_numpy(dtype='int64'),
        'point forecast': point,
        'lower bound': lo,
        'upper bound': hi,
    })
    validate(out, expected_time_df=rows)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    out.to_csv(path, index=False)
    return out
