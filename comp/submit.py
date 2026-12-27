"""Write a submission in sample_submission.csv's format (48 rows)."""

import numpy as np
import pandas as pd

from comp import config as C


def write(path, df, cut, point, lo, hi):
    """`df` from comp.data.load with the test rows appended; `cut` = first test row."""
    rows = df.iloc[cut:cut + C.HORIZON]
    lo, hi = np.minimum(lo, point), np.maximum(hi, point)     # a bound never crosses the point
    out = pd.DataFrame({'week': rows['week'].to_numpy(), 'weekday': rows['weekday'].to_numpy(),
                        'hour': rows['hour'].to_numpy(), 'point forecast': point,
                        'lower bound': lo, 'upper bound': hi})
    out.to_csv(path, index=False)
    return out
