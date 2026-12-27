"""52-Window Expanding Rolling Origin Cross-Validation Engine.

Mimics the exact weekly 48-hour competition task structure across all 52 weeks of Year 2:
  - One non-overlapping 48h origin per week (Weeks 53..104) with rotating weekday
    [0, 2, 4, 6, 1, 3, 5] so every season AND every weekday (Mon..Sun) is evaluated evenly.
  - Strict causality: every fold fits causal exogenous Ridge, Stage 0 fuel forecaster,
    DailyLevelModel, Point Head, and Interval Head strictly on rows `t < cutoff`.
  - Runs a hard zero-leakage assertion on the first origin (masking future lmp/fuel to NaN).
"""

import os
import time
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from comp import config as C
from comp import features as F
from comp import intervals, metrics


def rolling_origins(df, n_train):
    """Build exact 52 non-overlapping weekly midnight cutoffs spanning Weeks 53..104."""
    rotation = (0, 2, 4, 6, 1, 3, 5)
    cuts = []
    n_days = n_train // C.DAY_HOURS
    for w in range(C.CV_FIRST_WEEK, C.CV_LAST_WEEK + 1):
        wd_offset = rotation[(w - C.CV_FIRST_WEEK) % 7]
        day_idx = (w - 1) * 7 + wd_offset
        if day_idx + 2 <= n_days:
            cut = day_idx * C.DAY_HOURS
            if not cuts or (cut - cuts[-1]) >= C.HORIZON:
                cuts.append(cut)
    return np.asarray(cuts, dtype='int64')


def _run_one_origin(cutoff, base_d1, base_d2, feature_cols, extra_required, model_factory):
    """Fit Day+1 and Day+2 models at `cutoff` and return 48-row OOF DataFrame."""
    rows = []
    for d, base_d in ((1, base_d1), (2, base_d2)):
        tr_d, te_d = F.build_fold_data(base_d, d, cutoff, feature_cols, extra_required=extra_required)
        model = model_factory()
        model.fit(tr_d)
        pred_dict = model.predict(te_d)

        part = pd.DataFrame({
            'origin_t': int(cutoff),
            'origin_week': int(base_d1.iloc[cutoff]['week']),
            't': te_d['t'].to_numpy(dtype='int64'),
            'week': te_d['week'].to_numpy(dtype='int64'),
            'weekday': te_d['weekday'].to_numpy(dtype='int64'),
            'hour': te_d['hour'].to_numpy(dtype='int64'),
            'horizon_day': d,
            'y': te_d['lmp'].to_numpy(dtype='float64'),
            'pred': pred_dict['point'],
            'q05': pred_dict.get('q05', np.nan),
            'q95': pred_dict.get('q95', np.nan),
            'p05_prev': te_d['lmp_prev_7d_p05'].to_numpy(dtype='float64'),
            'p95_prev': te_d['lmp_prev_7d_p95'].to_numpy(dtype='float64'),
        })
        rows.append(part)
    return pd.concat(rows, ignore_index=True)


def run_rolling_cv(df, n_train, feature_cols, model_factory, origins=None,
                   extra_required=(), cqr_mode='sym_horizon', n_jobs=None, check_leakage=True):
    """Execute full Expanding Rolling Origin CV and return (oof_df, report, elapsed_s)."""
    t0 = time.time()
    if origins is None:
        origins = rolling_origins(df, n_train)

    base_d1 = F.build_base_horizon_frame(df, 1)
    base_d2 = F.build_base_horizon_frame(df, 2)

    if check_leakage:
        for d in C.HORIZONS:
            F.verify_zero_leakage(df, d, int(origins[0]), feature_cols, extra_required=extra_required)

    workers = n_jobs or max(1, min(os.cpu_count() or 4, 16))
    parts = Parallel(n_jobs=workers)(
        delayed(_run_one_origin)(int(c), base_d1, base_d2, feature_cols, extra_required, model_factory)
        for c in origins
    )
    oof_raw = pd.concat(parts, ignore_index=True).sort_values(['origin_t', 't']).reset_index(drop=True)

    if oof_raw['q05'].notna().all():
        oof_cal = intervals.cross_fit_cqr(oof_raw, mode=cqr_mode, n_blocks=5, alpha=C.PI_ALPHA)
    else:
        oof_cal = oof_raw.copy()
        oof_cal['lo'] = np.nan
        oof_cal['hi'] = np.nan

    rep = metrics.dual_report(oof_cal, alpha=C.PI_ALPHA)
    return oof_cal, rep, time.time() - t0
