"""Official competition metrics + diagnostic breakdowns.

Official quantitative metrics:
  1. MAE             Mean Absolute Error on point forecast
  2. RMSE            Root Mean Squared Error on point forecast
  3. Extreme-Hour F1 Hour is extreme iff actual/predicted LMP > P95 or < P05 of the
                     preceding week's observed LMP (168h ending Day 0 hr 23).
                     Reports both direction-aware F1 and binary F1 plus upper/lower P/R.
  4. Winkler Score   90% prediction interval (alpha=0.10):
                     W(L, U; y) = (U - L) + (2/alpha)*max(L - y, 0) + (2/alpha)*max(y - U, 0)
"""

import numpy as np
from comp import config as C


def _f1_from_counts(tp, fp, fn):
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2.0 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return float(f1), float(prec), float(rec)


def extreme_metrics(y, pred, p05_prev, p95_prev):
    """Direction-aware & binary extreme-hour F1, plus upper/lower tail diagnostics."""
    y = np.asarray(y, dtype='float64')
    pred = np.asarray(pred, dtype='float64')
    lo = np.asarray(p05_prev, dtype='float64')
    hi = np.asarray(p95_prev, dtype='float64')

    t_hi = y > hi
    t_lo = y < lo
    p_hi = pred > hi
    p_lo = pred < lo

    t_dir = np.where(t_hi, 1, np.where(t_lo, -1, 0))
    p_dir = np.where(p_hi, 1, np.where(p_lo, -1, 0))

    # Direction-aware extreme F1
    tp_d = int(np.sum((t_dir != 0) & (p_dir == t_dir)))
    fp_d = int(np.sum((p_dir != 0) & (p_dir != t_dir)))
    fn_d = int(np.sum((t_dir != 0) & (p_dir != t_dir)))
    f1_dir, prec_dir, rec_dir = _f1_from_counts(tp_d, fp_d, fn_d)

    # Pure binary extreme F1 (challenge wording literal check)
    t_bin = t_hi | t_lo
    p_bin = p_hi | p_lo
    tp_b = int(np.sum(t_bin & p_bin))
    fp_b = int(np.sum((~t_bin) & p_bin))
    fn_b = int(np.sum(t_bin & (~p_bin)))
    f1_bin, _, _ = _f1_from_counts(tp_b, fp_b, fn_b)

    # Separate upper (>P95) and lower (<P05) tail diagnostics
    f1_hi, prec_hi, rec_hi = _f1_from_counts(
        int(np.sum(t_hi & p_hi)), int(np.sum((~t_hi) & p_hi)), int(np.sum(t_hi & (~p_hi)))
    )
    f1_lo, prec_lo, rec_lo = _f1_from_counts(
        int(np.sum(t_lo & p_lo)), int(np.sum((~t_lo) & p_lo)), int(np.sum(t_lo & (~p_lo)))
    )

    return {
        'F1_ext': f1_dir,
        'F1_ext_bin': f1_bin,
        'prec_ext': prec_dir,
        'rec_ext': rec_dir,
        'F1_hi': f1_hi, 'prec_hi': prec_hi, 'rec_hi': rec_hi, 'n_ext_hi': int(t_hi.sum()),
        'F1_lo': f1_lo, 'prec_lo': prec_lo, 'rec_lo': rec_lo, 'n_ext_lo': int(t_lo.sum()),
        'n_ext': int(t_bin.sum()),
    }


def winkler_score(y, lo, hi, alpha=C.PI_ALPHA):
    y = np.asarray(y, dtype='float64')
    lo = np.asarray(lo, dtype='float64')
    hi = np.asarray(hi, dtype='float64')
    width = hi - lo
    pen = (2.0 / alpha) * (np.clip(lo - y, 0.0, None) + np.clip(y - hi, 0.0, None))
    return float(np.mean(width + pen))


def pinball_loss(y, q, tau):
    u = np.asarray(y, dtype='float64') - np.asarray(q, dtype='float64')
    return float(np.mean(np.maximum(tau * u, (tau - 1.0) * u)))


def score_oof(oof_df, alpha=C.PI_ALPHA):
    """Score a stacked OOF DataFrame with columns:
    [y, pred, lo, hi, horizon_day, p05_prev, p95_prev].
    """
    y = oof_df['y'].to_numpy(dtype='float64')
    pred = oof_df['pred'].to_numpy(dtype='float64')
    err = pred - y
    d1 = oof_df['horizon_day'].to_numpy() == 1
    d2 = oof_df['horizon_day'].to_numpy() == 2

    out = {
        'n_hours': int(len(oof_df)),
        'MAE': float(np.mean(np.abs(err))),
        'RMSE': float(np.sqrt(np.mean(err ** 2))),
        'ME': float(np.mean(err)),
        'MAE_d1': float(np.mean(np.abs(err[d1]))) if d1.any() else np.nan,
        'MAE_d2': float(np.mean(np.abs(err[d2]))) if d2.any() else np.nan,
        'RMSE_d1': float(np.sqrt(np.mean(err[d1] ** 2))) if d1.any() else np.nan,
        'RMSE_d2': float(np.sqrt(np.mean(err[d2] ** 2))) if d2.any() else np.nan,
    }
    out.update(extreme_metrics(y, pred, oof_df['p05_prev'].to_numpy(), oof_df['p95_prev'].to_numpy()))

    if 'lo' in oof_df.columns and 'hi' in oof_df.columns and oof_df['lo'].notna().all():
        lo = oof_df['lo'].to_numpy(dtype='float64')
        hi = oof_df['hi'].to_numpy(dtype='float64')
        out['Winkler'] = winkler_score(y, lo, hi, alpha)
        out['Winkler_d1'] = winkler_score(y[d1], lo[d1], hi[d1], alpha) if d1.any() else np.nan
        out['Winkler_d2'] = winkler_score(y[d2], lo[d2], hi[d2], alpha) if d2.any() else np.nan
        out['coverage'] = float(np.mean((y >= lo) & (y <= hi)))
        out['cov_d1'] = float(np.mean((y[d1] >= lo[d1]) & (y[d1] <= hi[d1]))) if d1.any() else np.nan
        out['cov_d2'] = float(np.mean((y[d2] >= lo[d2]) & (y[d2] <= hi[d2]))) if d2.any() else np.nan
        out['miss_lo'] = float(np.mean(y < lo))
        out['miss_hi'] = float(np.mean(y > hi))
        out['PI_width'] = float(np.mean(hi - lo))
    return out


def dual_report(oof_df, alpha=C.PI_ALPHA):
    """Return Full-Year, Last-70d (old VAL_DAYS=70), exact Jan-Feb, and Extended Winter metrics."""
    l70_mask = oof_df['origin_week'].isin(C.LAST_70D_WEEKS)
    jf_mask = oof_df['origin_week'].isin(C.JAN_FEB_WEEKS)
    win_mask = oof_df['origin_week'].isin(C.WINTER_WEEKS)
    return {
        'full_year': score_oof(oof_df, alpha=alpha),
        'last_70d': score_oof(oof_df.loc[l70_mask], alpha=alpha),
        'jan_feb': score_oof(oof_df.loc[jf_mask], alpha=alpha),
        'winter': score_oof(oof_df.loc[win_mask], alpha=alpha),
    }
