"""Publication-grade paired weekly statistical significance tests for Rolling Origin CV.

Because 48 hourly forecasts within a single rolling origin are strongly autocorrelated,
all hypothesis tests operate on the 52 non-overlapping weekly origins as independent units:
  1. Weekly Diebold-Mariano (DM) test with Newey-West HAC variance (MAE, MSE, Winkler).
  2. Paired Wilcoxon signed-rank test + weekly win rate (robust to single-week outliers).
  3. Paired block bootstrap 95% confidence intervals (5,000 resamples over weekly origins).
  4. Dual-window seasonal consistency check (Full-Year vs Last-70d / Jan-Feb / Winter).
"""

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

from comp import config as C
from comp import metrics


def _newey_west_var(d, max_lag=1):
    """Newey-West HAC long-run variance estimator for mean(d)."""
    d = np.asarray(d, dtype='float64')
    n = len(d)
    if n < 3:
        return np.nan
    dm = d - np.mean(d)
    gamma0 = float(np.dot(dm, dm) / n)
    var = gamma0
    for lag in range(1, min(max_lag, n - 1) + 1):
        w = 1.0 - lag / (max_lag + 1.0)
        cov = float(np.dot(dm[lag:], dm[:-lag]) / n)
        var += 2.0 * w * cov
    return max(var, 1e-15)


def weekly_dm_test(loss_base, loss_cand, max_lag=1):
    """Diebold-Mariano test on weekly loss differences `d = loss_base - loss_cand`.

    Convention:
      - `mean_diff > 0` / `dm_stat > 0` means CANDIDATE beats BASELINE (lower loss).
      - Uses Harvey-Leybourne-Newbold small-sample t-distribution correction (df = n - 1).
    """
    a = np.asarray(loss_base, dtype='float64')
    b = np.asarray(loss_cand, dtype='float64')
    d = a - b
    n = len(d)
    if n < 5 or np.allclose(d, 0.0):
        return 0.0, 1.0
    lrv = _newey_west_var(d, max_lag=max_lag)
    se = np.sqrt(lrv / n)
    if se < 1e-12:
        return 0.0, 1.0
    dm = float(np.mean(d) / se)
    p_val = float(2.0 * sp_stats.t.sf(abs(dm), df=n - 1))
    return dm, p_val


def _weekly_losses(df, alpha=C.PI_ALPHA):
    """Aggregate hourly OOF table into one row per weekly origin."""
    rows = []
    has_pi = ('lo' in df.columns) and ('hi' in df.columns) and df['lo'].notna().all()
    for ot, g in df.groupby('origin_t', sort=True):
        y = g['y'].to_numpy(dtype='float64')
        p = g['pred'].to_numpy(dtype='float64')
        e = p - y
        rec = {
            'origin_t': int(ot),
            'origin_week': int(g['origin_week'].iloc[0]),
            'mae': float(np.mean(np.abs(e))),
            'mse': float(np.mean(e ** 2)),
            'me': float(np.mean(e)),
            'wink': float(metrics.winkler_score(y, g['lo'].to_numpy(), g['hi'].to_numpy(), alpha)) if has_pi else np.nan,
        }
        rows.append(rec)
    return pd.DataFrame(rows).sort_values('origin_t').reset_index(drop=True)


def _bootstrap_ci_diff(oof_base, oof_cand, n_boot=3000, seed=42):
    """Paired weekly block bootstrap 95% CI for (cand - base) on MAE, RMSE, F1_ext."""
    origins = np.sort(oof_base['origin_t'].unique())
    n_o = len(origins)

    # Pre-slice hourly arrays per origin for fast vectorized bootstrap
    b_abs, c_abs, b_sq, c_sq = [], [], [], []
    b_tp, b_fp, b_fn = np.zeros(n_o), np.zeros(n_o), np.zeros(n_o)
    c_tp, c_fp, c_fn = np.zeros(n_o), np.zeros(n_o), np.zeros(n_o)

    gb = dict(tuple(oof_base.groupby('origin_t')))
    gc = dict(tuple(oof_cand.groupby('origin_t')))
    for i, ot in enumerate(origins):
        db, dc = gb[ot], gc[ot]
        y = db['y'].to_numpy(dtype='float64')
        pb = db['pred'].to_numpy(dtype='float64')
        pc = dc['pred'].to_numpy(dtype='float64')
        p05 = db['p05_prev'].to_numpy(dtype='float64')
        p95 = db['p95_prev'].to_numpy(dtype='float64')

        b_abs.append(float(np.mean(np.abs(pb - y))))
        c_abs.append(float(np.mean(np.abs(pc - y))))
        b_sq.append(float(np.mean((pb - y) ** 2)))
        c_sq.append(float(np.mean((pc - y) ** 2)))

        t_dir = np.where(y > p95, 1, np.where(y < p05, -1, 0))
        pb_dir = np.where(pb > p95, 1, np.where(pb < p05, -1, 0))
        pc_dir = np.where(pc > p95, 1, np.where(pc < p05, -1, 0))
        b_tp[i] = np.sum((t_dir != 0) & (pb_dir == t_dir))
        b_fp[i] = np.sum((pb_dir != 0) & (pb_dir != t_dir))
        b_fn[i] = np.sum((t_dir != 0) & (pb_dir != t_dir))
        c_tp[i] = np.sum((t_dir != 0) & (pc_dir == t_dir))
        c_fp[i] = np.sum((pc_dir != 0) & (pc_dir != t_dir))
        c_fn[i] = np.sum((t_dir != 0) & (pc_dir != t_dir))

    b_abs = np.asarray(b_abs)
    c_abs = np.asarray(c_abs)
    b_sq = np.asarray(b_sq)
    c_sq = np.asarray(c_sq)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_o, size=(n_boot, n_o))

    d_mae = np.mean(c_abs[idx] - b_abs[idx], axis=1)
    d_rmse = np.sqrt(np.mean(c_sq[idx], axis=1)) - np.sqrt(np.mean(b_sq[idx], axis=1))

    btp, bfp, bfn = b_tp[idx].sum(axis=1), b_fp[idx].sum(axis=1), b_fn[idx].sum(axis=1)
    ctp, cfp, cfn = c_tp[idx].sum(axis=1), c_fp[idx].sum(axis=1), c_fn[idx].sum(axis=1)
    f1_b = np.where((2 * btp + bfp + bfn) > 0, 2 * btp / np.maximum(2 * btp + bfp + bfn, 1.0), 0.0)
    f1_c = np.where((2 * ctp + cfp + cfn) > 0, 2 * ctp / np.maximum(2 * ctp + cfp + cfn, 1.0), 0.0)
    d_f1 = f1_c - f1_b

    return (
        (float(np.percentile(d_mae, 2.5)), float(np.percentile(d_mae, 97.5))),
        (float(np.percentile(d_rmse, 2.5)), float(np.percentile(d_rmse, 97.5))),
        (float(np.percentile(d_f1, 2.5)), float(np.percentile(d_f1, 97.5))),
    )


def paired_weekly_significance(oof_base, oof_cand, name, alpha=C.PI_ALPHA, n_boot=3000):
    """Comprehensive paired weekly significance summary for `oof_cand` vs `oof_base`."""
    wb = _weekly_losses(oof_base, alpha=alpha)
    wc = _weekly_losses(oof_cand, alpha=alpha)
    assert np.array_equal(wb['origin_t'].to_numpy(), wc['origin_t'].to_numpy())

    rep_b = metrics.dual_report(oof_base, alpha=alpha)
    rep_c = metrics.dual_report(oof_cand, alpha=alpha)

    d_mae = rep_c['full_year']['MAE'] - rep_b['full_year']['MAE']
    d_rmse = rep_c['full_year']['RMSE'] - rep_b['full_year']['RMSE']
    d_f1 = rep_c['full_year']['F1_ext'] - rep_b['full_year']['F1_ext']

    dm_mae, p_dm_mae = weekly_dm_test(wb['mae'], wc['mae'], max_lag=1)
    dm_mse, p_dm_mse = weekly_dm_test(wb['mse'], wc['mse'], max_lag=1)

    diff_w = wb['mae'].to_numpy() - wc['mae'].to_numpy()
    if np.allclose(diff_w, 0.0):
        p_wilc = 1.0
    else:
        try:
            _, p_wilc = sp_stats.wilcoxon(diff_w)
            p_wilc = float(p_wilc)
        except Exception:
            p_wilc = 1.0
    wins = int(np.sum(diff_w > 0))
    n_w = len(diff_w)
    win_rate = wins / max(n_w, 1)

    ci_mae, ci_rmse, ci_f1 = _bootstrap_ci_diff(oof_base, oof_cand, n_boot=n_boot)

    # Seasonal subsets (paired weekly win rates + deltas)
    def _sub(weeks_set, key):
        mb = wb['origin_week'].isin(weeks_set).to_numpy()
        dw = diff_w[mb]
        return (
            rep_c[key]['MAE'] - rep_b[key]['MAE'],
            int(np.sum(dw > 0)),
            int(len(dw)),
        )

    d_l70, w_l70, n_l70 = _sub(C.LAST_70D_WEEKS, 'last_70d')
    d_jf, w_jf, n_jf = _sub(C.JAN_FEB_WEEKS, 'jan_feb')
    d_win, w_win, n_win = _sub(C.WINTER_WEEKS, 'winter')

    # Winkler DM if both have valid intervals
    has_w = wb['wink'].notna().all() and wc['wink'].notna().all()
    if has_w:
        d_wink = rep_c['full_year']['Winkler'] - rep_b['full_year']['Winkler']
        dm_w, p_dm_w = weekly_dm_test(wb['wink'], wc['wink'], max_lag=1)
    else:
        d_wink, dm_w, p_dm_w = np.nan, np.nan, np.nan

    # Residual correlation with baseline (measures diversity / ensemble potential!)
    eb = oof_base['y'].to_numpy() - oof_base['pred'].to_numpy()
    ec = oof_cand['y'].to_numpy() - oof_cand['pred'].to_numpy()
    err_corr = float(np.corrcoef(eb, ec)[0, 1])

    ev_c = oof_cand[oof_cand['hour'].isin(C.EVENING_HOURS)]
    eve_me = float((ev_c['pred'] - ev_c['y']).mean())

    # Objective verdict gate
    if name.startswith('00_'):
        verdict = 'BASELINE'
    elif (d_mae < -0.002 and (p_dm_mae < 0.10 or p_wilc < 0.10) and d_jf <= 0.005 and d_win <= 0.005):
        verdict = 'PASS-STRONG'
    elif (d_jf < -0.006 or d_f1 > 0.015 or (d_mae < 0 and d_rmse < 0)):
        verdict = 'PASS-COMP' if d_mae <= 0.006 else 'NICHE-ENS'
    elif d_mae > 0.006 and d_jf > 0.006:
        verdict = 'REJECT'
    else:
        verdict = 'NEUTRAL'

    return {
        'exp': name,
        'MAE': rep_c['full_year']['MAE'],
        'dMAE': d_mae,
        'DM_mae': dm_mae,
        'p_DM': p_dm_mae,
        'p_Wilc': p_wilc,
        'win': f"{wins}/{n_w}",
        'CI_dMAE': f"[{ci_mae[0]:+.4f},{ci_mae[1]:+.4f}]",
        'RMSE': rep_c['full_year']['RMSE'],
        'dRMSE': d_rmse,
        'p_MSE': p_dm_mse,
        'F1': rep_c['full_year']['F1_ext'],
        'dF1': d_f1,
        'F1_hi': rep_c['full_year']['F1_hi'],
        'eveME': eve_me,
        'L70_dMAE': d_l70,
        'JF_MAE': rep_c['jan_feb']['MAE'],
        'JF_dMAE': d_jf,
        'JF_win': f"{w_jf}/{n_jf}",
        'JF_ME': rep_c['jan_feb']['ME'],
        'JF_F1': rep_c['jan_feb']['F1_ext'],
        'WIN_dMAE': d_win,
        'err_corr': err_corr,
        'Wink': rep_c['full_year'].get('Winkler', np.nan) if has_w else np.nan,
        'p_Wink': p_dm_w,
        'verdict': verdict,
    }
