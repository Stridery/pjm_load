"""Direct 2-Horizon leak-free feature engineering for the INFORMS ENRE LMP Challenge.

Information barrier strictly enforced for horizon d in {1, 2} (Day+1 vs Day+2):
  - All exogenous features (load_local, load_system, solar_local, solar_system, calendar)
    are known across the 48h forecast window.
  - All lmp and fuel_price features are strictly lagged by >= 24*d hours, and all rolling
    window statistics (prev 7d p05/p95/IQR, fuel volatility, cutoff hr-23 LMP) are frozen
    at Day 0 hour 23 (index `cutoff - 1`).
  - The 7-day same-hour covariate baselines (`net_load_vs_7d`, `load_vs_7d`, `solar_pen_vs_7d`)
    average the EXACT same 7 historical days `[Day-6 .. Day 0]` as `lmp_7d_same_hr_mean`,
    making the first-order supply-curve Taylor expansion around `lmp_7d_same_hr_mean` exact.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from comp import config as C

_EXOG_CURR_COLS = [
    'net_scaled_x_fuel_curr',
    'curtail_hinge',
    'curtail_hinge_sq',
    'solar_pen_sys',
    'load_excess_10_sq',
    'fuel_price',
    'load_system',
    'hour_sin',
    'hour_cos',
    'is_weekend',
    'woy_sin',
    'woy_cos',
]


def _day_end_stat_shifted(series, day_idx, d):
    """Take each day's hour-23 value and align `day_idx - d` onto every hour of `day_idx`."""
    n_days = int(day_idx.max()) + 1
    h23_idx = np.arange(n_days) * C.DAY_HOURS + (C.DAY_HOURS - 1)
    arr = series.to_numpy(dtype='float64')
    valid = h23_idx < len(arr)
    day_end = np.full(n_days, np.nan, dtype='float64')
    day_end[valid] = arr[h23_idx[valid]]

    src_day = day_idx - d
    out = np.full(len(arr), np.nan, dtype='float64')
    ok = (src_day >= 0) & (src_day < n_days)
    out[ok] = day_end[src_day[ok]]
    return out


def _broadcast_daily_shifted(daily_arr, day_idx, shift_days):
    """Map `daily_arr[day_idx - shift_days]` back to every hour of `day_idx`."""
    n_days = len(daily_arr)
    src = day_idx - shift_days
    out = np.full(len(day_idx), np.nan, dtype='float64')
    ok = (src >= 0) & (src < n_days)
    out[ok] = daily_arr[src[ok]]
    return out


def _same_hr_7d_mean(series, lag_h):
    """Mean of `series.shift(lag_h + k*24)` for k = 0..6 (strictly Day -6 .. Day 0)."""
    mat = np.column_stack([
        series.shift(lag_h + k * C.DAY_HOURS).to_numpy(dtype='float64') for k in range(7)
    ])
    return np.mean(mat, axis=1)


def build_base_horizon_frame(df, d):
    """Build all static + strictly lagged hourly and daily-aggregate features for horizon d."""
    if d not in C.HORIZONS:
        raise ValueError(f"Horizon d must be in {C.HORIZONS}, got {d}")

    lag_h = C.DAY_HOURS * d
    day_idx = df['day_idx'].to_numpy(dtype='int64')
    n_days = int(day_idx.max()) + 1

    load_loc = df['load_local'].to_numpy(dtype='float64')
    load_sys = df['load_system'].to_numpy(dtype='float64')
    sol_loc = df['solar_local'].to_numpy(dtype='float64')
    sol_sys = df['solar_system'].to_numpy(dtype='float64')

    # --- Physics-aligned exogenous quantities (100% known in test) ------------------------
    net_scaled = load_loc - C.SOLAR_NET_SCALE * sol_sys
    net_s = pd.Series(net_scaled, index=df.index)
    curtail_hinge = np.maximum(C.CURTAIL_NET_KINK - net_scaled, 0.0)
    curtail_hinge_sq = curtail_hinge ** 2
    solar_pen_sys = sol_sys / np.maximum(load_sys, 1e-3)
    sp_s = pd.Series(solar_pen_sys, index=df.index)
    load_excess_10_sq = np.maximum(load_loc - C.SCARCITY_LOAD_KINK, 0.0) ** 2

    # Daily known-future exogenous aggregates
    tmp_ex = pd.DataFrame({
        'day_idx': day_idx,
        'load_loc': load_loc,
        'load_sys': load_sys,
        'sol_sys': sol_sys,
        'net_scaled': net_scaled,
        'curtail': curtail_hinge,
        'scarcity': load_excess_10_sq,
    })
    dg = tmp_ex.groupby('day_idx')
    d_load_loc_mean = dg['load_loc'].mean().reindex(range(n_days)).to_numpy(dtype='float64')
    d_load_loc_max = dg['load_loc'].max().reindex(range(n_days)).to_numpy(dtype='float64')
    d_load_sys_mean = dg['load_sys'].mean().reindex(range(n_days)).to_numpy(dtype='float64')
    d_sol_sys_mean = dg['sol_sys'].mean().reindex(range(n_days)).to_numpy(dtype='float64')
    d_net_mean = dg['net_scaled'].mean().reindex(range(n_days)).to_numpy(dtype='float64')
    d_net_min = dg['net_scaled'].min().reindex(range(n_days)).to_numpy(dtype='float64')
    d_net_max = dg['net_scaled'].max().reindex(range(n_days)).to_numpy(dtype='float64')
    d_curtail_mean = dg['curtail'].mean().reindex(range(n_days)).to_numpy(dtype='float64')
    d_scarcity_mean = dg['scarcity'].mean().reindex(range(n_days)).to_numpy(dtype='float64')

    daily_max_load_loc = _broadcast_daily_shifted(d_load_loc_max, day_idx, 0)
    daily_mean_load_loc = _broadcast_daily_shifted(d_load_loc_mean, day_idx, 0)
    daily_mean_load_sys = _broadcast_daily_shifted(d_load_sys_mean, day_idx, 0)
    daily_mean_sol_sys = _broadcast_daily_shifted(d_sol_sys_mean, day_idx, 0)
    daily_mean_net_load = _broadcast_daily_shifted(d_net_mean, day_idx, 0)
    daily_min_net_load = _broadcast_daily_shifted(d_net_min, day_idx, 0)
    daily_net_load_range = _broadcast_daily_shifted(d_net_max - d_net_min, day_idx, 0)
    daily_mean_curtail = _broadcast_daily_shifted(d_curtail_mean, day_idx, 0)
    daily_mean_scarcity = _broadcast_daily_shifted(d_scarcity_mean, day_idx, 0)

    d_load_loc_chg = daily_mean_load_loc - _broadcast_daily_shifted(d_load_loc_mean, day_idx, d)
    d_sol_sys_chg = daily_mean_sol_sys - _broadcast_daily_shifted(d_sol_sys_mean, day_idx, d)
    d_net_load_chg = daily_mean_net_load - _broadcast_daily_shifted(d_net_mean, day_idx, d)

    load_rel_daily_max = load_loc / np.maximum(daily_max_load_loc, 1e-3)
    load_diff_loc_sys = load_loc - load_sys
    solar_diff_loc_sys = sol_loc - C.SOLAR_LOCAL_RATIO * sol_sys

    load_loc_ramp_3h = df['load_local'].diff(3).to_numpy(dtype='float64')
    net_load_ramp_3h = net_s.diff(3).to_numpy(dtype='float64')
    load_delta_lag = (df['load_local'] - df['load_local'].shift(lag_h)).to_numpy(dtype='float64')
    solar_delta_lag = (df['solar_system'] - df['solar_system'].shift(lag_h)).to_numpy(dtype='float64')

    # Exact 7-day same-hour covariate deltas aligned with lmp_7d_same_hr_mean
    net_load_vs_7d = net_scaled - _same_hr_7d_mean(net_s, lag_h)
    load_vs_7d = load_loc - _same_hr_7d_mean(df['load_local'], lag_h)
    solar_pen_vs_7d = solar_pen_sys - _same_hr_7d_mean(sp_s, lag_h)

    # --- Strictly lagged LMP features (>= 24*d hours back) --------------------------------
    lmp = df['lmp']
    lmp_arr = lmp.to_numpy(dtype='float64')
    lmp_lag_min = lmp.shift(lag_h).to_numpy(dtype='float64')
    lmp_lag_next = lmp.shift(lag_h + C.DAY_HOURS).to_numpy(dtype='float64')
    lmp_lag_168h = lmp.shift(168).to_numpy(dtype='float64')

    same_hr_lags = np.column_stack([
        lmp.shift(lag_h + k * C.DAY_HOURS).to_numpy(dtype='float64') for k in range(7)
    ])
    lmp_7d_same_hr_mean = np.mean(same_hr_lags, axis=1)
    lmp_7d_same_hr_std = np.std(same_hr_lags, axis=1)
    lmp_d0_vs_7d = lmp_lag_min - lmp_7d_same_hr_mean

    # Daily-mean LMP lags (for optional daily-level reconciliation)
    d_lmp_mean = df.groupby('day_idx')['lmp'].mean().reindex(range(n_days)).to_numpy(dtype='float64')
    d_lmp_lag_min = _broadcast_daily_shifted(d_lmp_mean, day_idx, d)
    d_lmp_lag_next = _broadcast_daily_shifted(d_lmp_mean, day_idx, d + 1)
    d_lmp_lag_168h = _broadcast_daily_shifted(d_lmp_mean, day_idx, 7)
    d_lmp_7d_mean_arr = pd.Series(d_lmp_mean).rolling(7, min_periods=7).mean().to_numpy(dtype='float64')
    d_lmp_7d_mean = _broadcast_daily_shifted(d_lmp_7d_mean_arr, day_idx, d)

    # Day-0 hr-23 frozen rolling LMP summaries (exact match to official preceding-week window)
    roll168_p05 = lmp.rolling(168, min_periods=168).quantile(0.05)
    roll168_p25 = lmp.rolling(168, min_periods=168).quantile(0.25)
    roll168_p75 = lmp.rolling(168, min_periods=168).quantile(0.75)
    roll168_p95 = lmp.rolling(168, min_periods=168).quantile(0.95)

    lmp_prev_7d_p05 = _day_end_stat_shifted(roll168_p05, day_idx, d)
    lmp_prev_7d_p95 = _day_end_stat_shifted(roll168_p95, day_idx, d)
    lmp_prev_7d_iqr = _day_end_stat_shifted(roll168_p75 - roll168_p25, day_idx, d)
    lmp_cutoff_h23 = _day_end_stat_shifted(lmp, day_idx, d)

    # --- Strictly lagged daily fuel price & volatility (frozen at Day 0) ------------------
    fuel = df['fuel_price']
    fuel_lag = _day_end_stat_shifted(fuel, day_idx, d)

    h23_idx = np.arange(n_days) * C.DAY_HOURS + (C.DAY_HOURS - 1)
    valid_days = h23_idx < len(df)
    daily_fuel = pd.Series(np.nan, index=np.arange(n_days), dtype='float64')
    daily_fuel.iloc[valid_days] = fuel.to_numpy(dtype='float64')[h23_idx[valid_days]]
    daily_fuel_diff = daily_fuel.diff(1)
    daily_fuel_vol7 = daily_fuel_diff.rolling(7, min_periods=3).std()
    daily_fuel_abs1 = daily_fuel_diff.abs()
    daily_fuel_7d_mean = daily_fuel.rolling(7, min_periods=5).mean()

    fuel_vol_7d = _broadcast_daily_shifted(daily_fuel_vol7.to_numpy(dtype='float64'), day_idx, d)
    fuel_abs_chg_1d = _broadcast_daily_shifted(daily_fuel_abs1.to_numpy(dtype='float64'), day_idx, d)
    fuel_delta_7d = fuel_lag - _broadcast_daily_shifted(daily_fuel_7d_mean.to_numpy(dtype='float64'), day_idx, d)

    # --- Physics fuel interactions --------------------------------------------------------
    net_scaled_x_fuel = net_scaled * fuel_lag
    d_net_x_fuel_lag = daily_mean_net_load * fuel_lag

    feat = pd.DataFrame({
        't': df['t'].to_numpy(dtype='int64'),
        'day_idx': day_idx,
        'week': df['week'].to_numpy(dtype='int64'),
        'weekday': df['weekday'].to_numpy(dtype='float64'),
        'hour': df['hour'].to_numpy(dtype='float64'),
        'hour_sin': df['hour_sin'].to_numpy(dtype='float64'),
        'hour_cos': df['hour_cos'].to_numpy(dtype='float64'),
        'is_weekend': df['is_weekend'].to_numpy(dtype='float64'),
        'woy_sin': df['woy_sin'].to_numpy(dtype='float64'),
        'woy_cos': df['woy_cos'].to_numpy(dtype='float64'),
        'load_local': load_loc,
        'load_system': load_sys,
        'solar_system': sol_sys,
        'solar_local': sol_loc,
        'net_load_scaled': net_scaled,
        'curtail_hinge': curtail_hinge,
        'curtail_hinge_sq': curtail_hinge_sq,
        'solar_pen_sys': solar_pen_sys,
        'load_excess_10_sq': load_excess_10_sq,
        'daily_max_load_loc': daily_max_load_loc,
        'daily_mean_load_loc': daily_mean_load_loc,
        'daily_mean_load_sys': daily_mean_load_sys,
        'daily_mean_sol_sys': daily_mean_sol_sys,
        'daily_mean_net_load': daily_mean_net_load,
        'daily_min_net_load': daily_min_net_load,
        'daily_net_load_range': daily_net_load_range,
        'daily_mean_curtail': daily_mean_curtail,
        'daily_mean_scarcity': daily_mean_scarcity,
        'd_load_loc_chg': d_load_loc_chg,
        'd_sol_sys_chg': d_sol_sys_chg,
        'd_net_load_chg': d_net_load_chg,
        'load_rel_daily_max': load_rel_daily_max,
        'load_diff_loc_sys': load_diff_loc_sys,
        'solar_diff_loc_sys': solar_diff_loc_sys,
        'load_loc_ramp_3h': load_loc_ramp_3h,
        'net_load_ramp_3h': net_load_ramp_3h,
        'load_delta_lag': load_delta_lag,
        'solar_delta_lag': solar_delta_lag,
        'net_load_vs_7d': net_load_vs_7d,
        'load_vs_7d': load_vs_7d,
        'solar_pen_vs_7d': solar_pen_vs_7d,
        'lmp_lag_min': lmp_lag_min,
        'lmp_lag_next': lmp_lag_next,
        'lmp_7d_same_hr_mean': lmp_7d_same_hr_mean,
        'lmp_7d_same_hr_std': lmp_7d_same_hr_std,
        'lmp_d0_vs_7d': lmp_d0_vs_7d,
        'lmp_lag_168h': lmp_lag_168h,
        'lmp_cutoff_h23': lmp_cutoff_h23,
        'lmp_prev_7d_p05': lmp_prev_7d_p05,
        'lmp_prev_7d_p95': lmp_prev_7d_p95,
        'lmp_prev_7d_iqr': lmp_prev_7d_iqr,
        'd_lmp_lag_min': d_lmp_lag_min,
        'd_lmp_lag_next': d_lmp_lag_next,
        'd_lmp_7d_mean': d_lmp_7d_mean,
        'd_lmp_lag_168h': d_lmp_lag_168h,
        'd_lmp_h23_d0': lmp_cutoff_h23,
        'd_lmp_curr_mean': _broadcast_daily_shifted(d_lmp_mean, day_idx, 0),
        'fuel_lag': fuel_lag,
        'fuel_vol_7d': fuel_vol_7d,
        'fuel_abs_chg_1d': fuel_abs_chg_1d,
        'fuel_delta_7d': fuel_delta_7d,
        'net_scaled_x_fuel': net_scaled_x_fuel,
        'd_net_x_fuel_lag': d_net_x_fuel_lag,
        # Helper columns used strictly on historical rows (t < cutoff)
        'fuel_price': fuel.to_numpy(dtype='float64'),
        'net_scaled_x_fuel_curr': net_scaled * fuel.to_numpy(dtype='float64'),
        'lmp': lmp_arr,
    }, index=df.index)
    return feat


def add_causal_fold_features(feat_df, d, cutoff):
    """Fit causal exogenous Ridge strictly on `t < cutoff` and inject lagged residuals."""
    end_idx = min(len(feat_df), cutoff + C.HORIZON)
    sub = feat_df.iloc[:end_idx].copy()
    day_idx = sub['day_idx'].to_numpy(dtype='int64')

    tr_mask = (sub['t'] < cutoff) & sub['lmp'].notna() & sub['fuel_price'].notna()
    X_fit = sub.loc[tr_mask, _EXOG_CURR_COLS].to_numpy(dtype='float64')
    y_fit = sub.loc[tr_mask, 'lmp'].to_numpy(dtype='float64')

    sc_ex = StandardScaler()
    reg_ex = Ridge(alpha=50.0).fit(sc_ex.fit_transform(X_fit), y_fit)

    resid_curr = pd.Series(np.nan, index=sub.index, dtype='float64')
    resid_curr.loc[tr_mask] = y_fit - reg_ex.predict(sc_ex.transform(X_fit))

    lag_h = C.DAY_HOURS * d
    sub['exog_resid_lag'] = resid_curr.shift(lag_h).to_numpy(dtype='float64')
    roll168_resid = resid_curr.rolling(168, min_periods=48).mean()
    sub['exog_resid_7d_mean'] = _day_end_stat_shifted(roll168_resid, day_idx, d)

    n_days = int(day_idx.max()) + 1
    d_res_curr = resid_curr.groupby(day_idx).mean().reindex(range(n_days)).to_numpy(dtype='float64')
    sub['d_exog_resid_lag'] = _broadcast_daily_shifted(d_res_curr, day_idx, d)
    sub['d_exog_resid_7d_mean'] = sub['exog_resid_7d_mean'].to_numpy(dtype='float64')
    return sub


def build_fold_data(base_feat_d, d, cutoff, feature_cols, extra_required=()):
    """Extract strictly leak-free (train_df, test_df) for horizon d at midnight `cutoff`."""
    sub = add_causal_fold_features(base_feat_d, d, cutoff)
    req = list(dict.fromkeys(list(feature_cols) + list(extra_required)))

    test_start = cutoff + (d - 1) * C.DAY_HOURS
    test_end = test_start + C.DAY_HOURS

    tr = sub.iloc[:cutoff]
    valid_tr = tr[req].notna().all(axis=1) & tr['lmp'].notna()
    tr = tr.loc[valid_tr]

    te = sub.iloc[test_start:test_end]
    if te[req].isna().any().any():
        bad = [c for c in req if te[c].isna().any()]
        raise ValueError(f"NaN in test features at cutoff={cutoff}, d={d}: {bad}")
    return tr, te


def verify_zero_leakage(df_raw, d, cutoff, feature_cols, extra_required=()):
    """Hard structural proof of zero leakage: wipe future lmp & fuel_price to NaN at t >= cutoff."""
    df_masked = df_raw.iloc[:cutoff + C.HORIZON].copy()
    df_masked.loc[df_masked['t'] >= cutoff, ['lmp', 'fuel_price']] = np.nan
    base_masked = build_base_horizon_frame(df_masked, d)
    _, te_masked = build_fold_data(base_masked, d, cutoff, feature_cols, extra_required=extra_required)
    req = list(dict.fromkeys(list(feature_cols) + list(extra_required)))
    if te_masked[req].isna().any().any():
        raise AssertionError(f"LEAKAGE DETECTED at cutoff={cutoff}, d={d}!")
    return te_masked
