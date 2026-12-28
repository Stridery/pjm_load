"""Direct 2-Horizon leak-free feature engineering for the INFORMS ENRE LMP Challenge.

Phase-1 (Round 5) Systematic Fix in `add_causal_fold_features`:
  - Fixes training-set in-sample lookahead in `exog_hr` residuals!
  - Inside `t < cutoff`, per-hour exogenous Ridges are evaluated via **5-Block Chronological
    Out-of-Fold CV** so that training-row residuals AND Day-0 residuals (block 4, predicted by
    a Ridge fitted strictly on blocks 0..3) share the EXACT same out-of-sample noise distribution.
  - Hard zero-leakage verified by wiping `lmp` and `fuel_price` to NaN at `t >= cutoff`.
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
    'load_local',
    'load_system',
    'solar_system',
    'is_weekend',
    'woy_sin',
    'woy_cos',
    'woy_sin2',
    'woy_cos2',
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


def _within_day_lead_diff(series, day_idx, k):
    """`series(h + k) - series(h)` strictly WITHIN each 24h day (zero boundary peek past hr 23)."""
    shifted = series.groupby(day_idx).shift(-k).groupby(day_idx).ffill()
    return (shifted - series).to_numpy(dtype='float64')


def _oof_block_ridge_residuals(X, y, alpha=20.0, n_blocks=5):
    """5-Block Chronological Out-of-Fold Ridge residuals.

    Every block's residuals are predicted strictly out-of-sample by a Ridge fitted on the
    other `n_blocks - 1` blocks, so the final block (ending at Day 0) and earlier training
    blocks share the exact same out-of-sample error variance (eliminating train/test mismatch).
    """
    n = len(y)
    res = np.full(n, np.nan, dtype='float64')
    if n < 30:
        return res
    blocks = np.array_split(np.arange(n), n_blocks)
    for b in range(n_blocks):
        va_idx = blocks[b]
        tr_idx = np.concatenate([blocks[j] for j in range(n_blocks) if j != b])
        sc = StandardScaler()
        Xtr = sc.fit_transform(X[tr_idx])
        Xva = sc.transform(X[va_idx])
        reg = Ridge(alpha=alpha).fit(Xtr, y[tr_idx])
        res[va_idx] = y[va_idx] - reg.predict(Xva)
    return res


def build_base_horizon_frame(df, d):
    """Build all static + strictly lagged hourly and SCUC-block features for horizon d."""
    if d not in C.HORIZONS:
        raise ValueError(f"Horizon d must be in {C.HORIZONS}, got {d}")

    lag_h = C.DAY_HOURS * d
    day_idx = df['day_idx'].to_numpy(dtype='int64')
    hours = df['hour'].to_numpy(dtype='int64')
    n_days = int(day_idx.max()) + 1

    load_loc = df['load_local'].to_numpy(dtype='float64')
    load_sys = df['load_system'].to_numpy(dtype='float64')
    sol_loc = df['solar_local'].to_numpy(dtype='float64')
    sol_sys = df['solar_system'].to_numpy(dtype='float64')

    # --- Physics-aligned exogenous quantities (100% known in 48h test) --------------------
    net_scaled = load_loc - C.SOLAR_NET_SCALE * sol_sys
    net_s = pd.Series(net_scaled, index=df.index)
    curtail_hinge = np.maximum(C.CURTAIL_NET_KINK - net_scaled, 0.0)
    curtail_hinge_sq = curtail_hinge ** 2
    solar_pen_sys = sol_sys / np.maximum(load_sys, 1e-3)
    load_excess_10_sq = np.maximum(load_loc - C.SCARCITY_LOAD_KINK, 0.0) ** 2

    day_cont = df['t'].to_numpy(dtype='float64') / 24.0
    woy_sin2 = np.sin(4.0 * np.pi * day_cont / 365.25)
    woy_cos2 = np.cos(4.0 * np.pi * day_cont / 365.25)

    # --- Daily & Diurnal-Block SCUC Known-Future Aggregates -------------------------------
    tmp_ex = pd.DataFrame({
        'day_idx': day_idx,
        'hour': hours,
        'load_loc': load_loc,
        'net_scaled': net_scaled,
    })
    dg = tmp_ex.groupby('day_idx')
    d_load_loc_max = dg['load_loc'].max().reindex(range(n_days)).to_numpy(dtype='float64')
    d_net_min = dg['net_scaled'].min().reindex(range(n_days)).to_numpy(dtype='float64')
    d_net_max = dg['net_scaled'].max().reindex(range(n_days)).to_numpy(dtype='float64')

    d_ov_net = tmp_ex[tmp_ex['hour'].isin(C.OVERNIGHT_HOURS)].groupby('day_idx')['net_scaled'].mean().reindex(range(n_days)).to_numpy(dtype='float64')
    d_mid_net = tmp_ex[tmp_ex['hour'].between(10, 15)].groupby('day_idx')['net_scaled'].mean().reindex(range(n_days)).to_numpy(dtype='float64')
    d_eve_net = tmp_ex[tmp_ex['hour'].isin(C.EVENING_HOURS)].groupby('day_idx')['net_scaled'].mean().reindex(range(n_days)).to_numpy(dtype='float64')

    day_ov_net = _broadcast_daily_shifted(d_ov_net, day_idx, 0)
    day_mid_net = _broadcast_daily_shifted(d_mid_net, day_idx, 0)
    day_eve_net = _broadcast_daily_shifted(d_eve_net, day_idx, 0)

    # 48h Two-Day SCUC Coupling (Day+1 sees Day+2 evening net load; Day+2 sees Day+1's)
    other_shift = -1 if d == 1 else 1
    other_day_eve_net = _broadcast_daily_shifted(d_eve_net, day_idx, other_shift)
    other_day_eve_net = np.where(np.isfinite(other_day_eve_net), other_day_eve_net, day_eve_net)

    daily_max_load_loc = _broadcast_daily_shifted(d_load_loc_max, day_idx, 0)
    daily_min_net_load = _broadcast_daily_shifted(d_net_min, day_idx, 0)
    daily_net_load_range = _broadcast_daily_shifted(d_net_max - d_net_min, day_idx, 0)

    load_rel_daily_max = load_loc / np.maximum(daily_max_load_loc, 1e-3)
    load_diff_loc_sys = load_loc - load_sys
    solar_diff_loc_sys = sol_loc - C.SOLAR_LOCAL_RATIO * sol_sys

    load_loc_ramp_3h = df['load_local'].diff(3).to_numpy(dtype='float64')
    net_lead1 = _within_day_lead_diff(net_s, day_idx, 1)
    load_lead2 = _within_day_lead_diff(df['load_local'], day_idx, 2)

    load_delta_lag = (df['load_local'] - df['load_local'].shift(lag_h)).to_numpy(dtype='float64')
    solar_delta_lag = (df['solar_system'] - df['solar_system'].shift(lag_h)).to_numpy(dtype='float64')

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

    fuel_vol_7d = _broadcast_daily_shifted(daily_fuel_vol7.to_numpy(dtype='float64'), day_idx, d)
    fuel_abs_chg_1d = _broadcast_daily_shifted(daily_fuel_abs1.to_numpy(dtype='float64'), day_idx, d)

    net_scaled_x_fuel = net_scaled * fuel_lag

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
        'woy_sin2': woy_sin2,
        'woy_cos2': woy_cos2,
        'load_local': load_loc,
        'load_system': load_sys,
        'solar_system': sol_sys,
        'solar_local': sol_loc,
        'net_load_scaled': net_scaled,
        'curtail_hinge': curtail_hinge,
        'curtail_hinge_sq': curtail_hinge_sq,
        'solar_pen_sys': solar_pen_sys,
        'load_excess_10_sq': load_excess_10_sq,
        'day_ov_net': day_ov_net,
        'day_mid_net': day_mid_net,
        'day_eve_net': day_eve_net,
        'other_day_eve_net': other_day_eve_net,
        'daily_max_load_loc': daily_max_load_loc,
        'daily_min_net_load': daily_min_net_load,
        'daily_net_load_range': daily_net_load_range,
        'load_rel_daily_max': load_rel_daily_max,
        'load_diff_loc_sys': load_diff_loc_sys,
        'solar_diff_loc_sys': solar_diff_loc_sys,
        'load_loc_ramp_3h': load_loc_ramp_3h,
        'net_lead1': net_lead1,
        'load_lead2': load_lead2,
        'load_delta_lag': load_delta_lag,
        'solar_delta_lag': solar_delta_lag,
        'lmp_lag_min': lmp_lag_min,
        'lmp_lag_next': lmp_lag_next,
        'lmp_7d_same_hr_mean': lmp_7d_same_hr_mean,
        'lmp_7d_same_hr_std': lmp_7d_same_hr_std,
        'lmp_lag_168h': lmp_lag_168h,
        'lmp_cutoff_h23': lmp_cutoff_h23,
        'lmp_prev_7d_p05': lmp_prev_7d_p05,
        'lmp_prev_7d_p95': lmp_prev_7d_p95,
        'lmp_prev_7d_iqr': lmp_prev_7d_iqr,
        'fuel_lag': fuel_lag,
        'fuel_vol_7d': fuel_vol_7d,
        'fuel_abs_chg_1d': fuel_abs_chg_1d,
        'net_scaled_x_fuel': net_scaled_x_fuel,
        # Helper columns used strictly on historical rows (t < cutoff)
        'fuel_price': fuel.to_numpy(dtype='float64'),
        'net_scaled_x_fuel_curr': net_scaled * fuel.to_numpy(dtype='float64'),
        'lmp': lmp_arr,
    }, index=df.index)
    return feat


def add_causal_fold_features(feat_df, d, cutoff):
    """Fit strictly causal 5-block OOF fold features on `t < cutoff`:
      1. Global 5-block OOF exogenous Ridge (`exog_resid_lag`, `exog_resid_7d_mean`)
      2. 24 Per-Hour 5-block OOF exogenous Ridges + Per-Hour Adaptive EWMA State Waves
         (`exog_hr_lag`, `exog_hr_ewm3d`, `exog_hr_ewm7d`) — identical OOF noise distribution
         across training rows and Day-0 test lags!
    """
    end_idx = min(len(feat_df), cutoff + C.HORIZON)
    sub = feat_df.iloc[:end_idx].copy()
    day_idx = sub['day_idx'].to_numpy(dtype='int64')
    hours = sub['hour'].to_numpy(dtype='int64')
    lag_h = C.DAY_HOURS * d

    tr_mask = (sub['t'] < cutoff) & sub['lmp'].notna() & sub['fuel_price'].notna()
    tr_idx = np.where(tr_mask.to_numpy())[0]
    X_all_ex = sub[_EXOG_CURR_COLS].to_numpy(dtype='float64')
    y_all = sub['lmp'].to_numpy(dtype='float64')

    # --- 1. Global 5-Block OOF exogenous residual ---
    res_g = np.full(len(sub), np.nan, dtype='float64')
    res_g[tr_idx] = _oof_block_ridge_residuals(X_all_ex[tr_idx], y_all[tr_idx], alpha=50.0, n_blocks=5)
    res_g_s = pd.Series(res_g, index=sub.index, dtype='float64')
    sub['exog_resid_lag'] = res_g_s.shift(lag_h).to_numpy(dtype='float64')
    roll168_g = res_g_s.rolling(168, min_periods=48).mean()
    sub['exog_resid_7d_mean'] = _day_end_stat_shifted(roll168_g, day_idx, d)

    # --- 2. Per-Hour 5-Block OOF exogenous residual + causal per-hour EWMAs ---
    res_hr = np.full(len(sub), np.nan, dtype='float64')
    tr_np = tr_mask.to_numpy()
    for h in range(C.DAY_HOURS):
        idx_h = np.where(tr_np & (hours == h))[0]
        if len(idx_h) >= 30:
            res_hr[idx_h] = _oof_block_ridge_residuals(
                X_all_ex[idx_h], y_all[idx_h], alpha=20.0, n_blocks=5
            )

    res_hr_s = pd.Series(res_hr, index=sub.index, dtype='float64')
    sub['exog_hr_lag'] = res_hr_s.shift(lag_h).to_numpy(dtype='float64')

    for hl in (3, 7):
        ewm_curr = np.full(len(sub), np.nan, dtype='float64')
        for h in range(C.DAY_HOURS):
            idx_h = np.where((hours == h) & (sub['t'].to_numpy() < cutoff))[0]
            if len(idx_h) > 0:
                ewm_curr[idx_h] = pd.Series(res_hr[idx_h]).ewm(halflife=hl, min_periods=2).mean().to_numpy()
        sub[f'exog_hr_ewm{hl}d'] = pd.Series(ewm_curr, index=sub.index).shift(lag_h).to_numpy(dtype='float64')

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
