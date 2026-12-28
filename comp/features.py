"""Direct 2-Horizon leak-free feature engineering for the INFORMS ENRE LMP Challenge.

Round-4 additions (100% causal, zero leakage, zero external data):
  1. Per-hour causal adaptive local-level detrending (`exog_hr_lag`, `exog_hr_ewm{3,7,14}d`):
     Fits 24 separate per-hour exogenous Ridge regressions strictly on `t < cutoff`, then
     tracks the slowly-varying unobserved grid state (hydro/outages/congestion/BESS) via
     per-hour causal EWMAs shifted by 24*d hours.
  2. Day-Ahead SCUC cross-hour coupling:
     - Same-day diurnal block known-future net load (`day_ov_net`, `day_mid_net`, `day_eve_net`,
       `day_mid_sol`, `day_eve_net_vs_7d`)
     - Within-day forward SCUC lead ramps (`net_lead1`, `net_lead2`, `load_lead2`, clamped at
       hour 23 so Day+2 never peeks beyond the 48h test window)
     - 48h two-day SCUC coupling (`other_day_eve_net`, `other_day_min_net`: Day+1 sees Day+2
       and Day+2 sees Day+1 — both 100% present in the 48h test window!)
     - Day-0 neighboring hours (`lmp_d0_hm1`, `lmp_d0_hp1`, clamped within Day 0) and Day-0
       diurnal block LMP levels (`lmp_d0_ov_mean`, `lmp_d0_mid_mean`, `lmp_d0_eve_mean`).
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


def _same_hr_7d_mean(series, lag_h):
    """Mean of `series.shift(lag_h + k*24)` for k = 0..6 (strictly Day -6 .. Day 0)."""
    mat = np.column_stack([
        series.shift(lag_h + k * C.DAY_HOURS).to_numpy(dtype='float64') for k in range(7)
    ])
    return np.mean(mat, axis=1)


def _within_day_lead_diff(series, day_idx, k):
    """`series(h + k) - series(h)` strictly WITHIN each 24h day (zero boundary peek past hr 23)."""
    shifted = series.groupby(day_idx).shift(-k).groupby(day_idx).ffill()
    return (shifted - series).to_numpy(dtype='float64')


def _day0_neighbor_lmp(lmp_arr, day_idx, d, offset):
    """Day-0 LMP at `clip(hour + offset, 0, 23)` strictly on `day_idx - d` (zero midnight leak)."""
    n_rows = len(lmp_arr)
    n_full = n_rows // C.DAY_HOURS
    mat = lmp_arr[:n_full * C.DAY_HOURS].reshape(n_full, C.DAY_HOURS)
    hrs = np.clip(np.arange(C.DAY_HOURS) + offset, 0, C.DAY_HOURS - 1)
    shifted_cols = mat[:, hrs]   # (n_full, 24)

    out_mat = np.full((n_full, C.DAY_HOURS), np.nan, dtype='float64')
    if d < n_full:
        out_mat[d:] = shifted_cols[:-d]
    out = np.full(n_rows, np.nan, dtype='float64')
    out[:n_full * C.DAY_HOURS] = out_mat.ravel()
    return out


def build_base_horizon_frame(df, d):
    """Build all static + strictly lagged hourly, SCUC-block, and daily features for horizon d."""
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
    sp_s = pd.Series(solar_pen_sys, index=df.index)
    load_excess_10_sq = np.maximum(load_loc - C.SCARCITY_LOAD_KINK, 0.0) ** 2

    # Second annual harmonic for per-hour exogenous Ridge
    day_cont = df['t'].to_numpy(dtype='float64') / 24.0
    woy_sin2 = np.sin(4.0 * np.pi * day_cont / 365.25)
    woy_cos2 = np.cos(4.0 * np.pi * day_cont / 365.25)

    # --- Daily & Diurnal-Block SCUC Known-Future Aggregates -------------------------------
    tmp_ex = pd.DataFrame({
        'day_idx': day_idx,
        'hour': hours,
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

    # Same-day diurnal block aggregates (Overnight [0-5,22-23], Midday [10-15], Evening [17-21])
    d_ov_net = tmp_ex[tmp_ex['hour'].isin(C.OVERNIGHT_HOURS)].groupby('day_idx')['net_scaled'].mean().reindex(range(n_days)).to_numpy(dtype='float64')
    d_mid_net = tmp_ex[tmp_ex['hour'].between(10, 15)].groupby('day_idx')['net_scaled'].mean().reindex(range(n_days)).to_numpy(dtype='float64')
    d_eve_net = tmp_ex[tmp_ex['hour'].isin(C.EVENING_HOURS)].groupby('day_idx')['net_scaled'].mean().reindex(range(n_days)).to_numpy(dtype='float64')
    d_mid_sol = tmp_ex[tmp_ex['hour'].between(10, 15)].groupby('day_idx')['sol_sys'].mean().reindex(range(n_days)).to_numpy(dtype='float64')

    day_ov_net = _broadcast_daily_shifted(d_ov_net, day_idx, 0)
    day_mid_net = _broadcast_daily_shifted(d_mid_net, day_idx, 0)
    day_eve_net = _broadcast_daily_shifted(d_eve_net, day_idx, 0)
    day_mid_sol = _broadcast_daily_shifted(d_mid_sol, day_idx, 0)

    d_eve_net_7d = pd.Series(d_eve_net).rolling(7, min_periods=5).mean().to_numpy(dtype='float64')
    day_eve_net_vs_7d = day_eve_net - _broadcast_daily_shifted(d_eve_net_7d, day_idx, d)

    # 48h Two-Day SCUC Coupling:
    #   d=1 (Day+1) reads day_idx + 1 (Day+2, inside 48h test window!)
    #   d=2 (Day+2) reads day_idx - 1 (Day+1, inside 48h test window!)
    other_shift = -1 if d == 1 else 1
    other_day_eve_net = _broadcast_daily_shifted(d_eve_net, day_idx, other_shift)
    other_day_min_net = _broadcast_daily_shifted(d_net_min, day_idx, other_shift)
    # Fill very last row if train-only frame ends on Day+1 with no Day+2
    other_day_eve_net = np.where(np.isfinite(other_day_eve_net), other_day_eve_net, day_eve_net)
    other_day_min_net = np.where(np.isfinite(other_day_min_net), other_day_min_net, _broadcast_daily_shifted(d_net_min, day_idx, 0))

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

    # Within-day forward SCUC lead ramps (zero boundary peek past hr 23!)
    net_lead1 = _within_day_lead_diff(net_s, day_idx, 1)
    net_lead2 = _within_day_lead_diff(net_s, day_idx, 2)
    load_lead2 = _within_day_lead_diff(df['load_local'], day_idx, 2)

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

    lmp_d0_hm1 = _day0_neighbor_lmp(lmp_arr, day_idx, d, -1)
    lmp_d0_hp1 = _day0_neighbor_lmp(lmp_arr, day_idx, d, +1)

    same_hr_lags = np.column_stack([
        lmp.shift(lag_h + k * C.DAY_HOURS).to_numpy(dtype='float64') for k in range(7)
    ])
    lmp_7d_same_hr_mean = np.mean(same_hr_lags, axis=1)
    lmp_7d_same_hr_std = np.std(same_hr_lags, axis=1)
    lmp_d0_vs_7d = lmp_lag_min - lmp_7d_same_hr_mean

    # Day-0 diurnal block LMP levels (strictly shifted by d days)
    tmp_lmp = pd.DataFrame({'day_idx': day_idx, 'hour': hours, 'lmp': lmp_arr})
    d_lmp_mean = tmp_lmp.groupby('day_idx')['lmp'].mean().reindex(range(n_days)).to_numpy(dtype='float64')
    d_lmp_ov = tmp_lmp[tmp_lmp['hour'].isin(C.OVERNIGHT_HOURS)].groupby('day_idx')['lmp'].mean().reindex(range(n_days)).to_numpy(dtype='float64')
    d_lmp_mid = tmp_lmp[tmp_lmp['hour'].between(10, 15)].groupby('day_idx')['lmp'].mean().reindex(range(n_days)).to_numpy(dtype='float64')
    d_lmp_eve = tmp_lmp[tmp_lmp['hour'].isin(C.EVENING_HOURS)].groupby('day_idx')['lmp'].mean().reindex(range(n_days)).to_numpy(dtype='float64')

    lmp_d0_ov_mean = _broadcast_daily_shifted(d_lmp_ov, day_idx, d)
    lmp_d0_mid_mean = _broadcast_daily_shifted(d_lmp_mid, day_idx, d)
    lmp_d0_eve_mean = _broadcast_daily_shifted(d_lmp_eve, day_idx, d)

    d_lmp_lag_min = _broadcast_daily_shifted(d_lmp_mean, day_idx, d)
    d_lmp_lag_next = _broadcast_daily_shifted(d_lmp_mean, day_idx, d + 1)
    d_lmp_lag_168h = _broadcast_daily_shifted(d_lmp_mean, day_idx, 7)
    d_lmp_7d_mean_arr = pd.Series(d_lmp_mean).rolling(7, min_periods=7).mean().to_numpy(dtype='float64')
    d_lmp_7d_mean = _broadcast_daily_shifted(d_lmp_7d_mean_arr, day_idx, d)

    # Day-0 hr-23 frozen rolling LMP summaries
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
        'day_mid_sol': day_mid_sol,
        'day_eve_net_vs_7d': day_eve_net_vs_7d,
        'other_day_eve_net': other_day_eve_net,
        'other_day_min_net': other_day_min_net,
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
        'net_lead1': net_lead1,
        'net_lead2': net_lead2,
        'load_lead2': load_lead2,
        'load_delta_lag': load_delta_lag,
        'solar_delta_lag': solar_delta_lag,
        'net_load_vs_7d': net_load_vs_7d,
        'load_vs_7d': load_vs_7d,
        'solar_pen_vs_7d': solar_pen_vs_7d,
        'lmp_lag_min': lmp_lag_min,
        'lmp_lag_next': lmp_lag_next,
        'lmp_d0_hm1': lmp_d0_hm1,
        'lmp_d0_hp1': lmp_d0_hp1,
        'lmp_d0_ov_mean': lmp_d0_ov_mean,
        'lmp_d0_mid_mean': lmp_d0_mid_mean,
        'lmp_d0_eve_mean': lmp_d0_eve_mean,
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
    """Fit strictly causal fold features on `t < cutoff`:
      1. Global causal exogenous Ridge (`exog_resid_lag`, `exog_resid_7d_mean`)
      2. 24 Per-Hour causal exogenous Ridges + Per-Hour Adaptive EWMA State Waves
         (`exog_hr_lag`, `exog_hr_ewm3d`, `exog_hr_ewm7d`, `exog_hr_ewm14d`,
          `d_exog_hr_ewm7d_mean`) — tracks the non-stationary ±0.35 market state wave!
    """
    end_idx = min(len(feat_df), cutoff + C.HORIZON)
    sub = feat_df.iloc[:end_idx].copy()
    day_idx = sub['day_idx'].to_numpy(dtype='int64')
    hours = sub['hour'].to_numpy(dtype='int64')
    lag_h = C.DAY_HOURS * d
    n_days = int(day_idx.max()) + 1

    tr_mask = (sub['t'] < cutoff) & sub['lmp'].notna() & sub['fuel_price'].notna()
    X_all_ex = sub[_EXOG_CURR_COLS].to_numpy(dtype='float64')
    y_all = sub['lmp'].to_numpy(dtype='float64')

    # --- 1. Global causal exogenous residual (kept for R1 exact backward compatibility) ---
    sc_g = StandardScaler()
    X_tr_g = sc_g.fit_transform(X_all_ex[tr_mask])
    reg_g = Ridge(alpha=50.0).fit(X_tr_g, y_all[tr_mask])

    res_g = pd.Series(np.nan, index=sub.index, dtype='float64')
    res_g.loc[tr_mask] = y_all[tr_mask] - reg_g.predict(X_tr_g)
    sub['exog_resid_lag'] = res_g.shift(lag_h).to_numpy(dtype='float64')
    roll168_g = res_g.rolling(168, min_periods=48).mean()
    sub['exog_resid_7d_mean'] = _day_end_stat_shifted(roll168_g, day_idx, d)

    d_res_g = res_g.groupby(day_idx).mean().reindex(range(n_days)).to_numpy(dtype='float64')
    sub['d_exog_resid_lag'] = _broadcast_daily_shifted(d_res_g, day_idx, d)
    sub['d_exog_resid_7d_mean'] = sub['exog_resid_7d_mean'].to_numpy(dtype='float64')

    # --- 2. Per-Hour Causal Adaptive Local-Level State Filter (24 hourly Ridges + EWMAs) --
    res_hr = np.full(len(sub), np.nan, dtype='float64')
    tr_np = tr_mask.to_numpy()
    for h in range(C.DAY_HOURS):
        mh = tr_np & (hours == h)
        if mh.sum() >= 30:
            sc_h = StandardScaler()
            Xh = sc_h.fit_transform(X_all_ex[mh])
            reg_h = Ridge(alpha=20.0).fit(Xh, y_all[mh])
            res_hr[mh] = y_all[mh] - reg_h.predict(Xh)

    res_hr_s = pd.Series(res_hr, index=sub.index, dtype='float64')
    sub['exog_hr_lag'] = res_hr_s.shift(lag_h).to_numpy(dtype='float64')

    # Compute per-hour causal EWMAs strictly along observed rows (t < cutoff), then shift by 24*d
    for hl in (3, 7, 14):
        ewm_curr = np.full(len(sub), np.nan, dtype='float64')
        for h in range(C.DAY_HOURS):
            idx_h = np.where((hours == h) & (sub['t'].to_numpy() < cutoff))[0]
            if len(idx_h) > 0:
                s_h = pd.Series(res_hr[idx_h]).ewm(halflife=hl, min_periods=2).mean().to_numpy()
                ewm_curr[idx_h] = s_h
        sub[f'exog_hr_ewm{hl}d'] = pd.Series(ewm_curr, index=sub.index).shift(lag_h).to_numpy(dtype='float64')

    # Daily-mean of exog_hr_ewm7d for the Daily-Level reconciliation model
    d_ewm7 = sub.groupby('day_idx')['exog_hr_ewm7d'].mean().reindex(range(n_days)).to_numpy(dtype='float64')
    sub['d_exog_hr_ewm7d_mean'] = _broadcast_daily_shifted(d_ewm7, day_idx, 0)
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
