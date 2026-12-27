"""Direct 2-Horizon leak-free feature engineering for the INFORMS ENRE LMP Challenge.

Information barrier strictly enforced for horizon d in {1, 2} (Day+1 vs Day+2):
  - All exogenous features (load_local, load_system, solar_local, solar_system, calendar)
    are known across the 48h forecast window.
  - All lmp and fuel_price features are strictly lagged by >= 24*d hours, and all rolling
    window statistics (prev 7d p05/p95/IQR, fuel volatility, cutoff hr-23 LMP, daily level
    anchors) are frozen at Day 0 hour 23 (index `cutoff - 1`).
  - Causal fold-fitted models (strictly fitted on rows `t < cutoff`):
      1. `exog_resid_lag` & `exog_resid_7d_mean` (causal exogenous Ridge residual)
      2. Stage 0 Market-Microstructure Fuel Forecaster (`fuel_hat`, `fuel_hat_delta`,
         `net_scaled_x_fuel_hat`, `expected_fuel_std`) leveraging the exact 100% Sat=Sun=Mon
         ICE weekend natural gas lock + known-future daily load shifts + fuel mean reversion.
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


def _last_same_daytype_lmp(lmp_arr, is_wknd_arr, day_idx, d):
    """For each (day_idx, hour), return the most recent OBSERVED LMP at the SAME clock hour
    and SAME day-type (weekday vs weekend) on or before `day_idx - d`.

    Prevents weekend-to-weekday transition distortion when Day 0 is Sunday and Day+1 is Monday.
    """
    n_rows = len(lmp_arr)
    n_days = int(day_idx.max()) + 1
    # Reshape to (n_days, 24) assuming contiguous full days (true for train & 48h test)
    n_full = n_rows // C.DAY_HOURS
    lmp_mat = lmp_arr[:n_full * C.DAY_HOURS].reshape(n_full, C.DAY_HOURS)
    wknd_day = is_wknd_arr[:n_full * C.DAY_HOURS:C.DAY_HOURS].astype('int64')

    # Maintain running last-seen 24h vector for day_type in {0 (weekday), 1 (weekend)}
    last_seen = {0: np.full(C.DAY_HOURS, np.nan), 1: np.full(C.DAY_HOURS, np.nan)}
    out_mat = np.full((n_full, C.DAY_HOURS), np.nan, dtype='float64')

    for day in range(n_full):
        obs_day = day - d
        if obs_day >= 0:
            v = lmp_mat[obs_day]
            if np.isfinite(v).all():
                last_seen[int(wknd_day[obs_day])] = v
        out_mat[day] = last_seen[int(wknd_day[day])]

    out = np.full(n_rows, np.nan, dtype='float64')
    out[:n_full * C.DAY_HOURS] = out_mat.ravel()
    return out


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
    is_wknd = df['is_weekend'].to_numpy(dtype='float64')
    weekday = df['weekday'].to_numpy(dtype='float64')

    # --- Physics-aligned exogenous quantities (100% known in test) ------------------------
    net_scaled = load_loc - C.SOLAR_NET_SCALE * sol_sys
    curtail_hinge = np.maximum(C.CURTAIL_NET_KINK - net_scaled, 0.0)
    curtail_hinge_sq = curtail_hinge ** 2
    solar_pen_sys = sol_sys / np.maximum(load_sys, 1e-3)
    load_excess_10_sq = np.maximum(load_loc - C.SCARCITY_LOAD_KINK, 0.0) ** 2

    # Centered 3h rolling mean of solar_pen_sys (100% known in 48h test, captures curtailment belly)
    sp_s = pd.Series(solar_pen_sys, index=df.index)
    solar_pen_roll3h = (
        0.25 * sp_s.shift(1).bfill() + 0.50 * sp_s + 0.25 * sp_s.shift(-1).ffill()
    ).to_numpy(dtype='float64')

    # Daily known-future exogenous aggregates (safe across train + 48h test)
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
    d_curtail_mean = dg['curtail'].mean().reindex(range(n_days)).to_numpy(dtype='float64')
    d_scarcity_mean = dg['scarcity'].mean().reindex(range(n_days)).to_numpy(dtype='float64')
    d_sol_to_load = d_sol_sys_mean / np.maximum(d_load_sys_mean, 1e-3)

    daily_max_load_loc = _broadcast_daily_shifted(d_load_loc_max, day_idx, 0)
    daily_mean_load_loc = _broadcast_daily_shifted(d_load_loc_mean, day_idx, 0)
    daily_mean_load_sys = _broadcast_daily_shifted(d_load_sys_mean, day_idx, 0)
    daily_mean_sol_sys = _broadcast_daily_shifted(d_sol_sys_mean, day_idx, 0)
    daily_mean_net_load = _broadcast_daily_shifted(d_net_mean, day_idx, 0)
    daily_min_net_load = _broadcast_daily_shifted(d_net_min, day_idx, 0)
    daily_solar_to_load = _broadcast_daily_shifted(d_sol_to_load, day_idx, 0)
    daily_mean_curtail = _broadcast_daily_shifted(d_curtail_mean, day_idx, 0)
    daily_mean_scarcity = _broadcast_daily_shifted(d_scarcity_mean, day_idx, 0)

    d_load_loc_chg = daily_mean_load_loc - _broadcast_daily_shifted(d_load_loc_mean, day_idx, d)
    d_load_sys_chg = daily_mean_load_sys - _broadcast_daily_shifted(d_load_sys_mean, day_idx, d)
    d_sol_sys_chg = daily_mean_sol_sys - _broadcast_daily_shifted(d_sol_sys_mean, day_idx, d)
    d_net_load_chg = daily_mean_net_load - _broadcast_daily_shifted(d_net_mean, day_idx, d)

    load_rel_daily_max = load_loc / np.maximum(daily_max_load_loc, 1e-3)
    load_diff_loc_sys = load_loc - load_sys
    solar_diff_loc_sys = sol_loc - C.SOLAR_LOCAL_RATIO * sol_sys

    load_loc_ramp_3h = df['load_local'].diff(3).to_numpy(dtype='float64')
    solar_sys_ramp_3h = df['solar_system'].diff(3).to_numpy(dtype='float64')
    load_delta_lag = (df['load_local'] - df['load_local'].shift(lag_h)).to_numpy(dtype='float64')
    solar_delta_lag = (df['solar_system'] - df['solar_system'].shift(lag_h)).to_numpy(dtype='float64')
    net_load_delta_lag = (
        pd.Series(net_scaled, index=df.index) - pd.Series(net_scaled, index=df.index).shift(lag_h)
    ).to_numpy(dtype='float64')
    solar_pen_delta_lag = (sp_s - sp_s.shift(lag_h)).to_numpy(dtype='float64')

    is_weekend_lag = df['is_weekend'].shift(lag_h).to_numpy(dtype='float64')
    wknd_transition = is_wknd - is_weekend_lag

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
    lmp_delta_1d_7d = lmp_lag_min - lmp_7d_same_hr_mean

    lmp_last_same_daytype = _last_same_daytype_lmp(lmp_arr, is_wknd, day_idx, d)

    # Daily-mean LMP lags (for Daily-Level model & Orthogonal decomposition)
    d_lmp_mean = df.groupby('day_idx')['lmp'].mean().reindex(range(n_days)).to_numpy(dtype='float64')
    d_lmp_lag_min = _broadcast_daily_shifted(d_lmp_mean, day_idx, d)
    d_lmp_lag_next = _broadcast_daily_shifted(d_lmp_mean, day_idx, d + 1)
    d_lmp_lag_168h = _broadcast_daily_shifted(d_lmp_mean, day_idx, 7)
    d_lmp_7d_mean_arr = pd.Series(d_lmp_mean).rolling(7, min_periods=7).mean().to_numpy(dtype='float64')
    d_lmp_7d_mean = _broadcast_daily_shifted(d_lmp_7d_mean_arr, day_idx, d)

    # Same-daytype daily mean LMP (strictly <= day_idx - d)
    wknd_by_day = df.groupby('day_idx')['is_weekend'].first().reindex(range(n_days)).to_numpy(dtype='int64')
    last_d_lmp = {0: np.nan, 1: np.nan}
    d_lmp_same_dt_arr = np.full(n_days, np.nan, dtype='float64')
    for day in range(n_days):
        obs = day - d
        if obs >= 0 and np.isfinite(d_lmp_mean[obs]):
            last_d_lmp[int(wknd_by_day[obs])] = d_lmp_mean[obs]
        d_lmp_same_dt_arr[day] = last_d_lmp[int(wknd_by_day[day])]
    d_lmp_last_same_daytype = _broadcast_daily_shifted(d_lmp_same_dt_arr, day_idx, 0)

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
    daily_fuel_30d_mean = daily_fuel.rolling(30, min_periods=14).mean()

    fuel_vol_7d = _broadcast_daily_shifted(daily_fuel_vol7.to_numpy(dtype='float64'), day_idx, d)
    fuel_abs_chg_1d = _broadcast_daily_shifted(daily_fuel_abs1.to_numpy(dtype='float64'), day_idx, d)
    fuel_delta_7d = fuel_lag - _broadcast_daily_shifted(daily_fuel_7d_mean.to_numpy(dtype='float64'), day_idx, d)
    fuel_vs_30d = fuel_lag - _broadcast_daily_shifted(daily_fuel_30d_mean.to_numpy(dtype='float64'), day_idx, d)

    # --- Physics fuel interactions --------------------------------------------------------
    net_scaled_x_fuel = net_scaled * fuel_lag
    d_net_x_fuel_lag = daily_mean_net_load * fuel_lag

    feat = pd.DataFrame({
        't': df['t'].to_numpy(dtype='int64'),
        'day_idx': day_idx,
        'week': df['week'].to_numpy(dtype='int64'),
        'weekday': weekday,
        'hour': df['hour'].to_numpy(dtype='float64'),
        'hour_sin': df['hour_sin'].to_numpy(dtype='float64'),
        'hour_cos': df['hour_cos'].to_numpy(dtype='float64'),
        'is_weekend': is_wknd,
        'is_weekend_lag': is_weekend_lag,
        'wknd_transition': wknd_transition,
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
        'solar_pen_roll3h': solar_pen_roll3h,
        'load_excess_10_sq': load_excess_10_sq,
        'daily_max_load_loc': daily_max_load_loc,
        'daily_mean_load_loc': daily_mean_load_loc,
        'daily_mean_load_sys': daily_mean_load_sys,
        'daily_mean_sol_sys': daily_mean_sol_sys,
        'daily_mean_net_load': daily_mean_net_load,
        'daily_min_net_load': daily_min_net_load,
        'daily_solar_to_load': daily_solar_to_load,
        'daily_mean_curtail': daily_mean_curtail,
        'daily_mean_scarcity': daily_mean_scarcity,
        'd_load_loc_chg': d_load_loc_chg,
        'd_load_sys_chg': d_load_sys_chg,
        'd_sol_sys_chg': d_sol_sys_chg,
        'd_net_load_chg': d_net_load_chg,
        'load_rel_daily_max': load_rel_daily_max,
        'load_diff_loc_sys': load_diff_loc_sys,
        'solar_diff_loc_sys': solar_diff_loc_sys,
        'load_loc_ramp_3h': load_loc_ramp_3h,
        'solar_sys_ramp_3h': solar_sys_ramp_3h,
        'load_delta_lag': load_delta_lag,
        'solar_delta_lag': solar_delta_lag,
        'net_load_delta_lag': net_load_delta_lag,
        'solar_pen_delta_lag': solar_pen_delta_lag,
        'lmp_lag_min': lmp_lag_min,
        'lmp_lag_next': lmp_lag_next,
        'lmp_7d_same_hr_mean': lmp_7d_same_hr_mean,
        'lmp_7d_same_hr_std': lmp_7d_same_hr_std,
        'lmp_delta_1d_7d': lmp_delta_1d_7d,
        'lmp_lag_168h': lmp_lag_168h,
        'lmp_last_same_daytype': lmp_last_same_daytype,
        'lmp_cutoff_h23': lmp_cutoff_h23,
        'lmp_prev_7d_p05': lmp_prev_7d_p05,
        'lmp_prev_7d_p95': lmp_prev_7d_p95,
        'lmp_prev_7d_iqr': lmp_prev_7d_iqr,
        'd_lmp_lag_min': d_lmp_lag_min,
        'd_lmp_lag_next': d_lmp_lag_next,
        'd_lmp_7d_mean': d_lmp_7d_mean,
        'd_lmp_lag_168h': d_lmp_lag_168h,
        'd_lmp_last_same_daytype': d_lmp_last_same_daytype,
        'd_lmp_h23_d0': lmp_cutoff_h23,
        'd_lmp_curr_mean': _broadcast_daily_shifted(d_lmp_mean, day_idx, 0),
        'fuel_lag': fuel_lag,
        'fuel_vol_7d': fuel_vol_7d,
        'fuel_abs_chg_1d': fuel_abs_chg_1d,
        'fuel_delta_7d': fuel_delta_7d,
        'fuel_vs_30d': fuel_vs_30d,
        'net_scaled_x_fuel': net_scaled_x_fuel,
        'd_net_x_fuel_lag': d_net_x_fuel_lag,
        # Helper columns used strictly on historical rows (t < cutoff)
        'fuel_price': fuel.to_numpy(dtype='float64'),
        'net_scaled_x_fuel_curr': net_scaled * fuel.to_numpy(dtype='float64'),
        'lmp': lmp_arr,
    }, index=df.index)
    return feat


def add_causal_fold_features(feat_df, d, cutoff):
    """Inject fold-specific strictly causal features fitted ONLY on `t < cutoff`:
      1. `exog_resid_lag`, `exog_resid_7d_mean`, `d_exog_resid_lag`, `d_exog_resid_7d_mean`
      2. Stage 0 Market-Microstructure Fuel Forecaster (`fuel_hat`, `fuel_hat_delta`,
         `net_scaled_x_fuel_hat`, `d_net_x_fuel_hat`, `expected_fuel_std`)
    """
    end_idx = min(len(feat_df), cutoff + C.HORIZON)
    sub = feat_df.iloc[:end_idx].copy()
    day_idx = sub['day_idx'].to_numpy(dtype='int64')
    cutoff_day = cutoff // C.DAY_HOURS

    # --- 1. Causal exogenous residual (strictly t < cutoff) -------------------------------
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

    # Daily-mean causal exog residual for the Daily-Level model
    n_days = int(day_idx.max()) + 1
    d_res_curr = resid_curr.groupby(day_idx).mean().reindex(range(n_days)).to_numpy(dtype='float64')
    sub['d_exog_resid_lag'] = _broadcast_daily_shifted(d_res_curr, day_idx, d)
    sub['d_exog_resid_7d_mean'] = sub['exog_resid_7d_mean'].to_numpy(dtype='float64')

    # --- 2. Stage 0 Market-Microstructure Fuel Forecaster (strictly day < cutoff_day) -----
    # Aggregate to 1 row per day (hour 0 of each day holds all daily aggregates)
    d_rows = sub.iloc[::C.DAY_HOURS].copy().reset_index(drop=True)
    # Exact 100% ICE Weekend Natural Gas Package lock: Sat -> Sun (d=1), Sun/Sat -> Mon (d=1,2)
    wd = d_rows['weekday'].to_numpy(dtype='int64')
    locked = ((wd == 1) & (d == 1)) | (wd == 2)

    fuel_feats = pd.DataFrame({
        'fuel_lag': d_rows['fuel_lag'].to_numpy(dtype='float64'),
        'fuel_vs_30d': d_rows['fuel_vs_30d'].to_numpy(dtype='float64'),
        'd_load_sys_chg': d_rows['d_load_sys_chg'].to_numpy(dtype='float64'),
        'd_load_loc_chg': d_rows['d_load_loc_chg'].to_numpy(dtype='float64'),
        'd_sol_sys_chg': d_rows['d_sol_sys_chg'].to_numpy(dtype='float64'),
        **{f'wd_{w}': (wd == w).astype('float64') for w in range(1, 8)},
    })
    d_fuel_actual = d_rows['fuel_price'].to_numpy(dtype='float64') - d_rows['fuel_lag'].to_numpy(dtype='float64')
    tr_fuel_m = (
        (d_rows['day_idx'].to_numpy() < cutoff_day)
        & (~locked)
        & np.isfinite(d_fuel_actual)
        & fuel_feats.notna().all(axis=1).to_numpy()
    )

    sc_f = StandardScaler()
    Xf_tr = sc_f.fit_transform(fuel_feats.loc[tr_fuel_m].to_numpy(dtype='float64'))
    yf_tr = d_fuel_actual[tr_fuel_m]
    reg_f = Ridge(alpha=50.0).fit(Xf_tr, yf_tr)

    # Predict d_fuel_hat for all rows with finite fuel features (0.0 on locked Sat-Sun-Mon)
    d_fuel_hat = np.full(len(d_rows), np.nan, dtype='float64')
    ok_pred = fuel_feats.notna().all(axis=1).to_numpy()
    d_fuel_hat[ok_pred] = reg_f.predict(sc_f.transform(fuel_feats.loc[ok_pred].to_numpy(dtype='float64')))
    d_fuel_hat[locked] = 0.0

    # Expected residual fuel uncertainty by weekday (0.0 on locked days, learned on historical < cutoff_day)
    hist_res = np.full(len(d_rows), np.nan, dtype='float64')
    hist_res[tr_fuel_m] = yf_tr - reg_f.predict(Xf_tr)
    global_std = float(np.nanstd(hist_res[tr_fuel_m])) if tr_fuel_m.any() else 0.25
    exp_std_day = np.full(len(d_rows), global_std, dtype='float64')
    for w in range(1, 8):
        mw = (wd == w)
        if (w == 1 and d == 1) or (w == 2):
            exp_std_day[mw] = 0.0
        else:
            m_hist_w = tr_fuel_m & mw
            if m_hist_w.sum() >= 10:
                exp_std_day[mw] = float(np.std(hist_res[m_hist_w]))

    # Broadcast daily fuel_hat & expected_fuel_std back to hourly rows
    fuel_hat_delta_hr = _broadcast_daily_shifted(d_fuel_hat, day_idx, 0)
    fuel_hat_hr = sub['fuel_lag'].to_numpy(dtype='float64') + fuel_hat_delta_hr
    exp_fuel_std_hr = _broadcast_daily_shifted(exp_std_day, day_idx, 0)

    sub['fuel_hat'] = fuel_hat_hr
    sub['fuel_hat_delta'] = fuel_hat_delta_hr
    sub['net_scaled_x_fuel_hat'] = sub['net_load_scaled'].to_numpy(dtype='float64') * fuel_hat_hr
    sub['d_net_x_fuel_hat'] = sub['daily_mean_net_load'].to_numpy(dtype='float64') * fuel_hat_hr
    sub['expected_fuel_std'] = exp_fuel_std_hr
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
    """Hard structural proof of zero leakage: wipe future lmp & fuel_price to NaN at t >= cutoff,
    rebuild features from scratch, and verify test features have zero NaNs.
    """
    df_masked = df_raw.iloc[:cutoff + C.HORIZON].copy()
    df_masked.loc[df_masked['t'] >= cutoff, ['lmp', 'fuel_price']] = np.nan
    base_masked = build_base_horizon_frame(df_masked, d)
    _, te_masked = build_fold_data(base_masked, d, cutoff, feature_cols, extra_required=extra_required)
    req = list(dict.fromkeys(list(feature_cols) + list(extra_required)))
    if te_masked[req].isna().any().any():
        raise AssertionError(f"LEAKAGE DETECTED at cutoff={cutoff}, d={d}!")
    return te_masked
