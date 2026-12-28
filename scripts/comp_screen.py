"""Controlled Single-Factor Screening & Statistical Significance Suite (PACE 16 CPUs, ~8-10 min).

Philosophy:
  Before assembling the final Phase-3 ensemble, isolate EVERY structural, periodic, regime,
  weighting, and derived-feature hypothesis on the EXACT same fast single-LGBM backbone
  (`00_base_es88`) and judge each one with formal 52-week paired statistical tests:
    - Weekly Diebold-Mariano (DM) test with Newey-West HAC variance
    - Paired Wilcoxon signed-rank test + weekly win rate (w/52)
    - Paired weekly block bootstrap 95% confidence intervals
    - Dual-window seasonal consistency (Full-Year vs Last-70d / Jan-Feb / Extended Winter)
    - Pairwise residual correlation (measures genuine ensemble diversity)

Unified Output (single log + CSVs in `comp/runs/screen_r7/`):
  PART 1: Stage-0 Data-Relationship & Jan-Feb Extreme/Bias Forensics on `00_base_es88` residuals
  PART 2: 14 Strictly Isolated Single-Factor A/B Experiments (Groups A / B / C / D)
  PART 3: Zero-Cost In-Memory Complementarity Combinations + Statistical Significance Table
  PART 4: Interval OOF-Source A/B (Bidirectional 5-Block vs Forward Expanding 4-Fold + 6 CQR modes)
"""

import sys as _sys
import pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent))

import argparse
import os
import time
import warnings
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats as sp_stats

warnings.filterwarnings('ignore', message=".*eval_set.*deprecated.*")

from comp import config as C
from comp import cv, data, features as F, intervals, metrics, models, stats as S

# --- Locked Conservative Single-LGBM Preset (fast, clean, proven in Round 5 `01_r1_legacy_es88`) ---
LGBM_SCREEN = {
    'n_estimators': 1200,
    'learning_rate': 0.03,
    'max_depth': 5,
    'num_leaves': 20,
    'min_child_samples': 40,
    'subsample': 0.8,
    'subsample_freq': 1,
    'colsample_bytree': 0.75,
    'reg_alpha': 0.5,
    'reg_lambda': 10.0,
    'random_state': C.SEED,
    'verbosity': -1,
}

# Candidate New Derived Physics & Periodicity Features (Group D)
NEW_FEAT_7D = [
    'net_load_delta_7d',
    'solar_delta_7d',
    'load_delta_7d',
    'lmp_14d_wdtype_hr_mean',
]
NEW_FEAT_BESS_FUEL = [
    'day_solar_total',
    'day_solar_x_eve',
    'lmp_d0_eve_mid_spread',
    'lmp_d0_rel_daily',
    'fuel_ratio_30d',
    'fuel_chg_7d',
]
ALL_NEW_FEATS = NEW_FEAT_7D + NEW_FEAT_BESS_FUEL

DAILY_DELTA_FEATS = [
    'day_ov_net', 'day_mid_net', 'day_eve_net', 'other_day_eve_net',
    'daily_max_load_loc', 'daily_min_net_load', 'daily_net_load_range',
    'day_solar_total', 'is_weekend', 'woy_sin', 'woy_cos',
    'fuel_lag', 'fuel_vol_7d', 'fuel_abs_chg_1d', 'fuel_chg_7d',
    'lmp_d0_daily_delta7d', 'lmp_cutoff_h23', 'exog_resid_7d_mean',
]


# ==============================================================================================
# 1. Extended Strictly Leak-Free Feature Builder (augments base_horizon_frame with Group D cols)
# ==============================================================================================
def build_screen_horizon_frame(df, d):
    """Build standard 42-col horizon frame + 10 candidate new physics/periodicity features."""
    feat = F.build_base_horizon_frame(df, d)
    lag_h = C.DAY_HOURS * d
    day_idx = feat['day_idx'].to_numpy(dtype='int64')
    hours = feat['hour'].to_numpy(dtype='int64')
    n_days = int(day_idx.max()) + 1

    # --- 7-day same-hour known-future deltas (pairs cleanly with delta7d target!) ---
    for src_col, out_col in (
        ('net_load_scaled', 'net_load_delta_7d'),
        ('solar_system', 'solar_delta_7d'),
        ('load_local', 'load_delta_7d'),
    ):
        s = feat[src_col]
        past7 = np.column_stack([s.shift(lag_h + k * C.DAY_HOURS).to_numpy(dtype='float64') for k in range(7)])
        feat[out_col] = s.to_numpy(dtype='float64') - np.mean(past7, axis=1)

    # --- Weekday/Weekend-matched 14-day same-hour LMP anchor (strictly >= 24*d back) ---
    lmp_s = feat['lmp']
    wd_arr = feat['is_weekend'].to_numpy(dtype='float64')
    lmp_lags14 = np.column_stack([lmp_s.shift(lag_h + k * C.DAY_HOURS).to_numpy(dtype='float64') for k in range(14)])
    wd_lags14 = np.column_stack([feat['is_weekend'].shift(lag_h + k * C.DAY_HOURS).to_numpy(dtype='float64') for k in range(14)])
    match_mask = (wd_lags14 == wd_arr[:, None]) & np.isfinite(lmp_lags14)
    denom = np.sum(match_mask, axis=1)
    num = np.sum(np.where(match_mask, lmp_lags14, 0.0), axis=1)
    wdtype_mean = np.where(denom > 0, num / np.maximum(denom, 1), feat['lmp_7d_same_hr_mean'].to_numpy(dtype='float64'))
    # Require full 14-day warmup (same validity structure)
    wdtype_mean = np.where(np.all(np.isfinite(lmp_lags14), axis=1), wdtype_mean, np.nan)
    feat['lmp_14d_wdtype_hr_mean'] = wdtype_mean

    # --- BESS daytime charge proxy (known future target-day total midday solar) ---
    d_sol_tot = feat.groupby('day_idx')['solar_system'].sum().reindex(range(n_days)).to_numpy(dtype='float64')
    day_solar_total = F._broadcast_daily_shifted(d_sol_tot, day_idx, 0)
    feat['day_solar_total'] = day_solar_total
    feat['day_solar_x_eve'] = day_solar_total * np.isin(hours, list(C.EVENING_HOURS)).astype('float64')

    # --- Strictly Day-0 observed LMP daily stats (all shifted by d days -> t < cutoff) ---
    d_lmp_mean = feat.groupby('day_idx')['lmp'].mean().reindex(range(n_days)).to_numpy(dtype='float64')
    d_lmp_eve = feat[feat['hour'].isin(C.EVENING_HOURS)].groupby('day_idx')['lmp'].mean().reindex(range(n_days)).to_numpy(dtype='float64')
    d_lmp_mid = feat[feat['hour'].between(10, 15)].groupby('day_idx')['lmp'].mean().reindex(range(n_days)).to_numpy(dtype='float64')

    lmp_d0_daily = F._broadcast_daily_shifted(d_lmp_mean, day_idx, d)
    feat['lmp_d0_rel_daily'] = feat['lmp_lag_min'].to_numpy(dtype='float64') - lmp_d0_daily
    feat['lmp_d0_eve_mid_spread'] = F._broadcast_daily_shifted(d_lmp_eve - d_lmp_mid, day_idx, d)

    # Daily 7-day rolling mean LMP (for Daily-Delta reconciliation)
    d_lmp_s = pd.Series(d_lmp_mean, index=np.arange(n_days), dtype='float64')
    d_lmp_7d = d_lmp_s.rolling(7, min_periods=7).mean().to_numpy(dtype='float64')
    feat['lmp_7d_daily_mean'] = F._broadcast_daily_shifted(d_lmp_7d, day_idx, d)
    feat['lmp_d0_daily_delta7d'] = lmp_d0_daily - feat['lmp_7d_daily_mean'].to_numpy(dtype='float64')

    # --- Strictly Day-0 fuel regime & 7-day momentum ---
    h23_idx = np.arange(n_days) * C.DAY_HOURS + (C.DAY_HOURS - 1)
    valid_days = h23_idx < len(df)
    daily_fuel = pd.Series(np.nan, index=np.arange(n_days), dtype='float64')
    daily_fuel.iloc[valid_days] = df['fuel_price'].to_numpy(dtype='float64')[h23_idx[valid_days]]
    f_roll30 = daily_fuel.rolling(30, min_periods=14).mean()
    f_ratio30 = (daily_fuel / np.maximum(f_roll30, 0.5)).to_numpy(dtype='float64')
    f_chg7 = (daily_fuel - daily_fuel.shift(7)).to_numpy(dtype='float64')

    feat['fuel_ratio_30d'] = F._broadcast_daily_shifted(f_ratio30, day_idx, d)
    feat['fuel_chg_7d'] = F._broadcast_daily_shifted(f_chg7, day_idx, d)
    return feat


def verify_screen_zero_leakage(df_raw, d, cutoff, all_cols):
    df_masked = df_raw.iloc[:cutoff + C.HORIZON].copy()
    df_masked.loc[df_masked['t'] >= cutoff, ['lmp', 'fuel_price']] = np.nan
    base_masked = build_screen_horizon_frame(df_masked, d)
    _, te_masked = F.build_fold_data(base_masked, d, cutoff, all_cols)
    if te_masked[all_cols].isna().any().any():
        bad = [c for c in all_cols if te_masked[c].isna().any()]
        raise AssertionError(f"LEAKAGE DETECTED in screening features at cutoff={cutoff}, d={d}: {bad}")


# ==============================================================================================
# 2. Clean Single-Factor LGBM Trainers
# ==============================================================================================
def _monotone_vec(cols, target_mode='raw'):
    vec = []
    for c in cols:
        if target_mode != 'raw' and c == 'lmp_lag_min':
            vec.append(0)  # avoid forcing wrong sign on mean-reverting delta targets
        elif c == 'net_load_delta_7d':
            vec.append(1)
        elif c == 'solar_delta_7d':
            vec.append(-1)
        else:
            vec.append(C.MONOTONE_MAP_RAW.get(c, 0))
    return vec


def _season_cos_weights(tr_df, te_df, amp=0.50):
    """Circular annual seasonality weights upweighting same-season (this winter + last winter)."""
    doy_tr = (tr_df['t'].to_numpy(dtype='float64') / 24.0) % 365.25
    doy_te = float((te_df['t'].iloc[0] / 24.0) % 365.25)
    angle = 2.0 * np.pi * (doy_tr - doy_te) / 365.25
    return 1.0 + amp * np.cos(angle)


def _forward_expanding_splits(n, starts=(0.45, 0.59, 0.73, 0.86), ends=(0.59, 0.73, 0.86, 1.00)):
    splits = []
    for s, e in zip(starts, ends):
        i_s, i_e = int(round(n * s)), int(round(n * e))
        if i_e > i_s + 48 and i_s > 480:
            splits.append((np.arange(0, i_s), np.arange(i_s, i_e)))
    return splits


def _fit_lgbm_es88(X, y, fcols, preset=LGBM_SCREEN, target_mode='raw', sample_weight=None, threads=1):
    import lightgbm as lgb
    n = len(y)
    sp = int(n * 0.88)
    p = dict(preset, objective='huber', alpha=1.8, n_jobs=threads,
             monotone_constraints=_monotone_vec(fcols, target_mode))
    m_es = lgb.LGBMRegressor(**p)
    fit_kw = {'eval_set': [(X[sp:], y[sp:])], 'callbacks': [lgb.early_stopping(50, verbose=False)]}
    if sample_weight is not None:
        m_es.fit(X[:sp], y[:sp], sample_weight=sample_weight[:sp],
                 eval_sample_weight=[sample_weight[sp:]], **fit_kw)
    else:
        m_es.fit(X[:sp], y[:sp], **fit_kw)
    best_n = max(int(getattr(m_es, 'best_iteration_', 180) or 180), 50)
    final_n = int(round(best_n * 1.05))
    m_full = lgb.LGBMRegressor(**{**p, 'n_estimators': final_n})
    if sample_weight is not None:
        m_full.fit(X, y, sample_weight=sample_weight)
    else:
        m_full.fit(X, y)
    return m_full, best_n


def _fit_lgbm_5block_oof_refit(X, y, fcols, preset=LGBM_SCREEN, target_mode='raw', threads=1):
    import lightgbm as lgb
    n = len(y)
    p = dict(preset, objective='huber', alpha=1.8, n_jobs=threads,
             monotone_constraints=_monotone_vec(fcols, target_mode))
    oof = np.full(n, np.nan, dtype='float64')
    iters = []
    for ti, vi in models._purged_5block_splits(n):
        m = lgb.LGBMRegressor(**p).fit(X[ti], y[ti], eval_set=[(X[vi], y[vi])],
                                       callbacks=[lgb.early_stopping(50, verbose=False)])
        oof[vi] = m.predict(X[vi]).astype('float64')
        iters.append(int(getattr(m, 'best_iteration_', 200) or 200))
    final_n = max(int(round(float(np.median(iters)) * 1.15)), 80)
    m_full = lgb.LGBMRegressor(**{**p, 'n_estimators': final_n}).fit(X, y)
    return m_full, oof


def _fit_lgbm_expand4_oof_refit(X, y, fcols, preset=LGBM_SCREEN, target_mode='raw', threads=1):
    """Strictly forward expanding 4-fold OOF residuals + forward-calibrated 100% refit."""
    import lightgbm as lgb
    n = len(y)
    p = dict(preset, objective='huber', alpha=1.8, n_jobs=threads,
             monotone_constraints=_monotone_vec(fcols, target_mode))
    oof = np.full(n, np.nan, dtype='float64')
    iters = []
    for ti, vi in _forward_expanding_splits(n):
        m = lgb.LGBMRegressor(**p).fit(X[ti], y[ti], eval_set=[(X[vi], y[vi])],
                                       callbacks=[lgb.early_stopping(50, verbose=False)])
        oof[vi] = m.predict(X[vi]).astype('float64')
        iters.append(int(getattr(m, 'best_iteration_', 180) or 180))
    # Weight the most recent forward fold gently while smoothing variance across forward folds
    final_n = max(int(round((0.5 * float(np.median(iters)) + 0.5 * iters[-1]) * 1.05)), 60)
    m_full = lgb.LGBMRegressor(**{**p, 'n_estimators': final_n}).fit(X, y)
    return m_full, oof


def _fit_forward_quantile_head(tr_df, r_oof, qcols=C.QUANTILE_FEATURES_LEAN, threads=1):
    """Fit Lean 20-col quantile head strictly on rows where forward OOF residual is finite."""
    valid = np.isfinite(r_oof)
    sub = tr_df.iloc[np.where(valid)[0]]
    r_sub = r_oof[valid]
    return models.LeanResidualQuantileHead(qcols, threads=threads).fit(sub, r_sub)


def _fit_daily_delta_reconciler(tr_df, te_df, point_te, d, threads=1):
    """Soft reconciliation toward a dedicated Daily-Delta level model (day_mean - 7d_day_mean)."""
    import lightgbm as lgb
    counts = tr_df.groupby('day_idx')['hour'].count()
    full_days = counts[counts == C.DAY_HOURS].index
    tr_full = tr_df[tr_df['day_idx'].isin(full_days)]
    tr_day = tr_full.groupby('day_idx', as_index=False).first()
    tr_day['y_daily'] = tr_full.groupby('day_idx')['lmp'].mean().to_numpy(dtype='float64')
    tr_day['y_delta'] = tr_day['y_daily'] - tr_day['lmp_7d_daily_mean']
    tr_day = tr_day[tr_day[DAILY_DELTA_FEATS + ['y_delta']].notna().all(axis=1)]

    Xd = tr_day[DAILY_DELTA_FEATS].to_numpy(dtype='float32')
    yd = tr_day['y_delta'].to_numpy(dtype='float64')
    sp = int(len(yd) * 0.88)
    pd_cfg = {
        'n_estimators': 600, 'learning_rate': 0.03, 'max_depth': 4, 'num_leaves': 12,
        'min_child_samples': 20, 'subsample': 0.8, 'subsample_freq': 1,
        'colsample_bytree': 0.8, 'reg_alpha': 0.5, 'reg_lambda': 10.0,
        'objective': 'huber', 'alpha': 1.2, 'random_state': C.SEED,
        'verbosity': -1, 'n_jobs': threads,
    }
    m_es = lgb.LGBMRegressor(**pd_cfg).fit(
        Xd[:sp], yd[:sp], eval_set=[(Xd[sp:], yd[sp:])],
        callbacks=[lgb.early_stopping(40, verbose=False)]
    )
    bn = max(int(getattr(m_es, 'best_iteration_', 80) or 80), 30)
    m_full = lgb.LGBMRegressor(**{**pd_cfg, 'n_estimators': int(round(bn * 1.05))}).fit(Xd, yd)

    te_day = te_df.iloc[[0]]
    pred_daily_delta = float(m_full.predict(te_day[DAILY_DELTA_FEATS].to_numpy(dtype='float32'))[0])
    pred_daily_level = float(te_day['lmp_7d_daily_mean'].iloc[0]) + pred_daily_delta

    w_rec = 0.25 if d == 1 else 0.35
    shift = w_rec * (pred_daily_level - float(np.mean(point_te)))
    return point_te + shift


def _run_experiment(exp_name, base_d1, base_d2, origins, workers, need_intervals=False):
    """Execute one strictly controlled single-factor experiment across all 52 weekly origins."""
    # Feature list for this experiment
    if exp_name == '11_D_feat_7d_deltas':
        fcols = C.FEATURES_GOLD + NEW_FEAT_7D
    elif exp_name == '12_D_feat_bess_fuel':
        fcols = C.FEATURES_GOLD + NEW_FEAT_BESS_FUEL
    elif exp_name == '13_D_feat_all_new':
        fcols = C.FEATURES_GOLD + ALL_NEW_FEATS
    else:
        fcols = list(C.FEATURES_GOLD)

    extra_req = list(C.QUANTILE_FEATURES_LEAN) + ['lmp_14d_wdtype_hr_mean', 'lmp_7d_daily_mean']
    if exp_name == '07_B_daily_delta_rec':
        extra_req += DAILY_DELTA_FEATS

    def _one_origin(cutoff):
        rows = []
        for d, base_d in ((1, base_d1), (2, base_d2)):
            tr_d, te_d = F.build_fold_data(base_d, d, cutoff, fcols, extra_required=extra_req)
            X_tr = tr_d[fcols].to_numpy(dtype='float32')
            X_te = te_d[fcols].to_numpy(dtype='float32')
            y_tr_raw = tr_d['lmp'].to_numpy(dtype='float64')

            q05 = np.full(len(te_d), np.nan, dtype='float64')
            q95 = np.full(len(te_d), np.nan, dtype='float64')

            if exp_name == '00_base_es88':
                m, _ = _fit_lgbm_es88(X_tr, y_tr_raw, fcols, preset=LGBM_SCREEN, target_mode='raw')
                pred = m.predict(X_te).astype('float64')
                if need_intervals:
                    _, oof_exp = _fit_lgbm_expand4_oof_refit(X_tr, y_tr_raw, fcols, preset=LGBM_SCREEN)
                    qh = _fit_forward_quantile_head(tr_d, y_tr_raw - oof_exp)
                    q05, q95 = qh.predict(te_d, pred)

            elif exp_name == '01_A_5block_refit':
                m, oof_5b = _fit_lgbm_5block_oof_refit(X_tr, y_tr_raw, fcols, preset=LGBM_SCREEN)
                pred = m.predict(X_te).astype('float64')
                if need_intervals:
                    qh = models.LeanResidualQuantileHead(C.QUANTILE_FEATURES_LEAN, threads=1).fit(
                        tr_d, y_tr_raw - oof_5b
                    )
                    q05, q95 = qh.predict(te_d, pred)

            elif exp_name == '02_A_expand4_refit':
                m, oof_exp = _fit_lgbm_expand4_oof_refit(X_tr, y_tr_raw, fcols, preset=LGBM_SCREEN)
                pred = m.predict(X_te).astype('float64')
                if need_intervals:
                    qh = _fit_forward_quantile_head(tr_d, y_tr_raw - oof_exp)
                    q05, q95 = qh.predict(te_d, pred)

            elif exp_name == '03_A_season_cos_w':
                sw = _season_cos_weights(tr_d, te_d, amp=0.50)
                m, _ = _fit_lgbm_es88(X_tr, y_tr_raw, fcols, preset=LGBM_SCREEN, sample_weight=sw)
                pred = m.predict(X_te).astype('float64')

            elif exp_name == '04_A_lgbm_gold_cap':
                m, _ = _fit_lgbm_es88(X_tr, y_tr_raw, fcols, preset=C.LGBM_GOLD)
                pred = m.predict(X_te).astype('float64')

            elif exp_name == '05_B_target_delta7d':
                base_tr = tr_d['lmp_7d_same_hr_mean'].to_numpy(dtype='float64')
                base_te = te_d['lmp_7d_same_hr_mean'].to_numpy(dtype='float64')
                m, _ = _fit_lgbm_es88(X_tr, y_tr_raw - base_tr, fcols, preset=LGBM_SCREEN, target_mode='delta')
                pred = base_te + m.predict(X_te).astype('float64')

            elif exp_name == '06_B_target_wdtype14d':
                base_tr = tr_d['lmp_14d_wdtype_hr_mean'].to_numpy(dtype='float64')
                base_te = te_d['lmp_14d_wdtype_hr_mean'].to_numpy(dtype='float64')
                m, _ = _fit_lgbm_es88(X_tr, y_tr_raw - base_tr, fcols, preset=LGBM_SCREEN, target_mode='delta')
                pred = base_te + m.predict(X_te).astype('float64')

            elif exp_name == '07_B_daily_delta_rec':
                m, _ = _fit_lgbm_es88(X_tr, y_tr_raw, fcols, preset=LGBM_SCREEN)
                p_hr = m.predict(X_te).astype('float64')
                pred = _fit_daily_delta_reconciler(tr_d, te_d, p_hr, d, threads=1)

            elif exp_name in ('08_C_regime3_raw', '09_C_regime3_delta7d'):
                is_d7 = (exp_name == '09_C_regime3_delta7d')
                reg_tr = intervals.hour_to_regime(tr_d['hour'].to_numpy())
                reg_te = intervals.hour_to_regime(te_d['hour'].to_numpy())
                pred = np.empty(len(te_d), dtype='float64')
                for r_id in (0, 1, 2):
                    mtr = (reg_tr == r_id)
                    mte = (reg_te == r_id)
                    if not mte.any():
                        continue
                    y_sub = y_tr_raw[mtr] - (tr_d['lmp_7d_same_hr_mean'].to_numpy()[mtr] if is_d7 else 0.0)
                    mr, _ = _fit_lgbm_es88(X_tr[mtr], y_sub, fcols, preset=LGBM_SCREEN,
                                           target_mode='delta' if is_d7 else 'raw')
                    p_sub = mr.predict(X_te[mte]).astype('float64')
                    if is_d7:
                        p_sub = p_sub + te_d['lmp_7d_same_hr_mean'].to_numpy()[mte]
                    pred[mte] = p_sub

            elif exp_name == '10_C_wd_we_2regime':
                we_tr = tr_d['is_weekend'].to_numpy(dtype='int64')
                we_te = te_d['is_weekend'].to_numpy(dtype='int64')
                pred = np.empty(len(te_d), dtype='float64')
                for w_id in (0, 1):
                    mtr = (we_tr == w_id)
                    mte = (we_te == w_id)
                    if not mte.any():
                        continue
                    mw, _ = _fit_lgbm_es88(X_tr[mtr], y_tr_raw[mtr], fcols, preset=LGBM_SCREEN)
                    pred[mte] = mw.predict(X_te[mte]).astype('float64')

            elif exp_name in ('11_D_feat_7d_deltas', '12_D_feat_bess_fuel', '13_D_feat_all_new'):
                m, _ = _fit_lgbm_es88(X_tr, y_tr_raw, fcols, preset=LGBM_SCREEN)
                pred = m.predict(X_te).astype('float64')

            else:
                raise ValueError(exp_name)

            part = pd.DataFrame({
                'origin_t': int(cutoff),
                'origin_week': int(base_d1.iloc[cutoff]['week']),
                't': te_d['t'].to_numpy(dtype='int64'),
                'week': te_d['week'].to_numpy(dtype='int64'),
                'weekday': te_d['weekday'].to_numpy(dtype='int64'),
                'hour': te_d['hour'].to_numpy(dtype='int64'),
                'horizon_day': d,
                'y': te_d['lmp'].to_numpy(dtype='float64'),
                'pred': pred,
                'q05': q05,
                'q95': q95,
                'p05_prev': te_d['lmp_prev_7d_p05'].to_numpy(dtype='float64'),
                'p95_prev': te_d['lmp_prev_7d_p95'].to_numpy(dtype='float64'),
            })
            rows.append(part)
        return pd.concat(rows, ignore_index=True)

    t0 = time.time()
    parts = Parallel(n_jobs=workers)(delayed(_one_origin)(int(c)) for c in origins)
    oof = pd.concat(parts, ignore_index=True).sort_values(['origin_t', 't']).reset_index(drop=True)
    if need_intervals:
        oof = intervals.cross_fit_cqr(oof, mode='asym_horizon', n_blocks=5, alpha=C.PI_ALPHA)
    else:
        oof['lo'] = np.nan
        oof['hi'] = np.nan
    return oof, time.time() - t0


# ==============================================================================================
# 3. Stage-0 Residual Forensics (Feature-Residual Correlations & Jan-Feb Extreme Diagnosis)
# ==============================================================================================
def run_residual_forensics(oof_base, base_d1, base_d2):
    """Test whether each new derived feature correlates significantly with baseline OOF residuals."""
    # Attach new feature values at exact (t, horizon_day)
    lookup = {}
    for d, bd in ((1, base_d1), (2, base_d2)):
        lookup[d] = bd.set_index('t')[ALL_NEW_FEATS]

    feat_rows = []
    for d in (1, 2):
        sub = oof_base[oof_base['horizon_day'] == d].copy()
        joined = lookup[d].loc[sub['t'].to_numpy()].reset_index(drop=True)
        joined['origin_t'] = sub['origin_t'].to_numpy()
        joined['origin_week'] = sub['origin_week'].to_numpy()
        joined['resid'] = (sub['y'] - sub['pred']).to_numpy()
        feat_rows.append(joined)
    rf = pd.concat(feat_rows, ignore_index=True)
    rf_jf = rf[rf['origin_week'].isin(C.JAN_FEB_WEEKS)]

    rows = []
    for col in ALL_NEW_FEATS:
        x_all, e_all = rf[col].to_numpy(), rf['resid'].to_numpy()
        r_all, p_all = sp_stats.spearmanr(x_all, e_all)
        # Weekly-level Spearman (strictly independent across 52 weekly origins!)
        wk_df = rf.groupby('origin_t')[[col, 'resid']].mean()
        r_wk, p_wk = sp_stats.spearmanr(wk_df[col], wk_df['resid'])

        x_jf, e_jf = rf_jf[col].to_numpy(), rf_jf['resid'].to_numpy()
        r_jf, p_jf = sp_stats.spearmanr(x_jf, e_jf)
        rows.append({
            'candidate_feature': col,
            'r_all_hr': r_all, 'p_all_hr': p_all,
            'r_wk52': r_wk, 'p_wk52': p_wk,
            'r_JF_hr': r_jf, 'p_JF_hr': p_jf,
        })
    print("\n=== PART 1A: STAGE-0 RESIDUAL CORRELATION SCREEN (New Features vs 00_base_es88 Residuals) ===")
    print(pd.DataFrame(rows).round(4).to_string(index=False))

    # Jan-Feb Extreme-Hour & Positive-Bias Breakdown
    jf = oof_base[oof_base['origin_week'].isin(C.JAN_FEB_WEEKS)].copy()
    jf['regime'] = intervals.hour_to_regime(jf['hour'].to_numpy())
    reg_names = {0: 'Overnight(22-5)', 1: 'Midday(6-16)', 2: 'Evening(17-21)'}
    jf['reg_name'] = jf['regime'].map(reg_names)
    jf['is_hi'] = jf['y'] > jf['p95_prev']
    jf['is_lo'] = jf['y'] < jf['p05_prev']
    jf['p_hi'] = jf['pred'] > jf['p95_prev']
    jf['p_lo'] = jf['pred'] < jf['p05_prev']

    print("\n=== PART 1B: JAN-FEB (Weeks 53-57 & 103-104) BIAS & EXTREME-HOUR FORENSICS ===")
    diag = []
    for (d, rname), g in jf.groupby(['horizon_day', 'reg_name']):
        diag.append({
            'hor': f'Day+{d}', 'regime': rname, 'n': len(g),
            'MAE': float(np.mean(np.abs(g['pred'] - g['y']))),
            'ME(p-y)': float(np.mean(g['pred'] - g['y'])),
            'true_hi': int(g['is_hi'].sum()), 'pred_hi': int(g['p_hi'].sum()),
            'tp_hi': int((g['is_hi'] & g['p_hi']).sum()),
            'true_lo': int(g['is_lo'].sum()), 'pred_lo': int(g['p_lo'].sum()),
            'tp_lo': int((g['is_lo'] & g['p_lo']).sum()),
        })
    print(pd.DataFrame(diag).round(4).to_string(index=False))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='screen_r7')
    ap.add_argument('--jobs', type=int, default=None)
    args = ap.parse_args()

    out_dir = os.path.join(C.RUN_ROOT, args.run)
    os.makedirs(out_dir, exist_ok=True)

    t_start = time.time()
    df, n_train, clean_stats = data.load(clean_solar=True)
    origins = cv.rolling_origins(df, n_train)
    workers = args.jobs or max(1, min(os.cpu_count() or 4, 16))

    print(f"Single-Factor Screening & Significance Suite | {len(origins)} origins ({len(origins) * 48} h) | jobs={workers}")
    print(f"Solar cleaning stats: {clean_stats}", flush=True)

    base_d1 = build_screen_horizon_frame(df, 1)
    base_d2 = build_screen_horizon_frame(df, 2)
    all_check_cols = list(dict.fromkeys(C.FEATURES_GOLD + ALL_NEW_FEATS + C.QUANTILE_FEATURES_LEAN + DAILY_DELTA_FEATS))
    for d in C.HORIZONS:
        verify_screen_zero_leakage(df, d, int(origins[0]), all_check_cols)
    print(f"Zero-leakage check passed for all {len(all_check_cols)} base + candidate features.\n", flush=True)

    experiments = [
        # Group A: Training / Validation / Weighting mechanics (00/01/02 also test Interval OOF source!)
        ('00_base_es88',          True),
        ('01_A_5block_refit',     True),
        ('02_A_expand4_refit',    True),
        ('03_A_season_cos_w',     False),
        ('04_A_lgbm_gold_cap',    False),
        # Group B: Periodicity, Targets & Daily-Delta Reconciliation
        ('05_B_target_delta7d',   False),
        ('06_B_target_wdtype14d', False),
        ('07_B_daily_delta_rec',  False),
        # Group C: Regime Splits
        ('08_C_regime3_raw',      False),
        ('09_C_regime3_delta7d',  False),
        ('10_C_wd_we_2regime',    False),
        # Group D: New Physics & Periodicity Derived Features
        ('11_D_feat_7d_deltas',   False),
        ('12_D_feat_bess_fuel',   False),
        ('13_D_feat_all_new',     False),
    ]

    oofs = {}
    for i, (name, need_pi) in enumerate(experiments, 1):
        oof, secs = _run_experiment(name, base_d1, base_d2, origins, workers, need_intervals=need_pi)
        oofs[name] = oof
        rep = metrics.dual_report(oof, alpha=C.PI_ALPHA)
        fy, jf, wi = rep['full_year'], rep['jan_feb'], rep['winter']
        w_str = f" Wink {fy['Winkler']:.3f} (JF {jf['Winkler']:.3f})" if need_pi else ""
        print(f"  [{i:2d}/{len(experiments)}] {name:22s} | ALL MAE {fy['MAE']:.4f} RMSE {fy['RMSE']:.4f} "
              f"F1 {fy['F1_ext']:.3f}{w_str} | L70d {rep['last_70d']['MAE']:.4f} | "
              f"JF MAE {jf['MAE']:.4f} ME {jf['ME']:+.3f} F1 {jf['F1_ext']:.3f} | "
              f"WIN {wi['MAE']:.4f} ({secs:.1f}s)", flush=True)

    # PART 1: Residual & Jan-Feb Forensics on Baseline
    rf_df = run_residual_forensics(oofs['00_base_es88'], base_d1, base_d2)
    rf_df.to_csv(os.path.join(out_dir, 'residual_feature_screen.csv'), index=False)

    # PART 3: Free Zero-Cost Complementarity Blends (tests whether orthogonal signals stack!)
    def _blend(a_name, b_name, wa):
        df_b = oofs[a_name].copy()
        df_b['pred'] = wa * oofs[a_name]['pred'].to_numpy() + (1.0 - wa) * oofs[b_name]['pred'].to_numpy()
        df_b['lo'] = np.nan
        df_b['hi'] = np.nan
        return df_b

    free_blends = {
        '90_blend_raw_d7d':   _blend('00_base_es88', '05_B_target_delta7d', 0.55),
        '91_blend_raw_wd14':  _blend('00_base_es88', '06_B_target_wdtype14d', 0.55),
        '92_blend_raw_reg3':  _blend('00_base_es88', '08_C_regime3_raw', 0.65),
        '93_blend_raw_r3d7':  _blend('00_base_es88', '09_C_regime3_delta7d', 0.60),
        '94_blend_raw_cosw':  _blend('00_base_es88', '03_A_season_cos_w', 0.50),
    }

    # Unified Statistical Significance Table (52-Week Paired DM + Wilcoxon + Bootstrap CI)
    sig_rows = []
    base_oof = oofs['00_base_es88']
    for name, _ in experiments:
        sig_rows.append(S.paired_weekly_significance(base_oof, oofs[name], name, alpha=C.PI_ALPHA))
    for name, df_b in free_blends.items():
        sig_rows.append(S.paired_weekly_significance(base_oof, df_b, name, alpha=C.PI_ALPHA))

    sig_df = pd.DataFrame(sig_rows)
    sig_df.to_csv(os.path.join(out_dir, 'significance_table.csv'), index=False)

    with pd.option_context('display.width', 260, 'display.max_columns', 30):
        print("\n=== PART 2 & 3: 52-WEEK PAIRED STATISTICAL SIGNIFICANCE TABLE (vs 00_base_es88) ===")
        print(sig_df.round(4).to_string(index=False))

    # PART 4: Interval OOF-Source & 6-Mode CQR Ablation (Bidirectional 5-Block vs Forward Expanding 4-Fold)
    cqr_rows = []
    for nm in ('00_base_es88', '01_A_5block_refit', '02_A_expand4_refit'):
        for mode in ('raw', 'sym_horizon', 'asym_horizon', 'asym_regime', 'asym_horizon_winter', 'rolling_asym'):
            cal_c = intervals.cross_fit_cqr(oofs[nm], mode=mode, n_blocks=5, alpha=C.PI_ALPHA)
            r = metrics.dual_report(cal_c, alpha=C.PI_ALPHA)
            cqr_rows.append({
                'model': nm, 'cqr_mode': mode,
                'ALL_Wink': r['full_year']['Winkler'], 'ALL_cov': r['full_year']['coverage'],
                'ALL_width': r['full_year']['PI_width'],
                'L70_Wink': r['last_70d']['Winkler'],
                'JF_Wink': r['jan_feb']['Winkler'], 'JF_cov': r['jan_feb']['coverage'],
                'WIN_Wink': r['winter']['Winkler'], 'WIN_cov': r['winter']['coverage'],
            })
    cqr_df = pd.DataFrame(cqr_rows)
    cqr_df.to_csv(os.path.join(out_dir, 'interval_oof_ablation.csv'), index=False)

    with pd.option_context('display.width', 240, 'display.max_columns', 20):
        print("\n=== PART 4: INTERVAL OOF-SOURCE & CQR ABLATION (Forward Expanding vs Bidirectional 5-Block) ===")
        print(cqr_df.round(4).to_string(index=False))

    # Save all single-factor predictions cleanly in one CSV for offline follow-up analysis
    pred_dump = base_oof[['origin_t', 'origin_week', 't', 'week', 'weekday', 'hour', 'horizon_day', 'y', 'p05_prev', 'p95_prev']].copy()
    for name, _ in experiments:
        pred_dump[f'p_{name}'] = oofs[name]['pred'].to_numpy()
    pred_dump.to_csv(os.path.join(out_dir, 'oof_screen_preds.csv'), index=False)

    print(f"\nAll screening outputs saved to {out_dir}/  (total {(time.time() - t_start) / 60:.1f} min)")


if __name__ == '__main__':
    main()
