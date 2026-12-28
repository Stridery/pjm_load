"""Configuration for the INFORMS ENRE 2026-27 LMP Forecasting Challenge (PG&E & Amperon).

Standalone package configuration (zero imports from, and zero coupling to, src/).
Strict Direct 2-Horizon (Day+1 vs Day+2) information barrier:
  - Day+1 (horizon d=1): lmp and fuel_price lags >= 24 h; rolling stats frozen at Day 0 hr 23.
  - Day+2 (horizon d=2): lmp and fuel_price lags >= 48 h; rolling stats frozen at Day 0 hr 23.
"""

import os

# --- Paths ------------------------------------------------------------------------------------
DATA_DIR = 'data/comp/raw'
TRAIN_CSV = os.path.join(DATA_DIR, 'train.csv')
TEST_CSV = os.path.join(DATA_DIR, 'test.csv')
SAMPLE_SUB_CSV = os.path.join(DATA_DIR, 'sample_submission.csv')
RUN_ROOT = 'comp/runs'

# --- Columns & Horizon Geometry ---------------------------------------------------------------
TARGET = 'lmp'
KNOWN_FUTURE = ('load_local', 'load_system', 'solar_local', 'solar_system')
PAST_ONLY = ('lmp', 'fuel_price')
TIME_COLS = ('week', 'weekday', 'hour')

DAY_HOURS = 24
HORIZON = 48
HORIZONS = (1, 2)               # Day+1 and Day+2 modeled independently
PI_ALPHA = 0.10                 # 90% prediction interval -> Winkler alpha = 0.10
SEED = 42

# --- Solar Sensor Glitch Cleaning Thresholds --------------------------------------------------
SOLAR_SYS_DROP_THR = 8.0
SOLAR_SYS_NBR_MIN = 5.0
SOLAR_LOC_DROP_THR = 4.0
SOLAR_LOC_NBR_MIN = 2.5

# --- Physics Scale Alignment ------------------------------------------------------------------
SOLAR_NET_SCALE = 0.12
SOLAR_LOCAL_RATIO = 0.40
CURTAIL_NET_KINK = 4.0          # below 4.0: solar curtailment regime (51% negative below 3.0)
SCARCITY_LOAD_KINK = 10.0

# --- Feature Specifications -------------------------------------------------------------------
ANCHOR_FEATURES_PIECEWISE = [
    'net_scaled_x_fuel',
    'curtail_hinge',
    'curtail_hinge_sq',
    'solar_pen_sys',
    'load_excess_10_sq',
    'fuel_lag',
    'load_system',
    'lmp_lag_min',
    'lmp_7d_same_hr_mean',
    'load_delta_lag',
]

# Round-1 baseline feature set (35 features, kept for exact A/B anchor)
CORE_FEATURES_R1 = [
    'lmp_lag_min',
    'lmp_lag_next',
    'lmp_7d_same_hr_mean',
    'lmp_lag_168h',
    'exog_resid_lag',
    'fuel_lag',
    'net_scaled_x_fuel',
    'solar_pen_sys',
    'load_excess_10_sq',
    'load_system',
    'load_local',
    'solar_system',
    'load_delta_lag',
    'daily_max_load_loc',
    'load_loc_ramp_3h',
    'hour',
    'hour_sin',
    'is_weekend',
    'woy_cos',
    'woy_sin',
    'load_diff_loc_sys',
    'load_rel_daily_max',
    'solar_diff_loc_sys',
    'lmp_prev_7d_p05',
    'curtail_hinge',
    'curtail_hinge_sq',
    'lmp_cutoff_h23',
    'lmp_7d_same_hr_std',
    'lmp_prev_7d_iqr',
    'exog_resid_7d_mean',
    'fuel_vol_7d',
    'fuel_abs_chg_1d',
    'solar_delta_lag',
    'daily_min_net_load',
    'hour_cos',
]

# Round-4 high-signal additions discovered directly in OOF residuals:
#   1. Per-hour causal adaptive local-detrending state wave (r = +0.180, p < 1e-19!)
#   2. Day-Ahead SCUC cross-hour block coupling & forward leads (day_eve_net r = +0.160, p < 1e-7!)
#   3. 48h two-day SCUC coupling + Day-0 neighboring hours & block LMP profile
#   4. 7d supply-curve covariate deltas + CAISO 3h net-load ramp & BESS spread
R4_ADDED_FEATURES = [
    # Per-hour causal adaptive local-level state wave (24 separate per-hour Ridge EWMAs)
    'exog_hr_lag',
    'exog_hr_ewm3d',
    'exog_hr_ewm7d',
    'exog_hr_ewm14d',
    # Day-Ahead SCUC same-day block profile & forward lead ramps (100% known in 48h test)
    'day_ov_net',
    'day_mid_net',
    'day_eve_net',
    'day_mid_sol',
    'day_eve_net_vs_7d',
    'net_lead1',
    'net_lead2',
    'load_lead2',
    # 48h two-day SCUC coupling (Day+1 sees Day+2; Day+2 sees Day+1)
    'other_day_eve_net',
    'other_day_min_net',
    # Day-0 neighboring hours & diurnal block LMP levels (strictly <= Day 0 hr 23)
    'lmp_d0_hm1',
    'lmp_d0_hp1',
    'lmp_d0_ov_mean',
    'lmp_d0_mid_mean',
    'lmp_d0_eve_mean',
    # CAISO 7d supply-curve deltas + duck-curve ramp + BESS range
    'net_load_vs_7d',
    'load_vs_7d',
    'solar_pen_vs_7d',
    'fuel_delta_7d',
    'lmp_d0_vs_7d',
    'net_load_ramp_3h',
    'daily_net_load_range',
]

CORE_FEATURES_R4 = CORE_FEATURES_R1 + R4_ADDED_FEATURES

# Daily-level reconciliation features
DAILY_LEVEL_FEATURES = [
    'd_lmp_lag_min',
    'd_lmp_lag_next',
    'd_lmp_7d_mean',
    'd_lmp_lag_168h',
    'd_lmp_h23_d0',
    'd_exog_resid_lag',
    'd_exog_resid_7d_mean',
    'd_exog_hr_ewm7d_mean',
    'fuel_lag',
    'fuel_delta_7d',
    'fuel_vol_7d',
    'daily_mean_load_loc',
    'daily_max_load_loc',
    'daily_mean_load_sys',
    'daily_mean_sol_sys',
    'daily_mean_net_load',
    'daily_min_net_load',
    'daily_net_load_range',
    'day_eve_net',
    'day_mid_net',
    'other_day_eve_net',
    'daily_mean_curtail',
    'daily_mean_scarcity',
    'd_net_x_fuel_lag',
    'd_load_loc_chg',
    'd_net_load_chg',
    'd_sol_sys_chg',
    'is_weekend',
    'woy_cos',
    'woy_sin',
]

# Physical monotone sign map for RAW and DETRENDED (`y - exog_hr_ewm7d`) targets
MONOTONE_MAP_RAW = {
    'load_local': 1,
    'load_system': 1,
    'load_excess_10_sq': 1,
    'fuel_lag': 1,
    'net_scaled_x_fuel': 1,
    'lmp_lag_min': 1,
    'day_eve_net': 1,
    'solar_pen_sys': -1,
    'solar_system': -1,
    'curtail_hinge': -1,
    'curtail_hinge_sq': -1,
}

# --- Rolling Origin CV Configuration ----------------------------------------------------------
CV_FIRST_WEEK = 53
CV_LAST_WEEK = 104
LAST_70D_WEEKS = frozenset(range(95, 105))                  # matches old VAL_DAYS=70 (~10 wks)
JAN_FEB_WEEKS = frozenset([53, 54, 55, 56, 57, 103, 104])   # exact Mid-Jan to Mid-Feb season
WINTER_WEEKS = frozenset(list(range(53, 61)) + list(range(98, 105)))

# 3 physical diurnal regimes (CAISO)
OVERNIGHT_HOURS = frozenset([0, 1, 2, 3, 4, 5, 22, 23])
EVENING_HOURS = frozenset([17, 18, 19, 20, 21])

# --- Tree Hyperparameter Presets --------------------------------------------------------------
LGBM_CONSERVATIVE = {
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
    'random_state': SEED,
    'verbosity': -1,
}

# Higher-capacity preset for 17k rows x 60 SCUC/detrend features
LGBM_TUNED = {
    'n_estimators': 1600,
    'learning_rate': 0.025,
    'max_depth': 6,
    'num_leaves': 35,
    'min_child_samples': 20,
    'subsample': 0.8,
    'subsample_freq': 1,
    'colsample_bytree': 0.70,
    'reg_alpha': 0.3,
    'reg_lambda': 5.0,
    'random_state': SEED,
    'verbosity': -1,
}

XGB_TUNED = {
    'n_estimators': 1600,
    'learning_rate': 0.025,
    'max_depth': 5,
    'min_child_weight': 20,
    'subsample': 0.8,
    'colsample_bytree': 0.70,
    'reg_alpha': 0.3,
    'reg_lambda': 8.0,
    'tree_method': 'hist',
    'random_state': SEED,
}

CATBOOST_D7 = {
    'iterations': 1600,
    'learning_rate': 0.03,
    'depth': 7,
    'l2_leaf_reg': 8.0,
    'subsample': 0.8,
    'random_seed': SEED,
    'verbose': False,
    'allow_writing_files': False,
}
