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

# --- Feature Specifications (Phase 1 Surgical Pruning) ----------------------------------------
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

# F0: Round-1 champion baseline (35 features)
FEATURES_F0 = [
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

# F1 (+3 cols -> 38 cols): adds strictly 5-block OOF per-hour adaptive local-level EWMA waves
FEATURES_F1 = FEATURES_F0 + [
    'exog_hr_lag',
    'exog_hr_ewm3d',
    'exog_hr_ewm7d',
]

# F2 (+7 cols -> 45 cols): adds ONLY the 7 highest-signal, low-collinearity SCUC cross-hour
# block/lead/48h-coupling/BESS features (pruned 16 noisy collinear Round-4 extras!)
FEATURES_F2 = FEATURES_F1 + [
    'day_ov_net',
    'day_mid_net',
    'day_eve_net',
    'net_lead1',
    'load_lead2',
    'other_day_eve_net',
    'daily_net_load_range',
]

# Decoupled Lean Uncertainty Feature Set (20 cols) for Q05/Q95 residual quantile trees
# Prevents 5%-tail overfitting seen when feeding 61 features to quantile boosters!
QUANTILE_FEATURES_LEAN = [
    'hour',
    'hour_sin',
    'hour_cos',
    'is_weekend',
    'woy_sin',
    'woy_cos',
    'load_local',
    'load_system',
    'solar_system',
    'solar_pen_sys',
    'curtail_hinge',
    'load_excess_10_sq',
    'fuel_lag',
    'fuel_vol_7d',
    'fuel_abs_chg_1d',
    'lmp_lag_min',
    'lmp_7d_same_hr_std',
    'lmp_prev_7d_iqr',
    'load_delta_lag',
    'day_eve_net',
]

# Physical monotone sign map (valid in BOTH raw LMP space AND strictly-increasing asinh space!)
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
LAST_70D_WEEKS = frozenset(range(95, 105))                  # comparable to old VAL_DAYS=70
JAN_FEB_WEEKS = frozenset([53, 54, 55, 56, 57, 103, 104])   # exact Mid-Jan to Mid-Feb season
WINTER_WEEKS = frozenset(list(range(53, 61)) + list(range(98, 105)))

OVERNIGHT_HOURS = frozenset([0, 1, 2, 3, 4, 5, 22, 23])
EVENING_HOURS = frozenset([17, 18, 19, 20, 21])

# --- LightGBM Hyperparameter Presets ----------------------------------------------------------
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

# Balanced higher-capacity preset for 5-block bagged models
LGBM_TUNED = {
    'n_estimators': 1400,
    'learning_rate': 0.025,
    'max_depth': 6,
    'num_leaves': 32,
    'min_child_samples': 25,
    'subsample': 0.8,
    'subsample_freq': 1,
    'colsample_bytree': 0.72,
    'reg_alpha': 0.4,
    'reg_lambda': 6.0,
    'random_state': SEED,
    'verbosity': -1,
}

# Lean regularization for quantile residual trees (small effective tail sample size)
LGBM_QUANTILE = {
    'n_estimators': 1000,
    'learning_rate': 0.03,
    'max_depth': 4,
    'num_leaves': 15,
    'min_child_samples': 50,
    'subsample': 0.8,
    'subsample_freq': 1,
    'colsample_bytree': 0.80,
    'reg_alpha': 1.0,
    'reg_lambda': 15.0,
    'random_state': SEED,
    'verbosity': -1,
}
