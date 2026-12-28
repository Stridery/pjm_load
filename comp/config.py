"""Configuration for the INFORMS ENRE 2026-27 LMP Forecasting Challenge (PG&E & Amperon).

Standalone package configuration (zero imports from, and zero coupling to, src/).
Phase-2 locked golden feature contract:
  - FEATURES_GOLD (42 cols)        : F0 (35 cols with 5-block OOF exog_resid) + 7 net-winning
                                     Day-Ahead SCUC cross-hour / lead / 48h / BESS features.
  - QUANTILE_FEATURES_LEAN (20 cols): Decoupled uncertainty-only feature set for Q05/Q95
                                     residual quantile trees (prevents 5%-tail overfitting).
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

# --- Locked Phase-1 Golden Feature Sets -------------------------------------------------------
FEATURES_F0 = [
    'lmp_lag_min',
    'lmp_lag_next',
    'lmp_7d_same_hr_mean',
    'lmp_lag_168h',
    'exog_resid_lag',           # strictly 5-block OOF Ridge residual (zero training lookahead!)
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
    'exog_resid_7d_mean',       # strictly 5-block OOF Ridge residual 7d mean
    'fuel_vol_7d',
    'fuel_abs_chg_1d',
    'solar_delta_lag',
    'daily_min_net_load',
    'hour_cos',
]

# Verified 7 net-winning Day-Ahead SCUC & CAISO BESS features -> 42 total point features
SCUC_WINNING_FEATURES = [
    'day_ov_net',
    'day_mid_net',
    'day_eve_net',
    'net_lead1',
    'load_lead2',
    'other_day_eve_net',
    'daily_net_load_range',
]

FEATURES_GOLD = FEATURES_F0 + SCUC_WINNING_FEATURES

# Decoupled Lean Uncertainty Feature Set (20 cols) for Q05/Q95 residual quantile trees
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

# Physical monotone sign map (+1 increases LMP, -1 decreases LMP)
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

# --- Phase-2 Model Family Hyperparameters -----------------------------------------------------
LGBM_GOLD = {
    'n_estimators': 1200,
    'learning_rate': 0.03,
    'max_depth': 5,
    'num_leaves': 24,
    'min_child_samples': 32,
    'subsample': 0.8,
    'subsample_freq': 1,
    'colsample_bytree': 0.75,
    'reg_alpha': 0.5,
    'reg_lambda': 8.0,
    'random_state': SEED,
    'verbosity': -1,
}

XGB_GOLD = {
    'n_estimators': 1200,
    'learning_rate': 0.03,
    'max_depth': 5,
    'min_child_weight': 25,
    'subsample': 0.8,
    'colsample_bytree': 0.75,
    'reg_alpha': 0.4,
    'reg_lambda': 8.0,
    'tree_method': 'hist',
    'random_state': SEED,
}

# Fast symmetric oblivious trees (NO slow monotone_constraints on CPU!)
CB6_GOLD = {
    'iterations': 900,
    'learning_rate': 0.05,
    'depth': 6,
    'l2_leaf_reg': 8.0,
    'subsample': 0.8,
    'random_seed': SEED,
    'verbose': False,
    'allow_writing_files': False,
}

# Lean regularization for quantile residual trees (5%-tail stability)
LGBM_QUANTILE = {
    'n_estimators': 900,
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
