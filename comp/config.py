"""Configuration for the INFORMS ENRE 2026-27 LMP Forecasting Challenge (PG&E & Amperon).

Standalone package configuration (zero imports from, and zero coupling to, src/).
Phase-3 Final Locking Contract (informed by Rounds 1-7 single-factor significance screening):
  - Conservative tree regularization (`LGBM_CONS 20/40/10`, `XGB_CONS`, `CB6_CONS`) proven to
    beat higher-capacity trees 7/7 in Jan-Feb.
  - Candidate final feature sets:
      FEATURES_GOLD (42) : 35 base OOF-Ridge physics features + 7 SCUC features
      FEATURES_F46  (46) : + 4 periodic 7d/14d deltas & weekday/weekend-matched LMP anchor
      FEATURES_F50  (50) : + 4 BESS daytime-solar & intraday shape features (no fuel momentum)
      FEATURES_F52  (52) : + 2 fuel momentum features (A/B disambiguated in Stage A)
  - QUANTILE_FEATURES_LEAN (20 cols) + ensemble disagreement `ens_std` on strictly forward
    expanding 4-fold OOF residuals.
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

# --- Feature Sets -----------------------------------------------------------------------------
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

# Round 7 screening winners (periodic 7d/14d anchors & BESS/shape vs fuel momentum)
NEW_FEAT_7D = [
    'net_load_delta_7d',
    'solar_delta_7d',
    'load_delta_7d',
    'lmp_14d_wdtype_hr_mean',
]

NEW_FEAT_BESS = [
    'day_solar_total',
    'day_solar_x_eve',
    'lmp_d0_eve_mid_spread',
    'lmp_d0_rel_daily',
]

NEW_FEAT_FUEL_MOM = [
    'fuel_ratio_30d',
    'fuel_chg_7d',
]

FEATURES_F46 = FEATURES_GOLD + NEW_FEAT_7D
FEATURES_F50 = FEATURES_F46 + NEW_FEAT_BESS
FEATURES_F52 = FEATURES_F50 + NEW_FEAT_FUEL_MOM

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
    'net_load_delta_7d': 1,
    'solar_pen_sys': -1,
    'solar_system': -1,
    'curtail_hinge': -1,
    'curtail_hinge_sq': -1,
    'solar_delta_7d': -1,
}

# --- Rolling Origin CV Configuration ----------------------------------------------------------
CV_FIRST_WEEK = 53
CV_LAST_WEEK = 104
LAST_70D_WEEKS = frozenset(range(95, 105))                  # comparable to old VAL_DAYS=70
JAN_FEB_WEEKS = frozenset([53, 54, 55, 56, 57, 103, 104])   # exact Mid-Jan to Mid-Feb season
WINTER_WEEKS = frozenset(list(range(53, 61)) + list(range(98, 105)))

OVERNIGHT_HOURS = frozenset([0, 1, 2, 3, 4, 5, 22, 23])
EVENING_HOURS = frozenset([17, 18, 19, 20, 21])

# --- Locked Conservative Heterogeneous 3-Tree Presets (anti-winter-overfit) -------------------
LGBM_CONS = {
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

XGB_CONS = {
    'n_estimators': 1200,
    'learning_rate': 0.03,
    'max_depth': 5,
    'min_child_weight': 35,
    'subsample': 0.8,
    'colsample_bytree': 0.75,
    'reg_alpha': 0.5,
    'reg_lambda': 10.0,
    'tree_method': 'hist',
    'random_state': SEED,
}

# Fast symmetric oblivious trees (NO slow monotone_constraints on CPU!)
CB6_CONS = {
    'iterations': 900,
    'learning_rate': 0.05,
    'depth': 6,
    'l2_leaf_reg': 10.0,
    'subsample': 0.8,
    'random_seed': SEED,
    'verbose': False,
    'allow_writing_files': False,
}

# Backward-compatible aliases
LGBM_GOLD = LGBM_CONS
XGB_GOLD = XGB_CONS
CB6_GOLD = CB6_CONS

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
