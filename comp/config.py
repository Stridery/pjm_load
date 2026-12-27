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

# Round-1 champion baseline feature set (35 features)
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

# Round-3 surgical additions: ONLY the 7 CAISO duck-curve / BESS / 7d-supply-curve-delta features
R3_CAISO_DELTA_FEATURES = [
    'net_load_vs_7d',           # exact covariate companion to lmp_7d_same_hr_mean (r=+0.661)
    'load_vs_7d',               # local load deviation vs past 7d same hour (r=+0.633)
    'solar_pen_vs_7d',          # solar penetration deviation vs past 7d same hour (r=-0.476)
    'fuel_delta_7d',            # Day-0 fuel minus past 7d mean fuel (r=+0.294)
    'lmp_d0_vs_7d',             # Day-0 same-hour LMP minus past 7d mean (r=+0.536)
    'net_load_ramp_3h',         # CAISO 3h net-load ramp (winter morning Hr 6-8 + sunset Hr 16-19)
    'daily_net_load_range',     # daily max - min net load (BESS midday-to-evening arbitrage spread)
]

CORE_FEATURES_R3 = CORE_FEATURES_R1 + R3_CAISO_DELTA_FEATURES

# Lean daily-level features for optional daily-mean reconciliation
DAILY_LEVEL_FEATURES = [
    'd_lmp_lag_min',
    'd_lmp_lag_next',
    'd_lmp_7d_mean',
    'd_lmp_lag_168h',
    'd_lmp_h23_d0',
    'd_exog_resid_lag',
    'd_exog_resid_7d_mean',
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

# Physical monotone map for RAW LMP target
MONOTONE_MAP_RAW = {
    'load_local': 1,
    'load_system': 1,
    'load_excess_10_sq': 1,
    'fuel_lag': 1,
    'net_scaled_x_fuel': 1,
    'lmp_lag_min': 1,
    'solar_pen_sys': -1,
    'solar_system': -1,
    'curtail_hinge': -1,
    'curtail_hinge_sq': -1,
}

# Physical monotone map for 7-DAY RESIDUAL target (y = lmp - lmp_7d_same_hr_mean):
# Only constrain the exact 7-day delta covariates so levels can adjust freely without conflict.
MONOTONE_MAP_DELTA7D = {
    'net_load_vs_7d': 1,
    'load_vs_7d': 1,
    'fuel_delta_7d': 1,
    'lmp_d0_vs_7d': 1,
    'solar_pen_vs_7d': -1,
}

# --- Rolling Origin CV Configuration ----------------------------------------------------------
CV_FIRST_WEEK = 53
CV_LAST_WEEK = 104
# Exact Mid-Jan to Mid-Feb target season (Week 1 ~= Jan 21 -> Wk 53-57 = Jan 19-Feb 22, Wk 103-104 = Jan 4-17)
JAN_FEB_WEEKS = frozenset([53, 54, 55, 56, 57, 103, 104])
# Extended Winter (removes late-March Wk 61-62 spring curtailment & Thanksgiving Wk 96-97)
WINTER_WEEKS = frozenset(list(range(53, 61)) + list(range(98, 105)))

# 3 physical diurnal regimes (CAISO):
#   0 = Overnight [0..5, 22..23] (thermal baseload / fuel-dominated)
#   1 = Daytime   [6..16]        (morning ramp + midday solar duck-curve / curtailment)
#   2 = Evening   [17..21]       (sunset ramp + BESS discharge / peak scarcity)
OVERNIGHT_HOURS = frozenset([0, 1, 2, 3, 4, 5, 22, 23])
EVENING_HOURS = frozenset([17, 18, 19, 20, 21])

# --- Default Small-Sample Regularized LightGBM Hyperparameters --------------------------------
LGBM_BASE_PARAMS = {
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
