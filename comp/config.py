"""Configuration for the INFORMS ENRE 2026-27 price-forecasting challenge (PG&E / Amperon).

Isolation contract with the load pipeline in src/
-------------------------------------------------
comp/ reads from src/ and never writes to it:
  * the four network CLASSES are imported from src.models unmodified (comp/nets.py);
  * the hyperparameters below start from src.config's dicts and override only what the task
    shape forces (sequence length, output length, channel split);
  * nothing here calls src's train()/evaluate()/run-dir helpers, which hard-wire
    models/{zone}/ and results/{zone}/. Every artifact of this package lands in RUN_ROOT.

Task: issue at midnight c, forecast lmp for hours c .. c+47 (two days, no blind spot: the test
file starts at the hour right after the last training hour). Point forecast + 90 % interval.
"""

import os

import src.config as _src

# --- Paths ------------------------------------------------------------------------------------
DATA_DIR = 'data/comp/raw'
TRAIN_CSV = os.path.join(DATA_DIR, 'train.csv')
TEST_CSV = os.path.join(DATA_DIR, 'test.csv')          # absent until the first task is released
RUN_ROOT = 'comp/runs'                                 # git-ignored; weights, metrics, submissions

# --- Columns ----------------------------------------------------------------------------------
TARGET = 'lmp'
KNOWN_FUTURE = ['load_local', 'load_system', 'solar_local', 'solar_system']   # given for the horizon
PAST_ONLY = ['lmp', 'fuel_price']                                            # NOT given for the horizon
NUMERIC = PAST_ONLY + KNOWN_FUTURE                                           # standardized channels
CALENDAR = ['hour_sin', 'hour_cos', 'dow_sin', 'dow_cos', 'is_weekend', 'woy_sin', 'woy_cos']
FLAG = ['is_future']
CHANNELS = NUMERIC + CALENDAR + FLAG     # 3D tensor channel order; every one is time-varying

# --- Sample geometry --------------------------------------------------------------------------
LOOKBACK = 168        # 7 days of history
HORIZON = 48          # 2 days ahead
SEQ_LEN = LOOKBACK + HORIZON   # 216 = 9 x 24: past and future on one time axis

# --- Split ------------------------------------------------------------------------------------
# The last VAL_DAYS of the record are validation (early stopping + every offline metric). A
# training sample is kept only if its whole 48 h target ends before the validation period
# starts, so no validation hour is ever a training label.
VAL_DAYS = 70

# --- Prediction interval ----------------------------------------------------------------------
PI_ALPHA = 0.10       # 90 % interval: the challenge's required coverage

# --- Seeds ------------------------------------------------------------------------------------
SEED = _src.TRAIN_SEED

# --- Models -----------------------------------------------------------------------------------
# Every family has a direct and a residual variant, as in src/. Residual = lmp minus the
# same-clock-hour mean of the lookback's 7 days, tiled across both forecast days.
FAMILIES = ['xgboost', 'lightgbm', 'transformer', 'lstm', 'mstnn', 'archformer']
MODELS = FAMILIES + [f'{f}_residual' for f in FAMILIES]

_N_CH = len(CHANNELS)

# Trees: copied from src.config, minus the load-specific bits. LightGBM's 'mape' metric is
# meaningless on a series with negative prices; it was only a logging metric there anyway.
XGB_PARAMS = {**_src.XGB_PARAMS}
LGBM_PARAMS = {k: v for k, v in _src.LGBM_PARAMS.items() if k != 'metric'}
LGBM_PARAMS['n_estimators'] = 1000            # src/models/lightgbm.py passes this at fit time

# Nets: src's recipe and architecture, with the shape-driven overrides:
#   n_seq_features = all channels -> n_static = 0, i.e. no static skip; the future covariates
#                    travel the same time axis as the past instead of bypassing the encoder.
#   out_dim = 48, lookback_hours = 216 (MSTNN / ARCHFormer read it to size the grid / patches).
_SHAPE = {'n_seq_features': _N_CH, 'out_dim': HORIZON, 'lookback_hours': SEQ_LEN}

TRANSFORMER_PARAMS = {**_src.TRANSFORMER_PARAMS, **_SHAPE}
LSTM_PARAMS = {**_src.LSTM_PARAMS, **_SHAPE}
# 'flatten', not src's 'avg': global average pooling would erase WHICH day/hour of the 9x24 grid
# a feature came from, and with the future covariates in the grid that position is the signal.
MSTNN_PARAMS = {**_src.MSTNN_PARAMS, **_SHAPE, 'mstnn_pool': 'flatten'}
# The base cell (not the dom/bge grid optima, which were tuned on load). patch_len 24 -> 9 day
# tokens; seq_length_dec = 216 so the inverse tokenizer rebuilds all 216 positions and the
# FinalProjectionHead's last-48 slice lands exactly on the forecast horizon.
ARCHFORMER_PARAMS = {**_src._ARCHFORMER_BASE, **_SHAPE, 'seq_length_dec': SEQ_LEN}
# One seed for the first baseline (src trains a 5-seed ensemble). Raise to src.config's
# ARCHFORMER_SEEDS once tuning starts.
ARCHFORMER_SEEDS = (SEED,)

NET_PARAMS = {
    'transformer': TRANSFORMER_PARAMS,
    'lstm': LSTM_PARAMS,
    'mstnn': MSTNN_PARAMS,
    'archformer': ARCHFORMER_PARAMS,
}
