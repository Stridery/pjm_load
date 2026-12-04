# src/config.py
import os

# --- Dataset Selection (controls all data / model / result paths) ---
# ONE zone per process: every path below is baked from it at import, so a process cannot
# straddle two zones. Train_Model.sbatch accepts a space-separated LIST in the same variable
# and loops, handing one zone to each child — hence the guard, which turns "I passed the
# sbatch spelling to python" into a sentence instead of a mkdir called 'data/dom bge'.
_DATASET = os.environ.get('PJM_DATASET', 'dom').strip()
if len(_DATASET.split()) != 1:
    raise ValueError(
        f"PJM_DATASET={_DATASET!r} names {len(_DATASET.split())} zones. A single process runs "
        f"exactly one zone; pass a list only to Train_Model.sbatch, which loops over it.")
DATASET = _DATASET

# --- Weather Features (per dataset) ---
# dom columns match the output of data_crawler (Open-Meteo native variables).
# bge columns match the legacy manually-prepared weather file.
_WEATHER_COLS = {
    'dom': [
        'Temp_F', 'ApparentTemp_F', 'Dewpoint_F', 'RelativeHumidity_pct',
        'SolarRadiation_Wm2', 'WindSpeed_mph', 'WindDirection_deg',
        'WindGusts_mph', 'Precip_in', 'CloudCover_pct', 'SoilTemp0_7cm_F',
    ],
    'bge': [
        'Temp_F', 'ApparentTemp_F', 'Dewpoint_F', 'RelativeHumidity_pct',
        'SolarRadiation_Wm2', 'WindSpeed_mph', 'WindDirection_deg',
        'WindGusts_mph', 'Precip_in', 'CloudCover_pct', 'SoilTemp0_7cm_F',
    ],
}
if DATASET not in _WEATHER_COLS:
    raise ValueError(f"PJM_DATASET={DATASET!r} is not one of {sorted(_WEATHER_COLS)}.")
WEATHER_COLS = _WEATHER_COLS[DATASET]

from src.thermal_features import THERMAL_SEQ_COLS   # per-hour thermal feats (go into the lookback)

# --- Forecast Weather ---
# Always on: the 48 h forecast issued the day before the cutoff (day d + the target day) is
# spliced into the STATIC feature block at matrix-build time (see src/forecast_features.py).
# The cleaned CSVs don't carry it — it lives on its own index in cleaned/forecast.csv and is
# joined by EPT date. Days without a complete forecast are dropped from the matrix.

# --- Forecast target: metered zonal load ---
# Load is the only target. The crawler also stores zonal prices (raw/lmp.csv, cleaned/lmp_da.csv)
# for a separate price-forecasting pipeline later; nothing in the load stack reads them.
TARGET_COL   = 'Load'             # metered zonal load, MW -- the label
TARGET_UNIT  = 'MW'
SERIES_COL   = 'Load_Estimated'   # the lookback's load channel (preliminary load)
BASELINE_COL = 'Load_Estimated'   # the channel the residual models' same-hour-last-week baseline averages

MODEL_ROOT  = f'models/{DATASET}'
RESULT_ROOT = f'results/{DATASET}'

# --- File Paths ---
# The load models read three files: the cleaned hourly load + weather frame, the archived weather
# forecasts and the Day-Ahead congestion table. The last two live on their own indexes (per issue
# day / per hour, read per target day) and are joined at matrix-build time.
MERGED_PATH      = f'data/{DATASET}/joined/merged_pjm_load_weather.csv'
CLEANED_PATH     = f'data/{DATASET}/cleaned/cleaned_pjm_load_weather.csv'   # labelled rows -> training
FORECAST_PATH    = f'data/{DATASET}/cleaned/forecast.csv'                   # archived weather forecasts
CONGESTION_PATH  = f'data/{DATASET}/cleaned/congestion.csv'                 # hourly DA shadow prices
MATRIX_DIR       = f'data/{DATASET}/matrix/'

# --- Congestion (PJM Day-Ahead marginal value) ---
# Always on. RTO-wide transmission-constraint shadow prices for the BLIND-SPOT DAY (the day
# between the cutoff and the target day, which the 168 h lookback cannot see). Spliced into the
# STATIC feature block at matrix-build time, exactly like the forecast weather above; the cleaned
# load CSV doesn't carry it. See src/congestion_features.py for what the features are and
# src/data_crawler/pjm_marginal_value.py for why Day-Ahead and why RTO-wide rather than per-zone.
# Days with no Day-Ahead data at all are dropped from the matrix.

# Per-timestep lookback width: Load_Estimated + weather + thermal. The sequence models'
# n_seq_features reads it; everything after these channels is the static block.
N_SEQ_FEATURES = 1 + len(WEATHER_COLS) + len(THERMAL_SEQ_COLS)


def sequence_feature_cols():
    """The 3D matrix's channel order, and the stems the 2D matrix flattens as `{name}_h*`.

    ONE definition, because three places have to agree on it and two of them cannot check the
    third: src/feature_engine builds the matrices from this order, and
    src/models/_residual reads a channel back OUT of a built matrix by index. An extra
    weather column added to one list and not the other would not raise anywhere -- the
    residual baseline would quietly start averaging the wrong channel.
    """
    return [SERIES_COL] + list(WEATHER_COLS) + list(THERMAL_SEQ_COLS)


# --- Load_Estimated scale correction (per zone) ---
# Most zones publish their OWN preliminary load, so Load_Estimated is already at zone scale
# (ratio ~1). BGE does NOT — PJM only publishes the MIDATL regional aggregate, ~8.8x BGE
# (median over history; the ratio is flat, CV 4.2%, 8.5–9.0 across all months). The crawler
# divides it to BGE scale at ingest so Load_Estimated is a same-scale recent-load proxy
# everywhere downstream. This matters for the RESIDUAL models: their baseline reconstructs
# raw MW from Load_Estimated, and a ~26,000 MW baseline made the residual target track
# -MIDATL instead of BGE's own deviation. Direct models are unaffected (a constant divisor
# vanishes under standardization / tree scale-invariance), so nothing else needs to change.
LOAD_ESTIMATED_DIVISOR = {'bge': 8.8}

# ---------------------------------------------------------------------------
# Data Crawler Configuration
# ---------------------------------------------------------------------------
# Controls src/data_crawler.run_pipeline().
# Set PJM_API_KEY in your environment (or directly here for local runs).

# Weather location PER ZONE — the city Open-Meteo is geocoded against. This MUST
# follow the dataset: a single hardcoded default would silently fetch the wrong
# region's weather on a re-crawl (e.g. Baltimore weather for the Virginia zone).
_ZONE_LOCATION = {
    'dom': 'Richmond',    # Dominion Energy Virginia
    'bge': 'Baltimore',   # Baltimore Gas & Electric
}

CRAWLER_CONFIG = {
    # PJM zone abbreviation used in both metered-load and forecast endpoints, and — via
    # run_pipeline — the data/{zone}/ folder everything is written to. Derived from
    # DATASET, like every other path here, so the zone and the geocoded location below
    # cannot disagree. (It used to re-read PJM_DATASET with its own 'BGE' fallback, which
    # made a plain run write into data/bge/ while fetching Richmond weather.)
    'pjm_zone': DATASET.upper(),

    # PJM Dataminer 2 API subscription key.
    # Obtain a free key at https://dataminer2.pjm.com/
    'pjm_api_key': os.environ.get('PJM_API_KEY', ''),

    # Location name passed to Open-Meteo Geocoding API — resolved from the dataset,
    # so `PJM_DATASET=dom` fetches Richmond, not Baltimore. Override with the
    # OPENMETEO_LOCATION env var or scripts/run_crawler.py's --location flag.
    'location_name': os.environ.get('OPENMETEO_LOCATION', _ZONE_LOCATION.get(DATASET, 'Baltimore')),

    # IANA timezone string for Open-Meteo requests and timezone alignment.
    # All output timestamps are normalised to this local time (naive).
    'timezone': 'America/New_York',

    # Inclusive year range for batch crawling. History starts 2021 (2020 dropped).
    'start_year': int(os.environ.get('CRAWLER_START_YEAR', 2021)),
    'end_year':   int(os.environ.get('CRAWLER_END_YEAR',   2026)),
}

# --- PJM load auto-fetch (Dataminer2 CSV-download endpoint) ---
# Hardcoded per zone. metered uses the zone's own load_area; preliminary uses whatever
# aggregate PJM actually publishes for it — DOM has its own, but BGE (zone 'BC') has no
# zone-level preliminary, only the MIDATL regional total (rescaled by LOAD_ESTIMATED_DIVISOR).
PJM_LOAD_FETCH = {
    'dom': {'metered_area': 'DOM', 'prelim_area': 'DOM'},
    'bge': {'metered_area': 'BC',  'prelim_area': 'MIDATL'},
}
# Public anonymous key the dataminer2.pjm.com web app ships to every browser — not a secret.
# Override with your own PJM_API_KEY if you have one.
PJM_SUBSCRIPTION_KEY = os.environ.get('PJM_API_KEY') or '97999a33ce8f44ed810ff34e3e6b6a85'

# --- Which years each crawl RE-FETCHES (EDIT THESE per run) ---
# Only years listed here are fetched — overwriting/creating their per-year files. Every other
# year is loaded from its cached file (a listed year is force-refreshed even if cached; a
# missing unlisted year is still auto-fetched so the merge stays complete). `--no-skip` ignores
# these and re-fetches the whole range.
# All four sources share ONE list — the recent years whose data is still settling (metered
# verifies for ~weeks into the next year; weather/forecast revise for a few days).
UPDATE_YEARS = [2025, 2026]   # metered, preliminary, observed weather, weather-forecast archive

# --- What the daily forecast serves ---------------------------------------------------------
# Each name is served TWICE: once direct and once residual (`{name}` and `{name}_residual`),
# giving 12 columns per zone.
SERVING_MODELS = ('xgboost', 'lightgbm', 'transformer', 'lstm', 'mstnn', 'archformer')

# --- Training seed ---------------------------------------------------------------------------
# Every neural net seeds torch / numpy / random with this before it is built, so a training run
# is reproducible.
TRAIN_SEED = 42

# ARCHFormer only: trained once per seed below and served as the MEAN of the members'
# predictions (archformer and archformer_residual alike; the name does not change). Its seed
# spread is wide enough for the average to pay -- measured 2026-12-03 on the current split,
# 5-seed ensemble vs single-seed mean, val MAPE: dom residual 2.783 vs 2.913, dom direct 2.947
# vs 3.094, bge residual 4.338 vs 4.519, bge direct 4.548 vs 4.717. Members are saved as
# {model}_best_seed{N}.pth beside each other; every other net trains once with TRAIN_SEED.
ARCHFORMER_SEEDS = (42, 43, 44, 45, 46)

# --- Segmented evaluation ------------------------------------------------------------------
# A single MAPE over the whole test set hides where a model actually differs. Two cuts are
# reported alongside it, both computed from the TRUE target so every model is scored on the
# identical set of points -- a split derived from predictions would give each model its own
# bands and the comparison would be meaningless.
#
# LOAD BANDS. Fixed thresholds, not quantiles: a tercile split moves with the test period and
# with the zone, so "high band MAPE" would not mean the same thing twice. These are physical
# MW levels, chosen per zone. The cost is that the bands are not equally populated -- on the
# 313-day test period the top band holds 4.3 % of dom's hours and 5.8 % of bge's -- so the
# high-band number is the noisiest of the three. Every output carries n for that reason.
LOAD_BANDS = {
    'dom': (16000.0, 22000.0),
    'bge': (3500.0, 5000.0),
}
LOAD_BAND_LABELS = ('low', 'mid', 'high')

# RELATIVE VOLATILITY. How unsettled an hour is compared with how unsettled that same clock
# hour has been lately:
#
#     v[d,h] = |y[d,h] - y[d-1,h]|                        this hour's day-over-day move
#     V[d,h] = mean over the previous VOL_WINDOW_DAYS of the same quantity, same clock hour
#     r[d,h] = v / (V + eps)
#
# Per CLOCK HOUR on purpose. Pooling the hours would make r track time of day -- evenings move
# more than small hours in absolute MW -- and the subset would then be a second time-of-day
# filter rather than a volatility one, duplicating the load bands.
#
# Only data strictly before the point enters V, so the subset is reproducible and causal even
# though it is an evaluation-time grouping that never reaches a model.
VOL_WINDOW_DAYS = 30
VOL_TOP_FRACTION = 0.25        # report the most volatile quarter
VOL_SERIES_COL = 'Load'        # metered, not preliminary: this is after-the-fact analysis,
                               # so accuracy beats real-time availability

# --- Models to Train (1 = train, 0 = skip) ---
TRAIN_CONFIG = {
    'xgboost':              1,
    'lightgbm':             1,
    'transformer':          1,
    'lstm':                 1,
    'mstnn':                1,
    'archformer':           1,
    'xgboost_residual':     1,
    'lightgbm_residual':    1,
    'transformer_residual': 1,
    'lstm_residual':        1,
    'mstnn_residual':       1,
    'archformer_residual':  1,
}

# Per-run override: train ONLY these models, comma-separated, everything else skipped.
#     PJM_TRAIN_ONLY=transformer_residual python scripts/Model_Training.py
#     PJM_TRAIN_ONLY=residual python scripts/Model_Training.py        # every *_residual model
# For probing one change on one model without editing (and having to restore) the dict above
# — the A/B of the congestion block being the case in point. Unknown names are rejected here
# rather than silently training nothing, which is what a typo would otherwise look like.
_TRAIN_ONLY = os.environ.get('PJM_TRAIN_ONLY', '').strip()
if _TRAIN_ONLY:
    if _TRAIN_ONLY == 'residual':
        # Shorthand, resolved HERE rather than by whoever sets the variable. A caller that
        # tried to expand it first would have to import this module to read TRAIN_CONFIG —
        # and this module validates PJM_TRAIN_ONLY at import, so the expansion would die on
        # the very word it was expanding. Deriving it from the registry also picks up models
        # added later.
        _wanted = {m for m in TRAIN_CONFIG if m.endswith('_residual')}
    else:
        _wanted = {s.strip() for s in _TRAIN_ONLY.split(',') if s.strip()}
        _unknown = _wanted - set(TRAIN_CONFIG)
        if _unknown:
            raise ValueError(f"PJM_TRAIN_ONLY names unknown model(s): {sorted(_unknown)}. "
                             f"Valid: {sorted(TRAIN_CONFIG)}, or the shorthand 'residual'.")
    # Applies to BOTH branches.
    TRAIN_CONFIG = {k: int(k in _wanted) for k in TRAIN_CONFIG}

# --- Split embargo (for the 3-week macro features) ---
# Drop this many CALENDAR days on the earlier side of each split boundary (train|val and
# val|test) so a sample's 3-week feature window never straddles a boundary. 14 = 2 weeks
# (the macro window reaches 2 weeks past the 168h lookback). The test set is left intact.
# Applied on top of the front-end history trim (samples lacking 504h of history are skipped
# at matrix build time).
EMBARGO_DAYS = 14

# --- Train / val / test split: by DATE, per zone ---
# Every model -- trees, sequence nets, GARCHFormer, foundation --
# splits on these dates via src.feature_engine.split_by_date. No fractions anywhere: a
# fractional split moves every time the matrix is rebuilt on a longer record, and the val
# year it produced (val_frac 0.1 of the pre-test pool) was ~5 summer months with no winter.
#
#   train  first sample              -> val_start  - EMBARGO_DAYS - 1   fitting (all models)
#   val    val_start                 -> test_start - EMBARGO_DAYS - 1   early stopping AND every
#                                                                       offline metric
#   test   test_start                -> test_end                         held out of training and of
#                                                                       the offline metrics; the
#                                                                       website's live window scores it
#
# Dates are forecast (target) days in EPT. TEST is the last three months of VERIFIED metered load
# -- the crawler keeps verified load only (pipeline.load_metered), and PJM verifies a month at a
# time, so the record ends on a month boundary well behind the live data. Checked against the
# PJM API on 2026-12-02: both DOM and BC verified through 2026-10-31 (November still unverified).
# Earlier crawls have caught the two zones at different points of that cycle (dom 2026-08-25,
# bge 2026-07-31 in September), so re-check before moving these. Days after test_end belong to
# no set. Scalers and the load trend are fitted on train only.
# Changing these moves the scaler fit, so wipe data/{zone}/matrix* before retraining.
SPLIT_DATES = {
    'dom': {'val_start': '2025-08-01', 'test_start': '2026-08-01', 'test_end': '2026-10-31'},
    'bge': {'val_start': '2025-08-01', 'test_start': '2026-08-01', 'test_end': '2026-10-31'},
}


# --- Linear load trend (src/trend.py) ---
# dom's base load grows ~6-8 %/yr with flat temperatures (Jun-Aug mean 13,881 MW in 2021 ->
# 18,085 MW in 2026), so a model trained on the past sees a lower level than the one it has to
# forecast and under-predicts the test period. For a zone listed here every load column
# (Load, Load_Estimated) is detrended BEFORE the matrices are built -- inputs, target, scalers
# and the macro block all see the detrended series -- and the trend is added back to every MW
# output (evaluation and serving). Load target only.
#
# The slope is an OLS fit of the daily mean Load on time, with annual sine/cosine terms so a
# window that starts and ends in different seasons cannot bias it, over the LAST `fit_years`
# of the train set (never val or test). The trend is anchored at val_start, so the detrended
# series keeps the level of the end of training, and it is extrapolated linearly from there.
#
# Why 2 years: the growth is accelerating. Fitted on all of train (2021-2025) the slope is
# +645 MW/yr and the line still sits 3.9 % under val and 6.1 % under test; fitted on the last
# 2 years it is +1,139 MW/yr and the val offset is -0.7 %. 1 year over-shoots (-8.7 % on val).
# Chosen on val. None = all of train.
#
# Changing this changes the matrices: wipe data/{zone}/matrix* and retrain.
TREND_CONFIG = {
    'dom': {'fit_years': 2, 'harmonics': 3},
}


def split_dates(dataset=None):
    """The {val_start, test_start, test_end} for `dataset` (default: the configured zone)."""
    ds = dataset or DATASET
    if ds not in SPLIT_DATES:
        raise KeyError(f"No split dates for dataset {ds!r}. Add it to SPLIT_DATES in src/config.py.")
    return SPLIT_DATES[ds]


def split_tag(dataset=None):
    """Run-directory prefix naming the split, e.g. 'val20250526_test20260526-20260825'."""
    d = {k: v.replace('-', '') for k, v in split_dates(dataset).items()}
    return f"val{d['val_start']}_test{d['test_start']}-{d['test_end']}"

# --- Tree Model Feature Generation ---
TREE_FEATURE_CONFIG = {
    'lookback_hours': 168,      # number of past hours used as features (e.g. 168 = 7 days)
    'latest_info_hour': 0,      # cutoff hour for available data when making the forecast:
                                #   <= 9 → today at that hour (e.g. 0 = midnight, 9 = 9am)
                                #   > 9  → previous day at that hour (e.g. 18 = yesterday 6pm)
    # Split: SPLIT_DATES above. Trees train on train only; every model is evaluated on val.
}

# --- Best Model Hyperparameters ---
XGB_PARAMS = {
    'n_estimators': 1000,
    'learning_rate': 0.012770027311556128,
    'max_depth': 3,
    'subsample': 0.8739004809370342,
    'colsample_bytree': 0.7324710427863419,
    'reg_lambda': 9.33710650352912,
    'reg_alpha': 0.5117878514902956,
    'random_state': 42,
    'n_jobs': -1,
}

LGBM_PARAMS = {
    'objective': 'regression',
    'metric': 'mape',
    'verbosity': -1,
    'boosting_type': 'gbdt',
    'random_state': 42,
    'learning_rate': 0.007546878079421479,
    'max_depth': 3,
    'num_leaves': 49,
    'feature_fraction': 0.7425994295050544,
    'bagging_fraction': 0.6999177990613019,
    'bagging_freq': 6,
    'lambda_l1': 0.0010071917640963458,
    'lambda_l2': 1.4022452913170822,
    'min_child_samples': 40,
    'n_jobs': -1,
}

# --- Transformer Feature Generation ---
TRANSFORMER_FEATURE_CONFIG = {
    'lookback_hours': 168,      # number of past hours used as input sequence (formerly seq_len)
    'latest_info_hour': 0,      # cutoff hour for available data when making the forecast:
                                #   <= 9 → today at that hour (e.g. 0 = midnight, 9 = 9am)
                                #   > 9  → previous day at that hour (e.g. 18 = yesterday 6pm)
    # Split: SPLIT_DATES above.
}

TRANSFORMER_PARAMS = {
    'loss': 'huber',                # Stage-1 loss: 'huber' | 'mse' | 'l1'
    'huber_delta': 1.0,             # knee in units of target std (targets are standardized)
    'n_seq_features': N_SEQ_FEATURES,   # per-timestep feats (Load+weather+thermal);
                                # the rest (calendar+macro+thermal-static) bypass the encoder
    'd_model': 64,
    'nhead': 4,
    'num_layers': 2,
    'dropout': 0.3,
    'out_dim': 24,
    'epochs': 200,
    'batch_size': 32,
    'learning_rate': 3e-4,
    'weight_decay': 1e-4,
    'early_stop_patience': 50,
}

# --- MSTNN (simplified Multi-Scale Temporal NN; shares the 3D matrix + split) ---
MSTNN_FEATURE_CONFIG = dict(TRANSFORMER_FEATURE_CONFIG)   # same date split + embargo

MSTNN_PARAMS = {
    'loss': 'huber',                # Stage-1 loss: 'huber' | 'mse' | 'l1'
    'huber_delta': 1.0,             # knee in units of target std (targets are standardized)
    'lookback_hours': 168,          # reshaped to (7 days, 24 hours) grid; must be a multiple of 24
    'n_seq_features': N_SEQ_FEATURES,   # per-timestep feats (Load+weather+thermal) -> conv;
                                    #   the rest (calendar+macro+thermal-static) bypass the conv
    'mstnn_channels': 40,           # conv channels per branch (was 32 — that was too thin)
    'mstnn_kernels': [[3, 3], [5, 5], [7, 3]],   # 3 scales: local / medium / full-week (7d x 3h)
    'mstnn_pool': 'avg',            # 'avg' = global avg pool (small head, less overfit) | 'flatten'
    'fc_hidden': 128,               # ~69k params total: ~1.9x the old, well under transformer's 115k
    'dropout': 0.3,
    'out_dim': 24,
    'epochs': 200,
    'batch_size': 32,
    'learning_rate': 3e-4,
    'weight_decay': 1e-4,
    'early_stop_patience': 50,
}

# ---------------------------------------------------------------------------
# GARCHFormer / ARCHFormer3  (src/models/archformer.py)
# ---------------------------------------------------------------------------
# Moyi Guo's variance-aware Transformer, vendored unchanged in src/models/_garchformer/, with
# the static block routed past the patch tokenizer (only the time-varying channels are
# tokenised; the statics are fused at the decoder output -- see src/models/archformer.py).
# Three layers of settings, applied in order:
#
#   1. ARCHITECTURE base: his cfgs_grid_search/archformer3.json -- patch_len 24 (one token =
#      one day), intermediate_dim 32, out_dim 24.
#   2. TRAINING RECIPE, tuned on this data: huber / lr 5e-4 / weight_decay 1e-4 / dropout 0.2,
#      50 epochs with patience 15, best-validation checkpoint kept. His run_point_forecast.py
#      recipe (mse / 2e-3 / wd 0 / dropout 0.1) was 0.30 pp worse on dom residual and 0.35 pp
#      on dom direct over 5 seeds (Welch p 0.009 / 0.03); on bge the gap was not established.
#      The model overfits fast (1461 days, ~0.5M parameters; best epochs 3-21 across seeds), so
#      patience is what matters: 5 missed late optima, removing early stopping cost 0.15 pp.
#   3. ARCHITECTURE cell per (zone, target mode): d_model x num_heads x layers x lambda_cons,
#      chosen on validation from a 64-cell grid (5 seeds per cell, scored as the 5-seed
#      ensemble). `layers` sets the encoder and the decoder together.
#
# These measurements predate the date split and the dom load trend (src/trend.py); the recipe
# and the cells are carried over, not re-validated on the current setup.
ARCHFORMER_FEATURE_CONFIG = dict(TRANSFORMER_FEATURE_CONFIG)   # same date split + embargo

_ARCHFORMER_BASE = {
    'lookback_hours': 168,          # 7 patches of 24 h; must be divisible by patch_len
    'patch_len': 24,
    'seq_length_dec': 168,          # his archformer3.json; the trainer aligns it to the encoder
    'd_model': 64,
    'num_heads': 4,
    'num_encoder_layers': 2,
    'num_decoder_layers': 2,
    'intermediate_dim': 32,
    'out_dim': 24,
    # Variance-consistency weight from ArchFormer3Trainer. 0 turns the sigma path's
    # supervision off, which is the ARCHFormer2 behaviour on identical weights.
    'lambda_cons': 0.1,
    'n_seq_features': N_SEQ_FEATURES,   # the static skip: channels after these bypass the tokenizer
    # recipe
    'loss': 'huber', 'huber_delta': 1.0,
    'learning_rate': 5e-4,
    'weight_decay': 1e-4,
    'dropout': 0.2,
    'epochs': 50,
    'batch_size': 32,
    'early_stop_patience': 15,      # MUST be < epochs or it can never fire
}

# Grid optimum per (zone, mode), selected on validation ensemble MAPE. A zone not listed keeps
# the base cell (64 / 4 heads / 2 layers / 0.1).
_ARCHFORMER_CELLS = {
    ('dom', 'direct'):   {'d_model': 128, 'num_heads': 16, 'layers': 2, 'lambda_cons': 0.0},
    ('dom', 'residual'): {'d_model': 128, 'num_heads': 32, 'layers': 1, 'lambda_cons': 0.0},
    ('bge', 'direct'):   {'d_model': 128, 'num_heads': 32, 'layers': 1, 'lambda_cons': 0.05},
    ('bge', 'residual'): {'d_model': 128, 'num_heads': 16, 'layers': 1, 'lambda_cons': 0.0},
}


def archformer_params(mode='direct'):
    """ARCHFormer's parameters for one target mode, with this zone's cell applied."""
    p = dict(_ARCHFORMER_BASE)
    cell = _ARCHFORMER_CELLS.get((DATASET, mode))
    if cell is not None:
        p.update({'d_model': cell['d_model'], 'num_heads': cell['num_heads'],
                  'num_encoder_layers': cell['layers'], 'num_decoder_layers': cell['layers'],
                  'lambda_cons': cell['lambda_cons']})
    return p


ARCHFORMER_PARAMS = archformer_params('direct')

# Not {**ARCHFORMER_PARAMS, ...}: the two modes get different cells.
ARCHFORMER_RESIDUAL_PARAMS = {
    **archformer_params('residual'),
    'baseline': 'hourly',   # same as _RESIDUAL_BASELINE below
}

# --- LSTM Feature Generation (shares the same 3D matrix as Transformer) ---
LSTM_FEATURE_CONFIG = {
    'lookback_hours': 168,
    'latest_info_hour': 0,
    # Split: SPLIT_DATES.
}

LSTM_PARAMS = {
    'loss': 'huber',                # Stage-1 loss: 'huber' | 'mse' | 'l1'
    'huber_delta': 1.0,             # knee in units of target std (targets are standardized)
    'n_seq_features': N_SEQ_FEATURES,   # per-timestep feats (Load+weather+thermal);
                                # the rest (calendar+macro+thermal-static) bypass the encoder
    'hidden_size': 128,
    'num_layers': 2,
    'dropout': 0.3,
    'out_dim': 24,
    'epochs': 200,
    'batch_size': 32,
    'learning_rate': 1e-3,
    'weight_decay': 1e-4,
    'early_stop_patience': 50,
}

# ---------------------------------------------------------------------------
# Residual models  (src/models/xgboost_residual.py, transformer_residual.py)
# ---------------------------------------------------------------------------
# Same features, same estimator, same split as the plain models — only the TARGET moves:
# predict the deviation from a naive same-hour-last-week baseline, then add the baseline
# back at inference. The baseline is built per-sample from that sample's own lookback of
# PRELIMINARY load, so nothing is fit on the training set (it cannot leak) and it is
# available in real time — the residual models deploy on the same forecast path as the rest.
#
#   'baseline': 'hourly' -> baseline[h] = mean of the past 7 days at clock-hour h (24-dim)
#               'scalar' -> one number per day (mean of the 168 h window), broadcast to 24 h
_RESIDUAL_BASELINE = 'hourly'

XGB_RESIDUAL_PARAMS = {
    **XGB_PARAMS,
    'baseline': _RESIDUAL_BASELINE,
}

LGBM_RESIDUAL_PARAMS = {
    **LGBM_PARAMS,
    'baseline': _RESIDUAL_BASELINE,
}

TRANSFORMER_RESIDUAL_PARAMS = {
    **TRANSFORMER_PARAMS,
    'baseline': _RESIDUAL_BASELINE,
}

LSTM_RESIDUAL_PARAMS = {
    **LSTM_PARAMS,
    'baseline': _RESIDUAL_BASELINE,
}

# --- MSTNN RESIDUAL (same MSTNN, learns y_metered - baseline) ---
MSTNN_RESIDUAL_PARAMS = {
    **MSTNN_PARAMS,
    'baseline': _RESIDUAL_BASELINE,   # same model, only the target changes
}

# --- Evaluation Config ---
# The split is SPLIT_DATES (shared by every model); _EVAL_RUN is the run directory it names.
_EVAL_RUN = split_tag()
def _eval_path(name):
    f = f'{name}_24_models.pkl' if name.split('_')[0] in ('xgboost', 'lightgbm') else f'{name}_best.pth'
    return f'{MODEL_ROOT}/{name}/{_EVAL_RUN}/{f}'


EVAL_CONFIG = {
    'result_dir': f'{RESULT_ROOT}/evaluation',

    # Which models scripts/Model_Evaluation.py re-evaluates (1 = on), from their saved weights.
    'models': {name: {'enabled': 0, 'model_path': _eval_path(name)} for name in TRAIN_CONFIG},

    # Single-day plot mode: load model, find date in matrix, show plot interactively
    'single_day': {
        'enabled': 0,
        'model': 'transformer_residual',
        'model_path': _eval_path('transformer_residual'),
        'date': '2026-01-24',
    },
}

# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Foundation models (zero-shot, pre-trained elsewhere) — scripts/run_foundation.py
# ---------------------------------------------------------------------------
# A pre-trained univariate forecaster is handed the recent Load_Estimated history and asked
# for the target day directly. Nothing is fitted on this data, so there is no train step and
# no weights of ours to save.
#
# Isolated from src/models/ (see src/foundation/__init__.py for the full reasoning): that
# package's registry is what
# src/serving/predict.available_models() scans, and a model needing an optional ~1 GB
# checkpoint would be picked up by the daily CI forecast job and break it.
#
# The RESULTS, however, are written into results/{zone}/evaluation/ alongside the point
# models, because comparing them is the entire point. Direct and residual land under separate
# model names exactly like xgboost / xgboost_residual:
#
#   results/{zone}/evaluation/timesfm/{split_tag}_ctx512/
#   results/{zone}/evaluation/timesfm_residual/{split_tag}_ctx512/
FOUNDATION_CONFIG = {
    # Which adapter to run. 'seasonal_naive' needs no dependencies and exists as a harness
    # self-check: in direct mode it must reproduce the same-hour-last-week baseline that
    # src/models/_residual.py leans on, which is a known number.
    'model': 'timesfm',

    # Context lengths to sweep, in hours. Each becomes its own run dir (_ctx{L}).
    # 168 matches the point models' lookback; the longer ones are what a foundation model can
    # actually use — one week cannot show it the annual cycle. Capped per adapter.
    'context_hours': [168],     # matches the point models' lookback exactly

    # Which series the model is handed as context.
    #   'estimated' — preliminary load. Current as of the real cutoff, but a PROXY for the
    #                 target: dom carries a ~0.8% scale offset, bge a 3.3% SHAPE mismatch (its
    #                 proxy is MIDATL/8.8, a regional aggregate).
    #   'metered'   — the target series itself, so no proxy gap. But unverified metered trails
    #                 preliminary by ~1 day (measured: exactly 24 h behind on both zones), so
    #                 the cutoff moves back a day and the target day lands at forecast steps
    #                 49-72 instead of 25-48. Fidelity bought with horizon.
    #
    # CAVEAT on 'metered': the backtest reads the cleaned CSV's Load column, which is VERIFIED
    # metered. At forecast time only the UNVERIFIED value existed, and PJM revises it. No
    # archived snapshots exist here, so that revision is unmeasurable and metered-context scores
    # carry a small one-directional optimism.
    'series': 'metered',        # 'estimated' | 'metered' — 3.0 forecasts metered directly

    # WHEN a metered-context forecast can be issued. Metered trails preliminary by ~1 day, so
    # one of two things has to give, and this says which. Ignored when series='estimated'.
    #
    #   'day_of'    the target day is kept at steps 25-48, so the metered window ends at
    #               (d-2) 23:00 -- the SAME rows the preliminary window uses, only a different
    #               column. Horizon stays 48 and there is no re-pairing to do. The cost is the
    #               issue time: metered through (d-2) 23:00 only exists a day later than the
    #               equivalent preliminary, so this forecast can first be produced at
    #               d 00:00 -- the START OF THE TARGET DAY, not the day before.
    #   'day_ahead' the issue time is kept at (d-1) 00:00, matching the point models exactly.
    #               The window then has to end at (d-3) 23:00 and the target moves to steps
    #               49-72, so the horizon grows to 72. Fidelity bought with range.
    #
    # This is NOT a tuning knob: the two answer different questions and their scores are not
    # interchangeable. 'day_of' is a day-of forecast issued at midnight; 'day_ahead' is the
    # same task the point models perform. The run tag, the name and metrics.txt all record
    # which was used, so a scoreboard row cannot lose the distinction.
    'metered_issue': 'day_ahead',   # keep the point models' issue time; see _covariates
    'metered_lag_days': 1,          # measured publication lag; only used by 'day_ahead'

    # Forecast steps requested from the model. 'auto' derives it from the data — how far each
    # target day's final hour actually sits from the cutoff (48-49 for the preliminary series,
    # 72-73 once metered's day of lag is added), plus slack. A hand-set number that came up
    # short would silently drop days rather than fail, so 'auto' is the default.
    # FIXED, not 'auto'. The covariate assembly fills the horizon from exactly three days —
    # D-2 observed, D-1 and D from the 48 h forecast archive — so a horizon running past them
    # would have nothing to put there.
    #
    # 73, not 72: those three days are normally 72 hours, but each November's fall-back day
    # makes one of them 25 and the run needs 73. At 72 exactly 15 days over six years were
    # dropped, all of them the three days around a fall-back — 3 of them in the test split. The
    # extra step costs nothing: covariate rows are resolved by their own EPT date and hour, so
    # a spring-forward day simply produces one step that lands past the target and is discarded
    # with the rest of the horizon outside steps 49-72.
    'horizon_steps': 73,

    # 'direct'   : forecast Load_Estimated itself, then (optionally) correct to metered scale.
    # 'residual' : forecast the deviation from the same-hour-last-week baseline, then add the
    #              baseline back — the zero-shot analogue of src/models/*_residual.py. Its
    #              floor is the naive baseline itself: a model that returns 0 reproduces it
    #              exactly, so the gap to that baseline IS the model's contribution.
    'modes': ['direct'],

    # Load_Estimated -> metered scale correction, for DIRECT mode only (residual mode does not
    # need it: the baseline it adds back is in the same Load_Estimated space, and the offset
    # cancels). Measured on the full record:
    #     dom  Est-as-Load MAPE 0.82% -> 0.22%   (a near-constant 1.0079 level offset)
    #     bge                  3.30% -> 2.87%   (MIDATL/8.8 — a SHAPE mismatch, not a level)
    # 'hourly_ratio' fits one median Est/Load ratio per EPT hour on the TRAIN split only and
    # applies it unchanged to the test period — the same "fitted on train, frozen on test"
    # arrangement the point models get, rather than a trailing window that would reach into
    # the test period for metered load that is weeks late in real time anyway.
    # Both the corrected and uncorrected scores are always reported.
    'est_to_metered': 'hourly_ratio',   # 'hourly_ratio' | 'none'

    # Also evaluate the (unused-for-fitting) train split. Off by default: for a zero-shot model
    # the train period carries no special meaning, and it is 5x the samples. Worth turning on
    # once to read the seasonal bias off the train/test panels EvalUtils draws.
    'eval_train': False,

    'batch_size': 64,
    'device': 'auto',          # 'auto' | 'cpu' | 'cuda'

    # Where the results land — the SAME tree as the point models, on purpose.
    'result_root': f'{RESULT_ROOT}/evaluation',

    'adapters': {
        'timesfm': {
            # TimesFM 3.0. The pip package is Apache-2.0 but THIS CHECKPOINT is under the
            # TimesFM Non-Commercial License v1.0 (2.5 was Apache-2.0) — research only.
            #   .venv/bin/pip install 'timesfm[torch]'
            'checkpoint': 'google/timesfm-3.0-pytorch',
            'covariates': True,       # pass past_only / past_future; False = univariate
            'make_positive': True,    # load is strictly positive
        },
        'seasonal_naive': {
            'period': 24 * 7,         # same hour, one week back
        },
    },
}

