# Entry points live in scripts/ but import the package from the repo root, and running
# `python scripts/foo.py` puts scripts/ on sys.path rather than the root. Prepend the root so
# `import src...` resolves from any working directory.
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent))
import os

import src.config as cfg
from src.feature_engine import build_or_load_matrix, get_tree_train, build_timeseries_matrix
from src.models._utils import run_tag
from src.model_evaluator import ModelEvaluator, TREE_MODELS, SEQ_MODELS
from src.models import xgboost as xgb_mod
from src.models import lightgbm as lgb_mod
from src.models import transformer as transformer_mod
from src.models import lstm as lstm_mod
from src.models import mstnn as mstnn_mod
from src.models import archformer as archformer_mod
from src.models import xgboost_residual as xgb_res_mod
from src.models import lightgbm_residual as lgbm_res_mod
from src.models import transformer_residual as tr_res_mod
from src.models import lstm_residual as lstm_res_mod
from src.models import mstnn_residual as mstnn_res_mod
from src.models import archformer_residual as archformer_res_mod

print(f"Residual baseline: per-clock-hour mean of {cfg.BASELINE_COL} over the lookback "
      f"window, in {cfg.TARGET_UNIT}")

# (name, module, params, saved filename). Direct and residual variants of each model; the
# trees share the 2D matrix, the nets the 3D one. TRAIN_CONFIG / PJM_TRAIN_ONLY pick which run.
TREES = [
    ('xgboost',           xgb_mod,      cfg.XGB_PARAMS,           'xgboost_24_models.pkl'),
    ('lightgbm',          lgb_mod,      cfg.LGBM_PARAMS,          'lightgbm_24_models.pkl'),
    ('xgboost_residual',  xgb_res_mod,  cfg.XGB_RESIDUAL_PARAMS,  'xgboost_residual_24_models.pkl'),
    ('lightgbm_residual', lgbm_res_mod, cfg.LGBM_RESIDUAL_PARAMS, 'lightgbm_residual_24_models.pkl'),
]
NETS = [
    ('transformer',          transformer_mod,    cfg.TRANSFORMER_PARAMS,          cfg.TRANSFORMER_FEATURE_CONFIG),
    ('lstm',                 lstm_mod,           cfg.LSTM_PARAMS,                 cfg.LSTM_FEATURE_CONFIG),
    ('mstnn',                mstnn_mod,          cfg.MSTNN_PARAMS,                cfg.MSTNN_FEATURE_CONFIG),
    ('archformer',           archformer_mod,     cfg.ARCHFORMER_PARAMS,           cfg.ARCHFORMER_FEATURE_CONFIG),
    ('transformer_residual', tr_res_mod,         cfg.TRANSFORMER_RESIDUAL_PARAMS, cfg.TRANSFORMER_FEATURE_CONFIG),
    ('lstm_residual',        lstm_res_mod,       cfg.LSTM_RESIDUAL_PARAMS,        cfg.LSTM_FEATURE_CONFIG),
    ('mstnn_residual',       mstnn_res_mod,      cfg.MSTNN_RESIDUAL_PARAMS,       cfg.MSTNN_FEATURE_CONFIG),
    ('archformer_residual',  archformer_res_mod, cfg.ARCHFORMER_RESIDUAL_PARAMS,  cfg.ARCHFORMER_FEATURE_CONFIG),
]
assert {n for n, *_ in TREES} == set(TREE_MODELS) and {n for n, *_ in NETS} == set(SEQ_MODELS)


def _model_path(name, filename):
    """Where the trainer just saved this model -- the same run_tag helper the trainers use."""
    return os.path.join(cfg.MODEL_ROOT, name, run_tag(), filename)


def _run_eval(model_name, model_path):
    """训练完成后立即在 val 上评估（config.SPLIT_DATES）。预测已从训练流水线里剥离，
    是每天独立跑的事；训练只负责 train + evaluate。"""
    models = {n: {'enabled': 0, 'model_path': ''} for n in TREE_MODELS + SEQ_MODELS}
    models[model_name] = {'enabled': 1, 'model_path': model_path}
    evaluator = ModelEvaluator({
        'result_dir': f'{cfg.RESULT_ROOT}/evaluation',
        'models':     models,
        'single_day': {'enabled': 0, 'model': model_name, 'model_path': model_path, 'date': ''},
    })
    evaluator.load_data()
    evaluator.evaluate_all()


def _banner(name):
    print(f"\n{'='*60}\n{name} | split: {cfg.split_tag()}\n{'='*60}")


# --- Tree models (2D matrix) ---
if any(cfg.TRAIN_CONFIG[n] for n, *_ in TREES):
    X_opt, y_opt = build_or_load_matrix(cfg.CLEANED_PATH, cfg.MATRIX_DIR)
    X_train, y_train = get_tree_train(X_opt, y_opt)
    for name, mod, params, filename in TREES:
        if not cfg.TRAIN_CONFIG[name]:
            continue
        _banner(name)
        mod.train(X_train, y_train, params, cfg.TREE_FEATURE_CONFIG)
        _run_eval(name, _model_path(name, filename))

# --- Sequence models (3D matrix) ---
if any(cfg.TRAIN_CONFIG[n] for n, *_ in NETS):
    X_3d, y_3d, mask_3d, timestamps_3d = build_timeseries_matrix(cfg.CLEANED_PATH, cfg.MATRIX_DIR)
    for name, mod, params, feature_cfg in NETS:
        if not cfg.TRAIN_CONFIG[name]:
            continue
        _banner(name)
        mod.train(X_3d, y_3d, mask_3d, timestamps_3d, params, feature_cfg)
        _run_eval(name, _model_path(name, f'{name}_best.pth'))
