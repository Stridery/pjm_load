"""
Run every trained model on the assembled forecast sample for one target day.

Reuses the evaluator's model registry (TREE_MODELS / SEQ_MODELS / *_MOD / SEQ_PARAMS) so serving
and evaluation can never disagree about which models exist or how to drive them. Feature parity
with training is guaranteed by src/serving/features (golden-tested); this layer only loads the
weights and calls each model's predict() with the convention its family needs:
    tree           predict(path, X_opt)                     -> MW directly
    sequence       predict(path, X_3d, params)              -> y-standardized, inverse below
    MoE sequence    predict(path, X_3d, timestamps, params) -> y-standardized, inverse below
Residual variants are transparent: their own predict() adds the baseline back internally.
"""

import glob
import os

import joblib
import numpy as np

from src.config import MODEL_ROOT, MATRIX_DIR, TRANSFORMER_FEATURE_CONFIG, split_tag
from src.model_evaluator import TREE_MODELS, SEQ_MODELS, TREE_MOD, SEQ_MOD, SEQ_PARAMS
from src.serving.features import build_sequence_sample, build_tree_sample
from src import trend

_ALL_MOD = {**TREE_MOD, **SEQ_MOD}


def _run_dirs(model_root, model):
    """The run dir of `model` trained on the configured split (config.SPLIT_DATES), if any.

    Only that one: a retrain on new dates leaves the previous run dir beside it, and its
    weights were fitted against other scalers.
    """
    d = os.path.join(model_root, model, split_tag())
    return [d] if os.path.isdir(d) else []


def _weights_for(model_root, model):
    """Weight files for `model` from its run on the current split (see _run_dirs)."""
    out = []
    for d in _run_dirs(model_root, model):
        out += glob.glob(os.path.join(d, f'{model}_*.pkl'))
        single = os.path.join(d, f'{model}_best.pth')
        # A seed ensemble (ARCHFormer) has members {model}_best_seed{N}.pth and no single file;
        # it is still addressed by the canonical path, and its predict() averages the members.
        if os.path.exists(single) or glob.glob(os.path.join(d, f'{model}_best_seed*.pth')):
            out.append(single)
    return out


def _weight_path(model_root, model):
    """The single saved-weight file for a model."""
    hits = _weights_for(model_root, model)
    if not hits:
        raise FileNotFoundError(
            f"No weights for '{model}' under {model_root}/{model}/{split_tag()}/ — train it "
            f"on the current SPLIT_DATES.")
    if len(hits) > 1:
        raise RuntimeError(f"Multiple weight files for '{model}': {hits}.")
    return hits[0]


def available_models(model_root=None):
    """The models that have weights on the current split, in registry order."""
    model_root = model_root or MODEL_ROOT
    return [m for m in TREE_MODELS + SEQ_MODELS if _weights_for(model_root, m)]


def _y_scaler(matrix_dir):
    lb = TRANSFORMER_FEATURE_CONFIG['lookback_hours']
    hh = TRANSFORMER_FEATURE_CONFIG['latest_info_hour']
    hits = glob.glob(os.path.join(matrix_dir, f'y_scaler_lb{lb}_h{hh}.pkl'))
    if not hits:
        raise FileNotFoundError(f"No y_scaler in {matrix_dir} — train first.")
    return joblib.load(hits[0])


def forecast_day(window_df, target_day, models=None, model_root=None, matrix_dir=None):
    """{model: np.array(24) of MW} — every model's forecast for `target_day`.

    window_df must hold the recent ~30 days PLUS a (calendar-only is fine) row for target_day.
    """
    model_root = model_root or MODEL_ROOT
    matrix_dir = matrix_dir or MATRIX_DIR
    models = models or available_models(model_root)

    need_seq  = any(m in SEQ_MODELS for m in models)
    need_tree = any(m in TREE_MODELS for m in models)
    X_3d = build_sequence_sample(window_df, target_day, matrix_dir)[0] if need_seq else None
    X_opt = build_tree_sample(window_df, target_day, matrix_dir) if need_tree else None
    y_scaler = _y_scaler(matrix_dir) if need_seq else None
    ts = np.array([target_day])
    # Matrices built detrended (src/trend.py) give detrended MW: the samples above were
    # detrended the same way, and the trend at target_day is added back to every output.
    tr_params = trend.load_params(matrix_dir)

    def _one(name, path):
        mod = _ALL_MOD[name]
        if name in TREE_MODELS:
            mw = mod.predict(path, X_opt)                                    # (1, 24) MW
        else:
            mw = y_scaler.inverse_transform(mod.predict(path, X_3d, SEQ_PARAMS[name]))
        return trend.restore(mw, ts, params=tr_params) if tr_params else mw

    return {m: np.asarray(_one(m, _weight_path(model_root, m)), dtype=float)[0] for m in models}
