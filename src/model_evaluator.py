# src/model_evaluator.py
import os

import joblib
import numpy as np
import pandas as pd

from src.feature_engine import build_or_load_matrix, build_timeseries_matrix, split_by_date
from src.config import (
    CLEANED_PATH, MATRIX_DIR, RESULT_ROOT, TRANSFORMER_FEATURE_CONFIG,
    TRANSFORMER_PARAMS, LSTM_PARAMS, MSTNN_PARAMS, ARCHFORMER_PARAMS,
    TRANSFORMER_RESIDUAL_PARAMS, LSTM_RESIDUAL_PARAMS, MSTNN_RESIDUAL_PARAMS,
    ARCHFORMER_RESIDUAL_PARAMS,
)
from src.models import xgboost as xgboost_mod
from src.models import lightgbm as lightgbm_mod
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
from src.models._eval_utils import plot_single_day
from src import trend

# Residual models are drop-ins: same matrices, same predict()/evaluate() signatures. They
# only differ in what they regress on, and that lives entirely inside their modules.
TREE_MODELS = ['xgboost', 'lightgbm', 'xgboost_residual', 'lightgbm_residual']
SEQ_MODELS  = ['transformer', 'lstm', 'mstnn', 'archformer',
               'transformer_residual', 'lstm_residual', 'mstnn_residual', 'archformer_residual']

TREE_MOD = {'xgboost': xgboost_mod, 'lightgbm': lightgbm_mod,
            'xgboost_residual': xgb_res_mod, 'lightgbm_residual': lgbm_res_mod}
SEQ_MOD  = {'transformer': transformer_mod, 'lstm': lstm_mod,
            'mstnn': mstnn_mod, 'archformer': archformer_mod,
            'transformer_residual': tr_res_mod, 'lstm_residual': lstm_res_mod,
            'mstnn_residual': mstnn_res_mod, 'archformer_residual': archformer_res_mod}

# One params registry, keyed exactly like SEQ_MOD -- imported by both the evaluator's own
# call sites AND serving, so a model can never be in one map and missing from the other.
SEQ_PARAMS = {'transformer': TRANSFORMER_PARAMS, 'lstm': LSTM_PARAMS,
              'mstnn': MSTNN_PARAMS, 'archformer': ARCHFORMER_PARAMS,
              'transformer_residual': TRANSFORMER_RESIDUAL_PARAMS,
              'lstm_residual': LSTM_RESIDUAL_PARAMS,
              'mstnn_residual': MSTNN_RESIDUAL_PARAMS,
              'archformer_residual': ARCHFORMER_RESIDUAL_PARAMS}
assert set(SEQ_PARAMS) == set(SEQ_MOD), "SEQ_PARAMS and SEQ_MOD must cover the same models"


_TRAIN, _VAL = 0, 1          # positions in split_by_date's (train, val, test)


class ModelEvaluator:
    def __init__(self, eval_cfg):
        self.cfg = eval_cfg
        self.X_opt = self.y_opt = None
        self.X_3d = self.y_3d = self.mask_3d = self.timestamps_3d = self.y_scaler = None

    # --- Data loading ---

    def _enabled(self, names):
        # .get() rather than [] — Model_Training builds a config holding only the model it
        # just trained, so a missing key means "not this run", not a bug.
        return [m for m in names if self.cfg['models'].get(m, {}).get('enabled')]

    def _needs_tree(self):
        if self._enabled(TREE_MODELS):
            return True
        sd = self.cfg.get('single_day', {})
        return sd.get('enabled', 0) and sd.get('model') in TREE_MODELS

    def _needs_sequence(self):
        if self._enabled(SEQ_MODELS):
            return True
        sd = self.cfg.get('single_day', {})
        return sd.get('enabled', 0) and sd.get('model') in SEQ_MODELS

    def load_data(self):
        if self._needs_tree():
            self.X_opt, self.y_opt = build_or_load_matrix(CLEANED_PATH, MATRIX_DIR)
        if self._needs_sequence():
            self.X_3d, self.y_3d, self.mask_3d, self.timestamps_3d = build_timeseries_matrix(
                CLEANED_PATH, MATRIX_DIR
            )
            # Name the scaler exactly rather than globbing 'y_scaler_*.pkl' and taking [0].
            lb = TRANSFORMER_FEATURE_CONFIG['lookback_hours']
            hh = TRANSFORMER_FEATURE_CONFIG['latest_info_hour']
            y_scaler_path = os.path.join(MATRIX_DIR, f'y_scaler_lb{lb}_h{hh}.pkl')
            if not os.path.exists(y_scaler_path):
                raise FileNotFoundError(f"No y_scaler at {y_scaler_path} — train first.")
            self.y_scaler = joblib.load(y_scaler_path)

    # --- Split helpers ---

    # Every metric is computed on config.SPLIT_DATES' VAL window. "train" (the in-sample panel of
    # the plots) is the train window. The test window is held out and not scored here.

    def _tree_split(self, which):
        idx = self.X_opt.index[split_by_date(self.X_opt.index)[which]]
        return self.X_opt.loc[idx].drop(columns=['is_target_valid']), self.y_opt.loc[idx]

    def _seq_split(self, which):
        pos = split_by_date(self.timestamps_3d)[which]
        return self.X_3d[pos], self.y_3d[pos], self.timestamps_3d[pos]

    def _inverse_transform(self, scaled_2d):
        N, P = scaled_2d.shape
        return (
            self.y_scaler
            .inverse_transform(scaled_2d.flatten().reshape(-1, 1))
            .reshape(N, P)
        )

    # --- Public API ---

    def evaluate_all(self):
        result_base = self.cfg.get('result_dir', 'results/evaluation')

        tree_enabled = self._enabled(TREE_MODELS)
        if tree_enabled:
            X_eval, y_eval   = self._tree_split(_VAL)
            X_train, y_train = self._tree_split(_TRAIN)
            y_true_np        = y_eval.values
            y_true_train_np  = y_train.values
            timestamps       = pd.to_datetime(y_eval.index)
            timestamps_train = pd.to_datetime(y_train.index)

            for model_name in tree_enabled:
                print(f"\n====== Loading {model_name.upper()} ======")
                model_path = self.cfg['models'][model_name]['model_path']
                # Mirror the model's run directory name.
                run_tag    = os.path.basename(os.path.dirname(model_path))
                result_dir = os.path.join(result_base, model_name, run_tag)
                mod = TREE_MOD[model_name]
                mod.evaluate(model_path, X_eval, y_true_np, timestamps, result_dir,
                             X_train=X_train, y_true_train=y_true_train_np,
                             timestamps_train=timestamps_train)

        seq_enabled = self._enabled(SEQ_MODELS)
        if seq_enabled:
            X_ev, y_ev_scaled, eval_timestamps     = self._seq_split(_VAL)
            X_tr, y_tr_scaled, train_timestamps    = self._seq_split(_TRAIN)
            y_true_mw       = self._inverse_transform(y_ev_scaled)
            y_true_train_mw = self._inverse_transform(y_tr_scaled)

            for model_name in seq_enabled:
                print(f"\n====== Loading {model_name.upper()} ======")
                model_path = self.cfg['models'][model_name]['model_path']
                # Mirror the model's run directory name.
                run_tag    = os.path.basename(os.path.dirname(model_path))
                result_dir = os.path.join(result_base, model_name, run_tag)
                mod    = SEQ_MOD[model_name]
                params = SEQ_PARAMS[model_name]
                mod.evaluate(model_path, X_ev, y_true_mw, self.y_scaler,
                             eval_timestamps, result_dir, params,
                             X_train=X_tr, y_true_train_mw=y_true_train_mw,
                             timestamps_train=train_timestamps)

    def show_single_day(self, model_name, model_path, date_str):
        from pathlib import Path

        if model_name in ['xgboost', 'lightgbm']:
            target = pd.to_datetime(date_str)
            if target not in self.X_opt.index:
                raise ValueError(f"{date_str} not found in 2D matrix index.")
            x_row    = self.X_opt.loc[[target]].drop(columns=['is_target_valid'])
            true_24h = self.y_opt.loc[target].values
            mod      = xgboost_mod if model_name == 'xgboost' else lightgbm_mod
            pred_24h = mod.predict(model_path, x_row).flatten()

        else:  # sequence models
            target = pd.to_datetime(date_str)
            idx = np.where(pd.to_datetime(self.timestamps_3d) == target)[0]
            if len(idx) == 0:
                raise ValueError(f"{date_str} not found in 3D matrix timestamps.")
            mod, params = SEQ_MOD[model_name], SEQ_PARAMS[model_name]
            pred_scaled = mod.predict(model_path, self.X_3d[idx], params)
            pred_24h = self._inverse_transform(pred_scaled).flatten()
            true_24h = self._inverse_transform(self.y_3d[idx]).flatten()

        # Matrix values are detrended on a zone with a load trend; plot real MW.
        true_24h = trend.restore(true_24h[None, :], [target])[0]
        pred_24h = trend.restore(pred_24h[None, :], [target])[0]

        model_subdir = os.path.join(*Path(model_path).parts[2:-1])
        save_path = os.path.join(RESULT_ROOT, 'singleday', model_subdir, f'{date_str}.png')
        plot_single_day(model_name.upper(), date_str, true_24h, pred_24h, save_path=save_path)
