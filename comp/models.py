"""Phase-2 Heterogeneous Model Families on the Locked Phase-1 Golden Skeleton.

Every family implements the EXACT same interface:
    fit_oof_and_refit(tr_df) -> self   (populates `self.oof_pred` on tr_df via 48h-purged 5-block CV
                                        AND refits the final production model on 100% of tr_df!)
    predict(df) -> 1D array (len(df),)

5 Distinct Model Paradigms:
  1. `LGBMGold`        : Leaf-wise GBDT (Huber 1.8, monotone constraints)
  2. `XGBGold`         : Depth-wise GBDT (pseudo-Huber 1.8, monotone constraints)
  3. `CB6Gold`         : Symmetric oblivious-tree GBDT (depth 6, RMSE, fast CPU)
  4. `Smooth24hMLP`    : Non-tree JOINT 24-hour multi-output Residual MLP (1 row = 1 day -> 24h
                         vector in one forward pass, predicting smooth deviation over lmp_7d_same_hr)
  5. `SmoothHourlyMLP` : Non-tree smooth continuous MLP on standardized 42-col hourly panel

Plus:
  - `LeanResidualQuantileHead`: 5-block bagged Q05/Q95 quantile trees on the decoupled 20-col
    uncertainty feature set (optionally augmented with ensemble disagreement `ens_std`!).
"""

import warnings
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import RobustScaler, StandardScaler

from comp import config as C

warnings.filterwarnings('ignore', message=".*eval_set.*deprecated.*")
warnings.filterwarnings('ignore', category=UserWarning, module='sklearn')


def _monotone_vec(feature_cols):
    return [C.MONOTONE_MAP_RAW.get(c, 0) for c in feature_cols]


def _purged_5block_splits(n, n_blocks=5, purge_h=48):
    blocks = np.array_split(np.arange(n), n_blocks)
    splits = []
    for b in range(n_blocks):
        va_idx = blocks[b]
        va_lo, va_hi = int(va_idx[0]), int(va_idx[-1])
        keep = np.ones(n, dtype=bool)
        keep[max(0, va_lo - purge_h):min(n, va_hi + purge_h + 1)] = False
        tr_idx = np.where(keep)[0]
        splits.append((tr_idx, va_idx))
    return splits


class LGBMGold:
    """Locked Phase-1 Golden LightGBM: 5-block purged OOF + median best_n 100% refit."""

    def __init__(self, feature_cols=None, threads=1):
        self.feature_cols = list(feature_cols or C.FEATURES_GOLD)
        self.threads = threads

    def fit_oof_and_refit(self, tr_df):
        import lightgbm as lgb
        X = tr_df[self.feature_cols].to_numpy(dtype='float32')
        y = tr_df['lmp'].to_numpy(dtype='float64')
        n = len(y)

        p = dict(C.LGBM_GOLD)
        p['objective'] = 'huber'
        p['alpha'] = 1.8
        p['n_jobs'] = self.threads
        p['monotone_constraints'] = _monotone_vec(self.feature_cols)

        oof = np.full(n, np.nan, dtype='float64')
        best_iters = []
        for tr_idx, va_idx in _purged_5block_splits(n):
            m = lgb.LGBMRegressor(**p)
            m.fit(X[tr_idx], y[tr_idx], eval_set=[(X[va_idx], y[va_idx])],
                  callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)])
            oof[va_idx] = m.predict(X[va_idx]).astype('float64')
            best_iters.append(int(getattr(m, 'best_iteration_', 200) or 200))

        self.oof_pred = oof
        final_n = max(int(round(float(np.median(best_iters)) * 1.15)), 80)
        p_full = {**p, 'n_estimators': final_n}
        self.model = lgb.LGBMRegressor(**p_full).fit(X, y)
        return self

    def predict(self, df):
        X = df[self.feature_cols].to_numpy(dtype='float32')
        return self.model.predict(X).astype('float64')


class XGBGold:
    """Depth-wise XGBoost (pseudo-Huber 1.8, monotone): 5-block OOF + median best_n 100% refit."""

    def __init__(self, feature_cols=None, threads=1):
        self.feature_cols = list(feature_cols or C.FEATURES_GOLD)
        self.threads = threads

    def fit_oof_and_refit(self, tr_df):
        import xgboost as xgb
        X = tr_df[self.feature_cols].to_numpy(dtype='float32')
        y = tr_df['lmp'].to_numpy(dtype='float64')
        n = len(y)

        p = dict(C.XGB_GOLD)
        p['objective'] = 'reg:pseudohubererror'
        p['huber_slope'] = 1.8
        p['n_jobs'] = self.threads
        p['monotone_constraints'] = tuple(_monotone_vec(self.feature_cols))

        oof = np.full(n, np.nan, dtype='float64')
        best_iters = []
        for tr_idx, va_idx in _purged_5block_splits(n):
            m = xgb.XGBRegressor(**{**p, 'early_stopping_rounds': 50})
            m.fit(X[tr_idx], y[tr_idx], eval_set=[(X[va_idx], y[va_idx])], verbose=False)
            oof[va_idx] = m.predict(X[va_idx]).astype('float64')
            best_iters.append(int(getattr(m, 'best_iteration', 200) or 200) + 1)

        self.oof_pred = oof
        final_n = max(int(round(float(np.median(best_iters)) * 1.15)), 80)
        self.model = xgb.XGBRegressor(**{**p, 'n_estimators': final_n}).fit(X, y, verbose=False)
        return self

    def predict(self, df):
        X = df[self.feature_cols].to_numpy(dtype='float32')
        return self.model.predict(X).astype('float64')


class CB6Gold:
    """Fast symmetric oblivious-tree CatBoost (depth 6, RMSE): 5-block OOF + 100% refit."""

    def __init__(self, feature_cols=None, threads=1):
        self.feature_cols = list(feature_cols or C.FEATURES_GOLD)
        self.threads = threads

    def fit_oof_and_refit(self, tr_df):
        from catboost import CatBoostRegressor, Pool
        X = tr_df[self.feature_cols].to_numpy(dtype='float32')
        y = tr_df['lmp'].to_numpy(dtype='float64')
        n = len(y)

        p = dict(C.CB6_GOLD)
        p['loss_function'] = 'RMSE'
        p['thread_count'] = self.threads

        oof = np.full(n, np.nan, dtype='float64')
        best_iters = []
        for tr_idx, va_idx in _purged_5block_splits(n):
            m = CatBoostRegressor(**p)
            m.fit(Pool(X[tr_idx], y[tr_idx]), eval_set=Pool(X[va_idx], y[va_idx]),
                  early_stopping_rounds=50, verbose=False)
            oof[va_idx] = m.predict(X[va_idx]).astype('float64')
            best_iters.append(int(m.get_best_iteration() or 200) + 1)

        self.oof_pred = oof
        final_n = max(int(round(float(np.median(best_iters)) * 1.15)), 80)
        self.model = CatBoostRegressor(**{**p, 'iterations': final_n}).fit(Pool(X, y), verbose=False)
        return self

    def predict(self, df):
        X = df[self.feature_cols].to_numpy(dtype='float32')
        return self.model.predict(X).astype('float64')


class Smooth24hMLP:
    """Non-Tree Joint 24-Hour Multi-Output Residual MLP (1 row = 1 full day -> 24h vector).

    Sees all 24 hours of target-day known load/solar/net*fuel + all 24 hours of Day-0 LMP &
    7d-mean LMP simultaneously, predicting smooth residual `lmp[0..23] - lmp_7d_same_hr[0..23]`.
    Trained with 2-seed ensemble & soft tail damping on training residuals so Year-1 summer +40
    spikes do not corrupt smooth winter gradients.
    """

    def __init__(self, seeds=(42, 102)):
        self.seeds = tuple(seeds)

    def _build_day_matrix(self, df):
        """Convert hourly rows (full days of 24h) into (n_days, D) features + (n_days, 24) base."""
        # Group strictly by complete 24-hour days
        counts = df.groupby('day_idx')['hour'].count()
        full_days = counts[counts == C.DAY_HOURS].index.to_numpy(dtype='int64')
        sub = df[df['day_idx'].isin(full_days)].sort_values(['day_idx', 'hour'])
        n_d = len(full_days)

        def mat(col):
            return sub[col].to_numpy(dtype='float64').reshape(n_d, C.DAY_HOURS)

        ll = mat('load_local')
        ls = mat('load_system')
        ss = mat('solar_system')
        nxf = mat('net_scaled_x_fuel')
        sp = mat('solar_pen_sys')
        curt = mat('curtail_hinge')
        lmp_d0 = mat('lmp_lag_min')
        lmp_7d = mat('lmp_7d_same_hr_mean')

        # Scalar daily context (column 0 of each day)
        scalars = np.column_stack([
            mat('fuel_lag')[:, 0],
            mat('is_weekend')[:, 0],
            mat('woy_sin')[:, 0],
            mat('woy_cos')[:, 0],
            mat('exog_resid_7d_mean')[:, 0],
            mat('other_day_eve_net')[:, 0],
            mat('lmp_cutoff_h23')[:, 0],
        ])
        X_day = np.hstack([ll, ls, ss, nxf, sp, curt, lmp_d0 - lmp_7d, scalars])
        return full_days, X_day, lmp_7d, sub

    def _fit_mlp_pair(self, X_tr, Y_tr):
        sc = RobustScaler().fit(X_tr)
        Xs = np.clip(sc.transform(X_tr), -8.0, 8.0)
        # Soft-damp only extreme >4 residuals in MSE training (leaves normal [-4,+4] untouched!)
        Y_soft = np.where(
            np.abs(Y_tr) > 4.0,
            np.sign(Y_tr) * (4.0 + np.log1p(np.maximum(np.abs(Y_tr) - 4.0, 0.0))),
            Y_tr,
        )
        nets = []
        for s in self.seeds:
            net = MLPRegressor(
                hidden_layer_sizes=(128, 64),
                activation='relu',
                alpha=3.0,
                batch_size=32,
                learning_rate_init=2e-3,
                max_iter=200,
                early_stopping=True,
                validation_fraction=0.15,
                n_iter_no_change=15,
                random_state=s,
            )
            net.fit(Xs, Y_soft)
            nets.append(net)
        return sc, nets

    def _predict_mlp_pair(self, sc, nets, X):
        Xs = np.clip(sc.transform(X), -8.0, 8.0)
        return np.mean([net.predict(Xs) for net in nets], axis=0)

    def fit_oof_and_refit(self, tr_df):
        full_days, X_day, base_7d, sub = self._build_day_matrix(tr_df)
        Y_day = sub['lmp'].to_numpy(dtype='float64').reshape(len(full_days), C.DAY_HOURS)
        Y_res = Y_day - base_7d
        n_d = len(full_days)

        # 5-block purged OOF (2-day purge = 48h)
        oof_day = np.full((n_d, C.DAY_HOURS), np.nan, dtype='float64')
        for tr_idx, va_idx in _purged_5block_splits(n_d, n_blocks=5, purge_h=2):
            sc, nets = self._fit_mlp_pair(X_day[tr_idx], Y_res[tr_idx])
            oof_day[va_idx] = base_7d[va_idx] + self._predict_mlp_pair(sc, nets, X_day[va_idx])

        # Map day-level OOF back onto tr_df index order
        oof_series = dict(zip(sub['t'].to_numpy(dtype='int64'), oof_day.ravel()))
        self.oof_pred = np.array([oof_series.get(int(t), np.nan) for t in tr_df['t'].to_numpy()], dtype='float64')
        # Fill any partial-day leading rows with lmp_7d_same_hr_mean fallback
        miss = ~np.isfinite(self.oof_pred)
        if miss.any():
            self.oof_pred[miss] = tr_df['lmp_7d_same_hr_mean'].to_numpy(dtype='float64')[miss]

        # Final 100% refit
        self.sc, self.nets = self._fit_mlp_pair(X_day, Y_res)
        return self

    def predict(self, df):
        full_days, X_day, base_7d, sub = self._build_day_matrix(df)
        pred_day = base_7d + self._predict_mlp_pair(self.sc, self.nets, X_day)
        pred_map = dict(zip(sub['t'].to_numpy(dtype='int64'), pred_day.ravel()))
        return np.array([pred_map[int(t)] for t in df['t'].to_numpy()], dtype='float64')


class SmoothHourlyMLP:
    """Non-Tree Smooth Continuous Hourly MLP on standardized 42-col `FEATURES_GOLD` (~12k rows)."""

    def __init__(self, feature_cols=None, seeds=(42, 102)):
        self.feature_cols = list(feature_cols or C.FEATURES_GOLD)
        self.seeds = tuple(seeds)

    def _fit_pair(self, X_tr, y_tr):
        sc = RobustScaler().fit(X_tr)
        Xs = np.clip(sc.transform(X_tr), -8.0, 8.0)
        y_soft = np.where(y_tr > 7.0, 7.0 + np.log1p(np.maximum(y_tr - 7.0, 0.0)), y_tr)
        nets = []
        for s in self.seeds:
            net = MLPRegressor(
                hidden_layer_sizes=(128, 64),
                activation='relu',
                alpha=1.0,
                batch_size=128,
                learning_rate_init=2e-3,
                max_iter=120,
                early_stopping=True,
                validation_fraction=0.12,
                n_iter_no_change=12,
                random_state=s,
            )
            net.fit(Xs, y_soft)
            nets.append(net)
        return sc, nets

    def _predict_pair(self, sc, nets, X):
        Xs = np.clip(sc.transform(X), -8.0, 8.0)
        return np.mean([net.predict(Xs) for net in nets], axis=0)

    def fit_oof_and_refit(self, tr_df):
        X = tr_df[self.feature_cols].to_numpy(dtype='float64')
        y = tr_df['lmp'].to_numpy(dtype='float64')
        n = len(y)

        oof = np.full(n, np.nan, dtype='float64')
        for tr_idx, va_idx in _purged_5block_splits(n):
            sc, nets = self._fit_pair(X[tr_idx], y[tr_idx])
            oof[va_idx] = self._predict_pair(sc, nets, X[va_idx])
        self.oof_pred = oof
        self.sc, self.nets = self._fit_pair(X, y)
        return self

    def predict(self, df):
        X = df[self.feature_cols].to_numpy(dtype='float64')
        return self._predict_pair(self.sc, self.nets, X)


class LeanResidualQuantileHead:
    """5-Block Bagged Q05/Q95 quantile trees on decoupled 20-col uncertainty features (+ optional ens_std)."""

    def __init__(self, quantile_cols=None, threads=1):
        self.quantile_cols = list(quantile_cols or C.QUANTILE_FEATURES_LEAN)
        self.threads = threads

    def _make_X(self, df, extra_std=None):
        X = df[self.quantile_cols].to_numpy(dtype='float32')
        if extra_std is not None:
            X = np.column_stack([X, np.asarray(extra_std, dtype='float32')])
        return X

    def fit(self, tr_df, r_oof, extra_std_tr=None):
        import lightgbm as lgb
        Xq = self._make_X(tr_df, extra_std_tr)
        n = len(r_oof)
        splits = _purged_5block_splits(n)
        self.q05_bag, self.q95_bag = [], []

        for alpha_q, store in ((0.05, self.q05_bag), (0.95, self.q95_bag)):
            pq = dict(C.LGBM_QUANTILE)
            pq['objective'] = 'quantile'
            pq['alpha'] = alpha_q
            pq['n_jobs'] = self.threads
            for tr_idx, va_idx in splits:
                mq = lgb.LGBMRegressor(**pq)
                mq.fit(Xq[tr_idx], r_oof[tr_idx], eval_set=[(Xq[va_idx], r_oof[va_idx])],
                       callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)])
                store.append(mq)
        return self

    def predict(self, df, point, extra_std_te=None):
        Xq = self._make_X(df, extra_std_te)
        rq05 = np.mean([m.predict(Xq).astype('float64') for m in self.q05_bag], axis=0)
        rq95 = np.mean([m.predict(Xq).astype('float64') for m in self.q95_bag], axis=0)
        return np.minimum(point + rq05, point), np.maximum(point + rq95, point)


def make_family(name, feature_cols=None, threads=1):
    """Instantiate one of the 5 Phase-2 model paradigms by name."""
    fcols = list(feature_cols or C.FEATURES_GOLD)
    if name == 'lgbm':
        return LGBMGold(fcols, threads=threads)
    if name == 'xgb':
        return XGBGold(fcols, threads=threads)
    if name == 'cb6':
        return CB6Gold(fcols, threads=threads)
    if name == 'mlp_24h':
        return Smooth24hMLP(seeds=(42, 102))
    if name == 'mlp_hr':
        return SmoothHourlyMLP(fcols, seeds=(42, 102))
    raise ValueError(f"Unknown model family: {name}")


class Phase2EnsembleForecaster:
    """Production wrapper combining selected Phase-2 families + LeanResidualQuantileHead."""

    def __init__(self, weights=None, feature_cols=None, quantile_cols=None,
                 use_ens_std=False, threads=1):
        self.weights = dict(weights or {'lgbm': 0.45, 'xgb': 0.35, 'mlp_hr': 0.20})
        total = sum(self.weights.values())
        self.weights = {k: v / total for k, v in self.weights.items() if v > 0}
        self.feature_cols = list(feature_cols or C.FEATURES_GOLD)
        self.quantile_cols = list(quantile_cols or C.QUANTILE_FEATURES_LEAN)
        self.use_ens_std = use_ens_std
        self.threads = threads

    def fit(self, tr_df):
        y_tr = tr_df['lmp'].to_numpy(dtype='float64')
        self.models = {}
        oof_parts = {}
        for fam in self.weights:
            m = make_family(fam, self.feature_cols, threads=self.threads).fit_oof_and_refit(tr_df)
            self.models[fam] = m
            oof_parts[fam] = m.oof_pred

        ens_oof = sum(w * oof_parts[fam] for fam, w in self.weights.items())
        std_tr = None
        if self.use_ens_std and len(self.weights) >= 2:
            std_tr = np.std(np.column_stack([oof_parts[f] for f in self.weights]), axis=1)

        self.qhead = LeanResidualQuantileHead(self.quantile_cols, threads=self.threads).fit(
            tr_df, y_tr - ens_oof, extra_std_tr=std_tr
        )
        return self

    def predict(self, te_df):
        preds = {fam: m.predict(te_df) for fam, m in self.models.items()}
        point = sum(w * preds[fam] for fam, w in self.weights.items())
        std_te = None
        if self.use_ens_std and len(self.weights) >= 2:
            std_te = np.std(np.column_stack([preds[f] for f in self.weights]), axis=1)
        q05, q95 = self.qhead.predict(te_df, point, extra_std_te=std_te)
        return {'point': point, 'q05': q05, 'q95': q95}
