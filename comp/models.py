"""Phase-3 Final Locking Models: Conservative Heterogeneous 3-Tree + Pure Forward OOF Intervals.

Key principles locked by Rounds 1-7 single-factor statistical screening:
  1. Conservative tree regularization (`LGBM_CONS 20/40/10`, `XGB_CONS`, `CB6_CONS`) eliminates
     winter overfitting (proven 7/7 win over higher-capacity trees in Jan-Feb).
  2. Strictly Forward Expanding 4-Fold CV (`45->59%`, `59->73%`, `73->86%`, `86->100%`) yields
     forward-calibrated tree counts AND true forward OOF residuals for the decoupled 20-col
     residual quantile head (fixing bidirectional 5-block residual distortion).
  3. Weekday/Weekend-matched 14-day periodic anchor branch (`LGBMForward(target_mode='wdtype14d')`)
     provides orthogonal low-correlation diversity (`err_corr=0.747`), doubling Jan-Feb Extreme F1
     and cutting Winter MAE across all 4 evaluation windows.
"""

import warnings
import numpy as np

from comp import config as C
from comp import intervals

warnings.filterwarnings('ignore', message=".*eval_set.*deprecated.*")


def _monotone_vec(feature_cols, target_mode='raw'):
    vec = []
    for c in feature_cols:
        if target_mode != 'raw' and c == 'lmp_lag_min':
            vec.append(0)
        else:
            vec.append(C.MONOTONE_MAP_RAW.get(c, 0))
    return vec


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


def _forward_expanding_splits(n, starts=(0.45, 0.59, 0.73, 0.86), ends=(0.59, 0.73, 0.86, 1.00)):
    """Strictly causal forward expanding folds covering the second 55% of training history."""
    splits = []
    for s, e in zip(starts, ends):
        i_s, i_e = int(round(n * s)), int(round(n * e))
        if i_e > i_s + 48 and i_s > 480:
            splits.append((np.arange(0, i_s), np.arange(i_s, i_e)))
    return splits


def _season_cos_weights(tr_df, ref_t, amp=0.30):
    doy_tr = (tr_df['t'].to_numpy(dtype='float64') / 24.0) % 365.25
    doy_te = float((ref_t / 24.0) % 365.25)
    return 1.0 + amp * np.cos(2.0 * np.pi * (doy_tr - doy_te) / 365.25)


def _forward_final_n(iters, min_n=60):
    return max(int(round((0.5 * float(np.median(iters)) + 0.5 * iters[-1]) * 1.05)), min_n)


class LGBMForward:
    """Conservative Leaf-wise LightGBM (Huber 1.8, monotone) with pure forward calibration."""

    def __init__(self, feature_cols=None, target_mode='raw', es_mode='expand4',
                 cos_amp=0.0, threads=1):
        self.feature_cols = list(feature_cols or C.FEATURES_F50)
        self.target_mode = target_mode      # 'raw' | 'wdtype14d'
        self.es_mode = es_mode              # 'expand4' | 'es88'
        self.cos_amp = float(cos_amp)
        self.threads = threads

    def _anchor(self, df):
        if self.target_mode == 'wdtype14d':
            return df['lmp_14d_wdtype_hr_mean'].to_numpy(dtype='float64')
        return np.zeros(len(df), dtype='float64')

    def fit_oof_and_refit(self, tr_df, ref_t=None):
        import lightgbm as lgb
        X = tr_df[self.feature_cols].to_numpy(dtype='float32')
        anchor = self._anchor(tr_df)
        y = tr_df['lmp'].to_numpy(dtype='float64') - anchor
        n = len(y)

        sw = None
        if self.cos_amp > 0.0:
            t_target = float(tr_df['t'].iloc[-1] + 24) if ref_t is None else float(ref_t)
            sw = _season_cos_weights(tr_df, t_target, amp=self.cos_amp)

        p = dict(C.LGBM_CONS)
        p['objective'] = 'huber'
        p['alpha'] = 1.8
        p['n_jobs'] = self.threads
        p['monotone_constraints'] = _monotone_vec(self.feature_cols, self.target_mode)

        oof = np.full(n, np.nan, dtype='float64')
        if self.es_mode == 'es88':
            sp = int(n * 0.88)
            m_es = lgb.LGBMRegressor(**p)
            if sw is not None:
                m_es.fit(X[:sp], y[:sp], sample_weight=sw[:sp],
                         eval_set=[(X[sp:], y[sp:])], eval_sample_weight=[sw[sp:]],
                         callbacks=[lgb.early_stopping(50, verbose=False)])
            else:
                m_es.fit(X[:sp], y[:sp], eval_set=[(X[sp:], y[sp:])],
                         callbacks=[lgb.early_stopping(50, verbose=False)])
            oof[sp:] = anchor[sp:] + m_es.predict(X[sp:]).astype('float64')
            best_n = max(int(getattr(m_es, 'best_iteration_', 180) or 180), 50)
            final_n = int(round(best_n * 1.05))
        else:
            iters = []
            for ti, vi in _forward_expanding_splits(n):
                m = lgb.LGBMRegressor(**p)
                if sw is not None:
                    m.fit(X[ti], y[ti], sample_weight=sw[ti],
                          eval_set=[(X[vi], y[vi])], eval_sample_weight=[sw[vi]],
                          callbacks=[lgb.early_stopping(50, verbose=False)])
                else:
                    m.fit(X[ti], y[ti], eval_set=[(X[vi], y[vi])],
                          callbacks=[lgb.early_stopping(50, verbose=False)])
                oof[vi] = anchor[vi] + m.predict(X[vi]).astype('float64')
                iters.append(int(getattr(m, 'best_iteration_', 180) or 180))
            final_n = _forward_final_n(iters, min_n=60)

        self.oof_pred = oof
        m_full = lgb.LGBMRegressor(**{**p, 'n_estimators': final_n})
        if sw is not None:
            m_full.fit(X, y, sample_weight=sw)
        else:
            m_full.fit(X, y)
        self.model = m_full
        return self

    def predict(self, df):
        X = df[self.feature_cols].to_numpy(dtype='float32')
        return self._anchor(df) + self.model.predict(X).astype('float64')


class XGBForward:
    """Conservative Depth-wise XGBoost (pseudo-Huber 1.8, monotone) with forward expanding OOF."""

    def __init__(self, feature_cols=None, threads=1):
        self.feature_cols = list(feature_cols or C.FEATURES_F50)
        self.threads = threads

    def fit_oof_and_refit(self, tr_df, ref_t=None):
        import xgboost as xgb
        X = tr_df[self.feature_cols].to_numpy(dtype='float32')
        y = tr_df['lmp'].to_numpy(dtype='float64')
        n = len(y)

        p = dict(C.XGB_CONS)
        p['objective'] = 'reg:pseudohubererror'
        p['huber_slope'] = 1.8
        p['n_jobs'] = self.threads
        p['monotone_constraints'] = tuple(_monotone_vec(self.feature_cols, 'raw'))

        oof = np.full(n, np.nan, dtype='float64')
        iters = []
        for ti, vi in _forward_expanding_splits(n):
            m = xgb.XGBRegressor(**{**p, 'early_stopping_rounds': 50})
            m.fit(X[ti], y[ti], eval_set=[(X[vi], y[vi])], verbose=False)
            oof[vi] = m.predict(X[vi]).astype('float64')
            iters.append(int(getattr(m, 'best_iteration', 180) or 180) + 1)

        self.oof_pred = oof
        final_n = _forward_final_n(iters, min_n=60)
        self.model = xgb.XGBRegressor(**{**p, 'n_estimators': final_n}).fit(X, y, verbose=False)
        return self

    def predict(self, df):
        X = df[self.feature_cols].to_numpy(dtype='float32')
        return self.model.predict(X).astype('float64')


class CB6Forward:
    """Conservative Symmetric Oblivious-Tree CatBoost (depth 6, RMSE) with forward expanding OOF."""

    def __init__(self, feature_cols=None, threads=1):
        self.feature_cols = list(feature_cols or C.FEATURES_F50)
        self.threads = threads

    def fit_oof_and_refit(self, tr_df, ref_t=None):
        from catboost import CatBoostRegressor, Pool
        X = tr_df[self.feature_cols].to_numpy(dtype='float32')
        y = tr_df['lmp'].to_numpy(dtype='float64')
        n = len(y)

        p = dict(C.CB6_CONS)
        p['loss_function'] = 'RMSE'
        p['thread_count'] = self.threads

        oof = np.full(n, np.nan, dtype='float64')
        iters = []
        for ti, vi in _forward_expanding_splits(n):
            m = CatBoostRegressor(**p)
            m.fit(Pool(X[ti], y[ti]), eval_set=Pool(X[vi], y[vi]),
                  early_stopping_rounds=50, verbose=False)
            oof[vi] = m.predict(X[vi]).astype('float64')
            iters.append(int(m.get_best_iteration() or 180) + 1)

        self.oof_pred = oof
        final_n = _forward_final_n(iters, min_n=60)
        self.model = CatBoostRegressor(**{**p, 'iterations': final_n}).fit(Pool(X, y), verbose=False)
        return self

    def predict(self, df):
        X = df[self.feature_cols].to_numpy(dtype='float32')
        return self.model.predict(X).astype('float64')


class Regime3LGBMForward:
    """3-Regime Specialist LightGBM (Overnight / Midday / Evening) with conservative es88 refit."""

    def __init__(self, feature_cols=None, threads=1):
        self.feature_cols = list(feature_cols or C.FEATURES_F50)
        self.threads = threads

    def fit_oof_and_refit(self, tr_df, ref_t=None):
        reg_tr = intervals.hour_to_regime(tr_df['hour'].to_numpy())
        self.reg_models = {}
        oof = np.full(len(tr_df), np.nan, dtype='float64')
        for r_id in (0, 1, 2):
            mask = (reg_tr == r_id)
            sub = tr_df.iloc[np.where(mask)[0]]
            m = LGBMForward(self.feature_cols, target_mode='raw', es_mode='es88',
                            threads=self.threads).fit_oof_and_refit(sub)
            self.reg_models[r_id] = m
            oof[mask] = m.oof_pred
        self.oof_pred = oof
        return self

    def predict(self, df):
        reg = intervals.hour_to_regime(df['hour'].to_numpy())
        out = np.empty(len(df), dtype='float64')
        for r_id in (0, 1, 2):
            mask = (reg == r_id)
            if mask.any():
                out[mask] = self.reg_models[r_id].predict(df.iloc[np.where(mask)[0]])
        return out


class LeanResidualQuantileHead:
    """5-Block Bagged Q05/Q95 quantile trees on strictly forward OOF residuals (20 cols + optional ens_std)."""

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
        r_oof = np.asarray(r_oof, dtype='float64')
        valid = np.isfinite(r_oof)
        if extra_std_tr is not None:
            extra_std_tr = np.asarray(extra_std_tr, dtype='float64')
            valid = valid & np.isfinite(extra_std_tr)
            extra_std_tr = extra_std_tr[valid]
        sub_df = tr_df.iloc[np.where(valid)[0]]
        r_sub = r_oof[valid]

        Xq = self._make_X(sub_df, extra_std_tr)
        splits = _purged_5block_splits(len(r_sub))
        self.q05_bag, self.q95_bag = [], []

        for alpha_q, store in ((0.05, self.q05_bag), (0.95, self.q95_bag)):
            pq = dict(C.LGBM_QUANTILE)
            pq['objective'] = 'quantile'
            pq['alpha'] = alpha_q
            pq['n_jobs'] = self.threads
            for ti, vi in splits:
                mq = lgb.LGBMRegressor(**pq)
                mq.fit(Xq[ti], r_sub[ti], eval_set=[(Xq[vi], r_sub[vi])],
                       callbacks=[lgb.early_stopping(50, verbose=False)])
                store.append(mq)
        return self

    def predict(self, df, point, extra_std_te=None):
        Xq = self._make_X(df, extra_std_te)
        rq05 = np.mean([m.predict(Xq).astype('float64') for m in self.q05_bag], axis=0)
        rq95 = np.mean([m.predict(Xq).astype('float64') for m in self.q95_bag], axis=0)
        return np.minimum(point + rq05, point), np.maximum(point + rq95, point)


def make_family(name, feature_cols=None, threads=1):
    fcols = list(feature_cols or C.FEATURES_F50)
    if name == 'lgb_raw':
        return LGBMForward(fcols, target_mode='raw', es_mode='expand4', threads=threads)
    if name == 'lgb_es88':
        return LGBMForward(fcols, target_mode='raw', es_mode='es88', threads=threads)
    if name == 'xgb_raw':
        return XGBForward(fcols, threads=threads)
    if name == 'cb6_raw':
        return CB6Forward(fcols, threads=threads)
    if name == 'lgb_wd14':
        return LGBMForward(fcols, target_mode='wdtype14d', es_mode='expand4', threads=threads)
    if name == 'lgb_reg3':
        return Regime3LGBMForward(fcols, threads=threads)
    if name == 'lgb_cosw':
        return LGBMForward(fcols, target_mode='raw', es_mode='es88', cos_amp=0.30, threads=threads)
    raise ValueError(f"Unknown model family: {name}")


class FinalEnsembleForecaster:
    """Production forecaster combining locked Phase-3 families + Forward-OOF Lean Quantile Head."""

    def __init__(self, weights=None, feature_cols=None, quantile_cols=None,
                 use_ens_std=True, threads=1):
        self.weights = dict(weights or {
            'lgb_raw': 0.35, 'xgb_raw': 0.25, 'cb6_raw': 0.20, 'lgb_wd14': 0.20,
        })
        total = sum(self.weights.values())
        self.weights = {k: v / total for k, v in self.weights.items() if v > 0}
        self.feature_cols = list(feature_cols or C.FEATURES_F50)
        self.quantile_cols = list(quantile_cols or C.QUANTILE_FEATURES_LEAN)
        self.use_ens_std = use_ens_std
        self.threads = threads

    def fit(self, tr_df, ref_t=None):
        y_tr = tr_df['lmp'].to_numpy(dtype='float64')
        self.models = {}
        oof_parts = {}
        for fam in self.weights:
            m = make_family(fam, self.feature_cols, threads=self.threads).fit_oof_and_refit(tr_df, ref_t=ref_t)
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
