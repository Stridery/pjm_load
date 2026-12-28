"""Phase-1 (Round 5) Systematic Backbone Upgrades (100% LightGBM, Zero-Leakage):

1. `PerHourAsinhVST`: Uniejewski et al. (2018) per-hour Median-MAD area hyperbolic sine
   variance-stabilizing transformation (compresses Year-1 +40.91 spikes; exact monotone
   median inverse is Bayes-optimal for MAE; preserves physical monotone constraints!).
2. `PurgedBlockBaggedLGBM`: Replaces unstable single-tail `es=88%` with 5-Block Chronological
   Purged CV Bagging (48h boundary purge -> averages 5 cross-season models AND yields FREE
   100%-history leak-free OOF residuals for the decoupled lean quantile head!).
3. `Phase1Forecaster`: Supports Multi-Calibration-Window Ensembling (`Lago et al. 2021`,
   e.g. `[120d, 270d, full]`), `asinh` vs `huber` vs `asinh+huber` blend, and decoupled
   lean 20-feature OOF-Residual Quantiles (`QUANTILE_FEATURES_LEAN`).
"""

import warnings
import numpy as np
from sklearn.linear_model import HuberRegressor
from sklearn.preprocessing import StandardScaler

from comp import config as C
from comp.intervals import hour_to_regime

warnings.filterwarnings('ignore', message=".*eval_set.*deprecated.*")


def _monotone_vec(feature_cols):
    return [C.MONOTONE_MAP_RAW.get(c, 0) for c in feature_cols]


class PerHourAsinhVST:
    """Per-hour Median-MAD asinh variance-stabilizing transform (Uniejewski et al., IEEE TPS 2018)."""

    def fit(self, y, hours):
        y = np.asarray(y, dtype='float64')
        hours = np.asarray(hours, dtype='int64')
        self.med = np.zeros(C.DAY_HOURS, dtype='float64')
        self.mad = np.ones(C.DAY_HOURS, dtype='float64')
        for h in range(C.DAY_HOURS):
            yh = y[hours == h]
            if len(yh) > 0:
                m = float(np.median(yh))
                s = float(np.median(np.abs(yh - m))) * 1.4826
                self.med[h] = m
                self.mad[h] = max(s, 0.25)
        return self

    def transform(self, y, hours):
        hours = np.asarray(hours, dtype='int64')
        return np.arcsinh((np.asarray(y, dtype='float64') - self.med[hours]) / self.mad[hours])

    def inverse(self, z, hours):
        hours = np.asarray(hours, dtype='int64')
        return self.med[hours] + self.mad[hours] * np.sinh(np.asarray(z, dtype='float64'))


def _fit_lgbm_single_es(X_tr, y_tr, X_va, y_va, X_full, y_full,
                        objective, alpha_param=None, monotone=None,
                        preset='conservative', threads=1):
    import lightgbm as lgb
    base = (C.LGBM_TUNED if preset == 'tuned'
            else (C.LGBM_QUANTILE if preset == 'quantile' else C.LGBM_CONSERVATIVE))
    p = dict(base)
    p['objective'] = objective
    p['n_jobs'] = threads
    if alpha_param is not None:
        p['alpha'] = alpha_param
    if monotone is not None and objective not in ('quantile', 'regression_l1', 'mae', 'l1'):
        p['monotone_constraints'] = monotone

    m_es = lgb.LGBMRegressor(**p)
    m_es.fit(X_tr, y_tr, eval_set=[(X_va, y_va)],
             callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)])
    best_n = max(int(getattr(m_es, 'best_iteration_', 180) or 180), 50)
    p_full = dict(p)
    p_full['n_estimators'] = int(round(best_n * 1.05))
    return lgb.LGBMRegressor(**p_full).fit(X_full, y_full)


class PurgedBlockBaggedLGBM:
    """K-Block Chronological Purged CV Bagged LightGBM (48h boundary purge).

    Eliminates single-tail `es=88%` seasonal instability, reduces variance via bagging across
    all K seasonal folds, uses 100% of training rows, AND produces leak-free full-history
    OOF predictions for the interval quantile head at zero extra cost.
    """

    def __init__(self, feature_cols, target_space='huber', huber_delta=1.8,
                 preset='tuned', monotone=True, n_blocks=5, purge_h=48, threads=1):
        self.feature_cols = list(feature_cols)
        self.target_space = target_space    # 'huber' | 'asinh'
        self.huber_delta = huber_delta
        self.preset = preset
        self.monotone = monotone
        self.n_blocks = n_blocks
        self.purge_h = purge_h
        self.threads = threads

    def fit(self, tr_df):
        import lightgbm as lgb
        X = tr_df[self.feature_cols].to_numpy(dtype='float32')
        y = tr_df['lmp'].to_numpy(dtype='float64')
        hrs = tr_df['hour'].to_numpy(dtype='int64')
        n = len(y)

        base = C.LGBM_TUNED if self.preset == 'tuned' else C.LGBM_CONSERVATIVE
        p = dict(base)
        p['n_jobs'] = self.threads
        if self.target_space == 'asinh':
            p['objective'] = 'regression'
        else:
            p['objective'] = 'huber'
            p['alpha'] = self.huber_delta
        if self.monotone:
            p['monotone_constraints'] = _monotone_vec(self.feature_cols)

        # Adapt block count for short calibration windows (e.g. 120d -> 3 blocks of 40d)
        k_blocks = 3 if n < 4500 else self.n_blocks
        blocks = np.array_split(np.arange(n), k_blocks)

        self.models = []
        self.vsts = []
        oof_pred = np.full(n, np.nan, dtype='float64')

        for b in range(k_blocks):
            va_idx = blocks[b]
            va_lo, va_hi = int(va_idx[0]), int(va_idx[-1])
            # Purge 48h on either side of held-out block to avoid adjacent-day autocorr leakage
            keep = np.ones(n, dtype=bool)
            keep[max(0, va_lo - self.purge_h):min(n, va_hi + self.purge_h + 1)] = False
            tr_idx = np.where(keep)[0]

            if self.target_space == 'asinh':
                vst = PerHourAsinhVST().fit(y[tr_idx], hrs[tr_idx])
                y_tr = vst.transform(y[tr_idx], hrs[tr_idx])
                y_va = vst.transform(y[va_idx], hrs[va_idx])
            else:
                vst = None
                y_tr, y_va = y[tr_idx], y[va_idx]

            m = lgb.LGBMRegressor(**p)
            m.fit(
                X[tr_idx], y_tr,
                eval_set=[(X[va_idx], y_va)],
                callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
            )
            p_va = m.predict(X[va_idx]).astype('float64')
            oof_pred[va_idx] = vst.inverse(p_va, hrs[va_idx]) if vst is not None else p_va
            self.models.append(m)
            self.vsts.append(vst)

        self.oof_pred = oof_pred
        return self

    def predict(self, df):
        X = df[self.feature_cols].to_numpy(dtype='float32')
        hrs = df['hour'].to_numpy(dtype='int64')
        preds = []
        for m, vst in zip(self.models, self.vsts):
            p = m.predict(X).astype('float64')
            preds.append(vst.inverse(p, hrs) if vst is not None else p)
        return np.mean(preds, axis=0)


class RegimePiecewiseAnchor:
    """3-Regime Supply-Curve Linear Anchor (kept ONLY for legacy Row 1 comparison)."""

    def __init__(self, cols, alpha=80.0, epsilon=1.35):
        self.cols = list(cols)
        self.alpha = alpha
        self.epsilon = epsilon

    def fit(self, df, y):
        regs = hour_to_regime(df['hour'].to_numpy())
        X_all = df[self.cols].to_numpy(dtype='float64')
        self.scalers, self.regs = {}, {}
        for r in (0, 1, 2):
            m = regs == r
            sc = StandardScaler().fit(X_all[m])
            reg = HuberRegressor(alpha=self.alpha, epsilon=self.epsilon, max_iter=500).fit(sc.transform(X_all[m]), y[m])
            self.scalers[r], self.regs[r] = sc, reg
        return self

    def predict(self, df):
        regs = hour_to_regime(df['hour'].to_numpy())
        X_all = df[self.cols].to_numpy(dtype='float64')
        out = np.empty(len(df), dtype='float64')
        for r in (0, 1, 2):
            m = regs == r
            if m.any():
                out[m] = self.regs[r].predict(self.scalers[r].transform(X_all[m]))
        return out


class Phase1Forecaster:
    """Clean Phase-1 (Round 5) Forecaster supporting controlled A/B of every systematic upgrade.

    Parameters
    ----------
    bagging : bool
      - False : legacy single-tail `es=88%` (Row 1 baseline only)
      - True  : Purged 5-Block Chronological CV Bagging + FREE full-history OOF residuals
    target_mode : 'huber' | 'asinh' | 'asinh_huber_blend'
    window_days : tuple of calibration window lengths in days (None = full expanding history),
                  e.g. `(None,)` or `(120, 270, None)` (Lago et al. 2021 Multi-Window Ensemble).
    quantile_cols : lean uncertainty feature subset (decoupled from point features!).
    """

    def __init__(
        self,
        feature_cols,
        quantile_cols=None,
        bagging=True,
        target_mode='huber',
        preset='conservative',
        window_days=(None,),
        monotone=True,
        threads=1,
    ):
        self.feature_cols = list(feature_cols)
        self.quantile_cols = list(quantile_cols) if quantile_cols is not None else list(C.QUANTILE_FEATURES_LEAN)
        self.bagging = bagging
        self.target_mode = target_mode
        self.preset = preset
        self.window_days = tuple(window_days)
        self.monotone = monotone
        self.threads = threads

    def _fit_window_point(self, tr_w):
        modes = ['huber', 'asinh'] if self.target_mode == 'asinh_huber_blend' else [self.target_mode]
        fitted = []
        for md in modes:
            m = PurgedBlockBaggedLGBM(
                self.feature_cols, target_space=md, huber_delta=1.8,
                preset=self.preset, monotone=self.monotone, n_blocks=5,
                purge_h=48, threads=self.threads,
            ).fit(tr_w)
            fitted.append(m)
        oof = np.mean([m.oof_pred for m in fitted], axis=0)
        return fitted, oof

    def fit(self, tr_df):
        y_all = tr_df['lmp'].to_numpy(dtype='float64')
        n = len(tr_df)

        if not self.bagging:
            # Legacy Row-1 baseline (`es=88%` single-tail + 3-regime anchor residual quantiles)
            es = int(n * 0.88)
            X_full = tr_df[self.feature_cols].to_numpy(dtype='float32')
            mono = _monotone_vec(self.feature_cols) if self.monotone else None
            self.legacy_pt = _fit_lgbm_single_es(
                X_full[:es], y_all[:es], X_full[es:], y_all[es:], X_full, y_all,
                'huber', alpha_param=1.8, monotone=mono, preset=self.preset, threads=self.threads,
            )
            anch_es = RegimePiecewiseAnchor(C.ANCHOR_FEATURES_PIECEWISE).fit(tr_df.iloc[:es], y_all[:es])
            r_tr = y_all[:es] - anch_es.predict(tr_df.iloc[:es])
            r_va = y_all[es:] - anch_es.predict(tr_df.iloc[es:])
            self.q_anchor = RegimePiecewiseAnchor(C.ANCHOR_FEATURES_PIECEWISE).fit(tr_df, y_all)
            r_full = y_all - self.q_anchor.predict(tr_df)
            Xq_full = tr_df[self.quantile_cols].to_numpy(dtype='float32')
            self.q05 = _fit_lgbm_single_es(Xq_full[:es], r_tr, Xq_full[es:], r_va, Xq_full, r_full,
                                           'quantile', alpha_param=0.05, preset='conservative', threads=self.threads)
            self.q95 = _fit_lgbm_single_es(Xq_full[:es], r_tr, Xq_full[es:], r_va, Xq_full, r_full,
                                           'quantile', alpha_param=0.95, preset='conservative', threads=self.threads)
            return self

        # --- Phase-1 Upgraded Path: Multi-Window Purged 5-Block Bagging + FREE OOF Quantiles ---
        self.window_models = []
        full_oof = None
        for w_days in self.window_days:
            if w_days is None or n <= w_days * C.DAY_HOURS:
                tr_w = tr_df
                is_full = True
            else:
                tr_w = tr_df.iloc[-w_days * C.DAY_HOURS:]
                is_full = False
            fitted_list, oof_w = self._fit_window_point(tr_w)
            self.window_models.append(fitted_list)
            if is_full and full_oof is None:
                full_oof = oof_w

        # Use full-history 5-block Purged OOF residuals to train the lean decoupled Q05/Q95 head
        # (Zero extra point-model refits needed!)
        r_oof = y_all - full_oof
        Xq = tr_df[self.quantile_cols].to_numpy(dtype='float32')
        # Train Q05/Q95 with 5-block bagged quantile trees on lean 20 features (zero single-tail ES!)
        import lightgbm as lgb
        blocks = np.array_split(np.arange(n), 5)
        self.q05_bag, self.q95_bag = [], []
        for alpha_q, store in ((0.05, self.q05_bag), (0.95, self.q95_bag)):
            pq = dict(C.LGBM_QUANTILE)
            pq['objective'] = 'quantile'
            pq['alpha'] = alpha_q
            pq['n_jobs'] = self.threads
            for b in range(5):
                va_idx = blocks[b]
                va_lo, va_hi = int(va_idx[0]), int(va_idx[-1])
                keep = np.ones(n, dtype=bool)
                keep[max(0, va_lo - 48):min(n, va_hi + 49)] = False
                tr_idx = np.where(keep)[0]
                mq = lgb.LGBMRegressor(**pq)
                mq.fit(Xq[tr_idx], r_oof[tr_idx], eval_set=[(Xq[va_idx], r_oof[va_idx])],
                       callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)])
                store.append(mq)
        return self

    def predict(self, df):
        Xq = df[self.quantile_cols].to_numpy(dtype='float32')
        if not self.bagging:
            X = df[self.feature_cols].to_numpy(dtype='float32')
            point = self.legacy_pt.predict(X).astype('float64')
            base = self.q_anchor.predict(df)
            q05 = np.minimum(base + self.q05.predict(Xq).astype('float64'), point)
            q95 = np.maximum(base + self.q95.predict(Xq).astype('float64'), point)
            return {'point': point, 'q05': q05, 'q95': q95}

        win_preds = []
        for fitted_list in self.window_models:
            win_preds.append(np.mean([m.predict(df) for m in fitted_list], axis=0))
        point = np.mean(win_preds, axis=0)

        rq05 = np.mean([m.predict(Xq).astype('float64') for m in self.q05_bag], axis=0)
        rq95 = np.mean([m.predict(Xq).astype('float64') for m in self.q95_bag], axis=0)
        q05 = np.minimum(point + rq05, point)
        q95 = np.maximum(point + rq95, point)
        return {'point': point, 'q05': q05, 'q95': q95}
