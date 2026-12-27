"""Round-3 Streamlined Competition Models (100% LightGBM + Physics Anchors).

Clean, fast, physically grounded architectures designed for CAISO / PG&E real-time 2027:
  - Exponential Recency Decay sample weights (`recency_half_life_days`) to adapt smoothly
    to multi-year CAISO BESS storage expansion while retaining full annual seasonality.
  - `target_mode`:
      * 'raw'       : direct monotone LightGBM on LMP
      * 'delta7d'   : Supply-Curve First-Order Taylor Delta target `lmp - lmp_7d_same_hr_mean`
                      (zero-parameter live regime anchor; extrapolates cleanly to unseen 2027
                      fuel prices and BESS capacity!)
      * 'hybrid'    : 50/50 blend of 'raw' + 'delta7d' heads
  - `regime_split`:
      * False       : single pooled hourly LightGBM
      * True        : 3 separate LightGBMs for Overnight / Daytime Solar / Evening Peak
  - `reconcile_weight`: optional daily-mean alignment toward a dedicated 1-row/day level model.
  - `interval_mode`:
      * 'regime_resid_q'    : Q05/Q95 on residuals of 3-Regime Supply-Curve Anchor
      * 'oof_point_resid_q' : Q05/Q95 directly on 3-block chronological OOF errors of Point Head
"""

import warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor
from sklearn.preprocessing import StandardScaler

from comp import config as C
from comp.intervals import hour_to_regime

warnings.filterwarnings('ignore', message=".*eval_set.*deprecated.*")


def recency_weights(tr_df, half_life_days=None):
    """Exponential recency weights: w(t) = 0.5 ** ((t_max - t) / (24 * half_life_days))."""
    if half_life_days is None or half_life_days <= 0:
        return None
    t = tr_df['t'].to_numpy(dtype='float64')
    age_days = (t.max() - t) / float(C.DAY_HOURS)
    w = np.power(0.5, age_days / float(half_life_days))
    return w / np.mean(w)


def _monotone_vec(feature_cols, target_mode):
    cmap = C.MONOTONE_MAP_DELTA7D if target_mode == 'delta7d' else C.MONOTONE_MAP_RAW
    return [cmap.get(c, 0) for c in feature_cols]


def _fit_lgbm(X_tr, y_tr, X_va, y_va, w_tr, w_va, X_full, y_full, w_full,
              objective, alpha_param=None, monotone=None, threads=1,
              params_override=None):
    import lightgbm as lgb
    p = dict(C.LGBM_BASE_PARAMS)
    if params_override:
        p.update(params_override)
    p['objective'] = objective
    p['n_jobs'] = threads
    if alpha_param is not None:
        p['alpha'] = alpha_param
    if monotone is not None and objective not in ('quantile', 'regression_l1', 'mae', 'l1'):
        p['monotone_constraints'] = monotone

    m_es = lgb.LGBMRegressor(**p)
    cbs = [lgb.early_stopping(stopping_rounds=50, verbose=False)]
    m_es.fit(
        X_tr, y_tr,
        sample_weight=w_tr,
        eval_set=[(X_va, y_va)],
        eval_sample_weight=[w_va] if w_va is not None else None,
        callbacks=cbs,
    )
    best_n = max(int(getattr(m_es, 'best_iteration_', 150) or 150), 50)
    p_full = dict(p)
    p_full['n_estimators'] = int(round(best_n * 1.05))
    m_full = lgb.LGBMRegressor(**p_full)
    m_full.fit(X_full, y_full, sample_weight=w_full)
    return m_full


class RegimePiecewiseAnchor:
    """3-Regime Supply-Curve Linear Anchor (Overnight / Daytime Solar / Evening Peak)."""

    def __init__(self, cols, alpha=80.0, epsilon=1.35):
        self.cols = list(cols)
        self.alpha = alpha
        self.epsilon = epsilon

    def fit(self, df, y, sample_weight=None):
        regs = hour_to_regime(df['hour'].to_numpy())
        X_all = df[self.cols].to_numpy(dtype='float64')
        self.scalers = {}
        self.regs = {}
        for r in (0, 1, 2):
            m = regs == r
            sc = StandardScaler().fit(X_all[m])
            reg = HuberRegressor(alpha=self.alpha, epsilon=self.epsilon, max_iter=500)
            sw = None if sample_weight is None else sample_weight[m]
            reg.fit(sc.transform(X_all[m]), y[m], sample_weight=sw)
            self.scalers[r] = sc
            self.regs[r] = reg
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


class DailyLevelModel:
    """Dedicated 1-row/day level predictor targeting daily mean LMP (Huber + shallow LGBM)."""

    def __init__(self, daily_cols, half_life_days=None, threads=1):
        self.daily_cols = list(daily_cols)
        self.half_life_days = half_life_days
        self.threads = threads

    def _agg_days(self, df):
        return df.groupby('day_idx', sort=True).first().reset_index()

    def fit(self, tr_df):
        import lightgbm as lgb
        d_df = self._agg_days(tr_df)
        valid = d_df[self.daily_cols].notna().all(axis=1) & d_df['d_lmp_curr_mean'].notna()
        d_df = d_df.loc[valid]
        X = d_df[self.daily_cols].to_numpy(dtype='float64')
        y = d_df['d_lmp_curr_mean'].to_numpy(dtype='float64')
        w = recency_weights(d_df, self.half_life_days)

        self.scaler = StandardScaler().fit(X)
        self.huber = HuberRegressor(alpha=30.0, epsilon=1.35, max_iter=500).fit(
            self.scaler.transform(X), y, sample_weight=w
        )
        self.lgbm = lgb.LGBMRegressor(
            objective='huber', alpha=1.2, n_estimators=160, learning_rate=0.03,
            max_depth=3, num_leaves=7, min_child_samples=20,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
            reg_alpha=0.5, reg_lambda=10.0, random_state=C.SEED,
            verbosity=-1, n_jobs=self.threads,
        ).fit(X.astype('float32'), y, sample_weight=w)
        return self

    def predict_hourly(self, df):
        d_df = self._agg_days(df)
        X = d_df[self.daily_cols].to_numpy(dtype='float64')
        p_hub = self.huber.predict(self.scaler.transform(X))
        p_lgb = self.lgbm.predict(X.astype('float32'))
        day_pred = pd.Series(0.5 * p_hub + 0.5 * p_lgb, index=d_df['day_idx'].to_numpy(dtype='int64'))
        return day_pred.reindex(df['day_idx'].to_numpy(dtype='int64')).to_numpy(dtype='float64')


class _SingleTargetHead:
    """Fits either 1 pooled LightGBM or 3 regime-specific LightGBMs on raw or delta7d target."""

    def __init__(self, feature_cols, target_mode='raw', regime_split=False,
                 huber_delta=1.8, monotone=True, half_life_days=None, threads=1):
        self.feature_cols = list(feature_cols)
        self.target_mode = target_mode
        self.regime_split = regime_split
        self.huber_delta = huber_delta
        self.monotone = monotone
        self.half_life_days = half_life_days
        self.threads = threads

    def _target(self, df):
        y = df['lmp'].to_numpy(dtype='float64')
        if self.target_mode == 'delta7d':
            return y - df['lmp_7d_same_hr_mean'].to_numpy(dtype='float64')
        return y

    def _restore(self, pred, df):
        if self.target_mode == 'delta7d':
            return pred + df['lmp_7d_same_hr_mean'].to_numpy(dtype='float64')
        return pred

    def fit(self, tr_df):
        X_all = tr_df[self.feature_cols].to_numpy(dtype='float32')
        y_all = self._target(tr_df)
        w_all = recency_weights(tr_df, self.half_life_days)
        mono = _monotone_vec(self.feature_cols, self.target_mode) if self.monotone else None

        if not self.regime_split:
            es = int(len(tr_df) * 0.88)
            w_tr = None if w_all is None else w_all[:es]
            w_va = None if w_all is None else w_all[es:]
            self.models = {
                'all': _fit_lgbm(
                    X_all[:es], y_all[:es], X_all[es:], y_all[es:], w_tr, w_va,
                    X_all, y_all, w_all, 'huber', alpha_param=self.huber_delta,
                    monotone=mono, threads=self.threads,
                )
            }
        else:
            regs = hour_to_regime(tr_df['hour'].to_numpy())
            # Slightly leaner trees per regime (~5k rows each)
            reg_ov = {'max_depth': 4, 'num_leaves': 14, 'min_child_samples': 30}
            self.models = {}
            for r in (0, 1, 2):
                m = regs == r
                Xr, yr = X_all[m], y_all[m]
                wr = None if w_all is None else w_all[m]
                es = int(len(yr) * 0.88)
                w_tr = None if wr is None else wr[:es]
                w_va = None if wr is None else wr[es:]
                self.models[r] = _fit_lgbm(
                    Xr[:es], yr[:es], Xr[es:], yr[es:], w_tr, w_va,
                    Xr, yr, wr, 'huber', alpha_param=self.huber_delta,
                    monotone=mono, threads=self.threads, params_override=reg_ov,
                )
        return self

    def predict(self, df):
        X = df[self.feature_cols].to_numpy(dtype='float32')
        if not self.regime_split:
            raw = self.models['all'].predict(X).astype('float64')
        else:
            regs = hour_to_regime(df['hour'].to_numpy())
            raw = np.empty(len(df), dtype='float64')
            for r in (0, 1, 2):
                m = regs == r
                if m.any():
                    raw[m] = self.models[r].predict(X[m]).astype('float64')
        return self._restore(raw, df)


class CAISOForecaster:
    """Streamlined Round-3 Forecaster: Point Head + Residual Quantile Interval Head."""

    def __init__(
        self,
        feature_cols,
        target_mode='delta7d',          # 'raw' | 'delta7d' | 'hybrid'
        hybrid_delta_weight=0.5,
        regime_split=False,
        huber_delta=1.8,
        monotone=True,
        half_life_days=None,
        reconcile_weight=0.0,
        interval_mode='regime_resid_q', # 'regime_resid_q' | 'oof_point_resid_q'
        threads=1,
    ):
        self.feature_cols = list(feature_cols)
        self.target_mode = target_mode
        self.hybrid_delta_weight = hybrid_delta_weight
        self.regime_split = regime_split
        self.huber_delta = huber_delta
        self.monotone = monotone
        self.half_life_days = half_life_days
        self.reconcile_weight = reconcile_weight
        self.interval_mode = interval_mode
        self.threads = threads

    def _fit_point_component(self, tr_df):
        heads = []
        if self.target_mode in ('raw', 'hybrid'):
            w = (1.0 - self.hybrid_delta_weight) if self.target_mode == 'hybrid' else 1.0
            heads.append((w, _SingleTargetHead(
                self.feature_cols, target_mode='raw', regime_split=self.regime_split,
                huber_delta=self.huber_delta, monotone=self.monotone,
                half_life_days=self.half_life_days, threads=self.threads,
            ).fit(tr_df)))
        if self.target_mode in ('delta7d', 'hybrid'):
            w = self.hybrid_delta_weight if self.target_mode == 'hybrid' else 1.0
            heads.append((w, _SingleTargetHead(
                self.feature_cols, target_mode='delta7d', regime_split=self.regime_split,
                huber_delta=self.huber_delta, monotone=self.monotone,
                half_life_days=self.half_life_days, threads=self.threads,
            ).fit(tr_df)))

        daily_model = None
        if self.reconcile_weight > 0.0:
            daily_model = DailyLevelModel(
                C.DAILY_LEVEL_FEATURES, half_life_days=self.half_life_days, threads=self.threads
            ).fit(tr_df)
        return {'heads': heads, 'daily_model': daily_model}

    def _predict_point_component(self, comp, df):
        pt = sum(w * h.predict(df) for w, h in comp['heads'])
        if comp['daily_model'] is not None and self.reconcile_weight > 0.0:
            lvl = comp['daily_model'].predict_hourly(df)
            day_ids = df['day_idx'].to_numpy(dtype='int64')
            out = pt.copy()
            for did in np.unique(day_ids):
                m = day_ids == did
                out[m] += self.reconcile_weight * (np.mean(lvl[m]) - np.mean(pt[m]))
            return out
        return pt

    def fit(self, tr_df):
        y_all = tr_df['lmp'].to_numpy(dtype='float64')
        X_full = tr_df[self.feature_cols].to_numpy(dtype='float32')
        w_all = recency_weights(tr_df, self.half_life_days)
        n = len(tr_df)
        es = int(n * 0.88)

        # 1. Fit Point Head on full tr_df
        self.pt_comp = self._fit_point_component(tr_df)

        # 2. Fit Residual Quantile Interval Head (Q05 / Q95)
        if self.interval_mode == 'regime_resid_q':
            w_tr = None if w_all is None else w_all[:es]
            w_va = None if w_all is None else w_all[es:]
            anch_es = RegimePiecewiseAnchor(C.ANCHOR_FEATURES_PIECEWISE).fit(
                tr_df.iloc[:es], y_all[:es], sample_weight=w_tr
            )
            r_tr = y_all[:es] - anch_es.predict(tr_df.iloc[:es])
            r_va = y_all[es:] - anch_es.predict(tr_df.iloc[es:])

            self.q_anchor = RegimePiecewiseAnchor(C.ANCHOR_FEATURES_PIECEWISE).fit(
                tr_df, y_all, sample_weight=w_all
            )
            r_full = y_all - self.q_anchor.predict(tr_df)
            X_q_tr, X_q_va, X_q_full = X_full[:es], X_full[es:], X_full
            wq_tr, wq_va, wq_full = w_tr, w_va, w_all

        elif self.interval_mode == 'oof_point_resid_q':
            self.q_anchor = None
            blocks = np.array_split(np.arange(n), 4)
            oof_idx, oof_res = [], []
            for b in range(1, 4):
                tr_b_idx = np.concatenate(blocks[:b])
                va_b_idx = blocks[b]
                comp_b = self._fit_point_component(tr_df.iloc[tr_b_idx])
                p_b = self._predict_point_component(comp_b, tr_df.iloc[va_b_idx])
                oof_idx.append(va_b_idx)
                oof_res.append(y_all[va_b_idx] - p_b)

            oof_idx = np.concatenate(oof_idx)
            r_full = np.concatenate(oof_res)
            X_q_full = X_full[oof_idx]
            wq_full = None if w_all is None else w_all[oof_idx]
            q_es = int(len(r_full) * 0.85)
            X_q_tr, X_q_va = X_q_full[:q_es], X_q_full[q_es:]
            r_tr, r_va = r_full[:q_es], r_full[q_es:]
            wq_tr = None if wq_full is None else wq_full[:q_es]
            wq_va = None if wq_full is None else wq_full[q_es:]
        else:
            raise ValueError(f"Unknown interval_mode: {self.interval_mode}")

        self.q05_model = _fit_lgbm(
            X_q_tr, r_tr, X_q_va, r_va, wq_tr, wq_va, X_q_full, r_full, wq_full,
            'quantile', alpha_param=0.05, monotone=None, threads=self.threads,
        )
        self.q95_model = _fit_lgbm(
            X_q_tr, r_tr, X_q_va, r_va, wq_tr, wq_va, X_q_full, r_full, wq_full,
            'quantile', alpha_param=0.95, monotone=None, threads=self.threads,
        )
        return self

    def predict(self, df):
        X = df[self.feature_cols].to_numpy(dtype='float32')
        point = self._predict_point_component(self.pt_comp, df)
        rq05 = self.q05_model.predict(X).astype('float64')
        rq95 = self.q95_model.predict(X).astype('float64')

        if self.interval_mode == 'regime_resid_q':
            base = self.q_anchor.predict(df)
            q05 = np.minimum(base + rq05, point)
            q95 = np.maximum(base + rq95, point)
        else:
            q05 = np.minimum(point + rq05, point)
            q95 = np.maximum(point + rq95, point)
        return {'point': point, 'q05': q05, 'q95': q95}
