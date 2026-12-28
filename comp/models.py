"""Round-4 High-Performance Competition Models:
  - Per-Hour Local Adaptive Detrended Target (`detrend_ewm7`: y - exog_hr_ewm7d) vs Raw Target
  - Heterogeneous 3-Family Support: LightGBM (conservative & tuned), XGBoost (pseudo-Huber),
    CatBoost (depth=7, RMSE monotone)
  - Optional 3-Regime split & Daily-Level reconciliation
  - Unified Interval Head: 3-Regime Supply-Curve Residual Quantiles OR True OOF Point-Residual Quantiles
"""

import warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor
from sklearn.preprocessing import StandardScaler

from comp import config as C
from comp.intervals import hour_to_regime

warnings.filterwarnings('ignore', message=".*eval_set.*deprecated.*")


def _monotone_vec(feature_cols):
    return [C.MONOTONE_MAP_RAW.get(c, 0) for c in feature_cols]


def _fit_lgbm(X_tr, y_tr, X_va, y_va, X_full, y_full,
              objective, alpha_param=None, monotone=None, threads=1,
              preset='tuned', params_override=None):
    import lightgbm as lgb
    base = C.LGBM_TUNED if preset == 'tuned' else C.LGBM_CONSERVATIVE
    p = dict(base)
    if params_override:
        p.update(params_override)
    p['objective'] = objective
    p['n_jobs'] = threads
    if alpha_param is not None:
        p['alpha'] = alpha_param
    if monotone is not None and objective not in ('quantile', 'regression_l1', 'mae', 'l1'):
        p['monotone_constraints'] = monotone

    m_es = lgb.LGBMRegressor(**p)
    cbs = [lgb.early_stopping(stopping_rounds=60, verbose=False)]
    m_es.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], callbacks=cbs)
    best_n = max(int(getattr(m_es, 'best_iteration_', 200) or 200), 60)
    p_full = dict(p)
    p_full['n_estimators'] = int(round(best_n * 1.05))
    m_full = lgb.LGBMRegressor(**p_full)
    m_full.fit(X_full, y_full)
    return m_full


def _fit_xgb(X_tr, y_tr, X_va, y_va, X_full, y_full,
             huber_slope=1.8, monotone=None, threads=1, params_override=None):
    import xgboost as xgb
    p = dict(C.XGB_TUNED)
    if params_override:
        p.update(params_override)
    p['objective'] = 'reg:pseudohubererror'
    p['huber_slope'] = huber_slope
    p['n_jobs'] = threads
    p['early_stopping_rounds'] = 60
    if monotone is not None:
        p['monotone_constraints'] = tuple(monotone)

    m_es = xgb.XGBRegressor(**p)
    m_es.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    best_n = max(int(getattr(m_es, 'best_iteration', 200) or 200) + 1, 60)

    p_full = {k: v for k, v in p.items() if k != 'early_stopping_rounds'}
    p_full['n_estimators'] = int(round(best_n * 1.05))
    m_full = xgb.XGBRegressor(**p_full)
    m_full.fit(X_full, y_full, verbose=False)
    return m_full


def _fit_catboost(X_tr, y_tr, X_va, y_va, X_full, y_full,
                  monotone=None, threads=1, params_override=None):
    from catboost import CatBoostRegressor, Pool
    p = dict(C.CATBOOST_D7)
    if params_override:
        p.update(params_override)
    p['loss_function'] = 'RMSE'
    p['thread_count'] = threads
    if monotone is not None:
        p['monotone_constraints'] = monotone

    m_es = CatBoostRegressor(**p)
    m_es.fit(Pool(X_tr, y_tr), eval_set=Pool(X_va, y_va), early_stopping_rounds=60, verbose=False)
    best_n = max(int(m_es.get_best_iteration() or 200) + 1, 60)

    p_full = dict(p)
    p_full['iterations'] = int(round(best_n * 1.05))
    m_full = CatBoostRegressor(**p_full)
    m_full.fit(Pool(X_full, y_full), verbose=False)
    return m_full


class RegimePiecewiseAnchor:
    """3-Regime Supply-Curve Linear Anchor (Overnight / Daytime Solar / Evening Peak)."""

    def __init__(self, cols, alpha=80.0, epsilon=1.35):
        self.cols = list(cols)
        self.alpha = alpha
        self.epsilon = epsilon

    def fit(self, df, y):
        regs = hour_to_regime(df['hour'].to_numpy())
        X_all = df[self.cols].to_numpy(dtype='float64')
        self.scalers = {}
        self.regs = {}
        for r in (0, 1, 2):
            m = regs == r
            sc = StandardScaler().fit(X_all[m])
            reg = HuberRegressor(alpha=self.alpha, epsilon=self.epsilon, max_iter=500)
            reg.fit(sc.transform(X_all[m]), y[m])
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

    def __init__(self, daily_cols, threads=1):
        self.daily_cols = list(daily_cols)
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

        self.scaler = StandardScaler().fit(X)
        self.huber = HuberRegressor(alpha=30.0, epsilon=1.35, max_iter=500).fit(
            self.scaler.transform(X), y
        )
        self.lgbm = lgb.LGBMRegressor(
            objective='huber', alpha=1.2, n_estimators=180, learning_rate=0.03,
            max_depth=3, num_leaves=7, min_child_samples=20,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
            reg_alpha=0.5, reg_lambda=10.0, random_state=C.SEED,
            verbosity=-1, n_jobs=self.threads,
        ).fit(X.astype('float32'), y)
        return self

    def predict_hourly(self, df):
        d_df = self._agg_days(df)
        X = d_df[self.daily_cols].to_numpy(dtype='float64')
        p_hub = self.huber.predict(self.scaler.transform(X))
        p_lgb = self.lgbm.predict(X.astype('float32'))
        day_pred = pd.Series(0.5 * p_hub + 0.5 * p_lgb, index=d_df['day_idx'].to_numpy(dtype='int64'))
        return day_pred.reindex(df['day_idx'].to_numpy(dtype='int64')).to_numpy(dtype='float64')


class _Head:
    """One model head: (family in {'lgbm','xgb','catboost'}, target_mode in {'raw','detrend_ewm7'})."""

    def __init__(self, feature_cols, family='lgbm', target_mode='detrend_ewm7',
                 preset='tuned', regime_split=False, huber_delta=1.8, monotone=True, threads=1):
        self.feature_cols = list(feature_cols)
        self.family = family
        self.target_mode = target_mode
        self.preset = preset
        self.regime_split = regime_split
        self.huber_delta = huber_delta
        self.monotone = monotone
        self.threads = threads

    def _offset(self, df):
        if self.target_mode == 'detrend_ewm7':
            return df['exog_hr_ewm7d'].to_numpy(dtype='float64')
        return np.zeros(len(df), dtype='float64')

    def _fit_one(self, X_tr, y_tr, X_va, y_va, X_full, y_full, mono, params_override=None):
        if self.family == 'lgbm':
            return _fit_lgbm(X_tr, y_tr, X_va, y_va, X_full, y_full,
                             'huber', alpha_param=self.huber_delta, monotone=mono,
                             threads=self.threads, preset=self.preset,
                             params_override=params_override)
        if self.family == 'xgb':
            return _fit_xgb(X_tr, y_tr, X_va, y_va, X_full, y_full,
                            huber_slope=self.huber_delta, monotone=mono,
                            threads=self.threads, params_override=params_override)
        if self.family == 'catboost':
            return _fit_catboost(X_tr, y_tr, X_va, y_va, X_full, y_full,
                                 monotone=mono, threads=self.threads,
                                 params_override=params_override)
        raise ValueError(f"Unknown family: {self.family}")

    def fit(self, tr_df):
        X_all = tr_df[self.feature_cols].to_numpy(dtype='float32')
        y_all = tr_df['lmp'].to_numpy(dtype='float64') - self._offset(tr_df)
        mono = _monotone_vec(self.feature_cols) if self.monotone else None

        if not self.regime_split:
            es = int(len(tr_df) * 0.88)
            self.models = {
                'all': self._fit_one(X_all[:es], y_all[:es], X_all[es:], y_all[es:],
                                     X_all, y_all, mono)
            }
        else:
            regs = hour_to_regime(tr_df['hour'].to_numpy())
            reg_ov = {'max_depth': 5, 'num_leaves': 20, 'min_child_samples': 20} if self.family == 'lgbm' else None
            self.models = {}
            for r in (0, 1, 2):
                m = regs == r
                Xr, yr = X_all[m], y_all[m]
                es = int(len(yr) * 0.88)
                self.models[r] = self._fit_one(Xr[:es], yr[:es], Xr[es:], yr[es:],
                                               Xr, yr, mono, params_override=reg_ov)
        return self

    def predict(self, df):
        X = df[self.feature_cols].to_numpy(dtype='float32')
        if not self.regime_split:
            pred = self.models['all'].predict(X).astype('float64')
        else:
            regs = hour_to_regime(df['hour'].to_numpy())
            pred = np.empty(len(df), dtype='float64')
            for r in (0, 1, 2):
                m = regs == r
                if m.any():
                    pred[m] = self.models[r].predict(X[m]).astype('float64')
        return pred + self._offset(df)


class EnsembleForecaster:
    """Flexible Round-4 Forecaster supporting single models OR weighted heterogeneous ensembles.

    `head_specs`: list of `(weight, dict_of_Head_kwargs)` tuples.
    """

    def __init__(
        self,
        feature_cols,
        head_specs,
        reconcile_weight=0.0,
        interval_mode='regime_resid_q',   # 'regime_resid_q' | 'oof_point_resid_q'
        threads=1,
    ):
        self.feature_cols = list(feature_cols)
        self.head_specs = list(head_specs)
        self.reconcile_weight = reconcile_weight
        self.interval_mode = interval_mode
        self.threads = threads

    def _fit_point_component(self, tr_df, fast_surrogate=False):
        specs = self.head_specs
        if fast_surrogate and len(specs) > 1:
            # Fast LGBM-only surrogate inside internal OOF blocks to keep runtime lean
            lgb_specs = [(w, s) for w, s in specs if s.get('family', 'lgbm') == 'lgbm']
            if lgb_specs:
                tot = sum(w for w, _ in lgb_specs)
                specs = [(w / tot, s) for w, s in lgb_specs]

        tot_w = sum(w for w, _ in specs)
        heads = []
        for w, sp in specs:
            h = _Head(self.feature_cols, threads=self.threads, **sp).fit(tr_df)
            heads.append((w / tot_w, h))

        daily_model = None
        if self.reconcile_weight > 0.0:
            daily_model = DailyLevelModel(C.DAILY_LEVEL_FEATURES, threads=self.threads).fit(tr_df)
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
        n = len(tr_df)
        es = int(n * 0.88)

        # 1. Fit Point Ensemble on full tr_df
        self.pt_comp = self._fit_point_component(tr_df, fast_surrogate=False)

        # 2. Fit Residual Quantile Interval Head (Q05 / Q95)
        if self.interval_mode == 'regime_resid_q':
            anch_es = RegimePiecewiseAnchor(C.ANCHOR_FEATURES_PIECEWISE).fit(tr_df.iloc[:es], y_all[:es])
            r_tr = y_all[:es] - anch_es.predict(tr_df.iloc[:es])
            r_va = y_all[es:] - anch_es.predict(tr_df.iloc[es:])

            self.q_anchor = RegimePiecewiseAnchor(C.ANCHOR_FEATURES_PIECEWISE).fit(tr_df, y_all)
            r_full = y_all - self.q_anchor.predict(tr_df)
            X_q_tr, X_q_va, X_q_full = X_full[:es], X_full[es:], X_full

        elif self.interval_mode == 'oof_point_resid_q':
            self.q_anchor = None
            blocks = np.array_split(np.arange(n), 4)
            oof_idx, oof_res = [], []
            for b in range(1, 4):
                tr_b = np.concatenate(blocks[:b])
                va_b = blocks[b]
                comp_b = self._fit_point_component(tr_df.iloc[tr_b], fast_surrogate=True)
                p_b = self._predict_point_component(comp_b, tr_df.iloc[va_b])
                oof_idx.append(va_b)
                oof_res.append(y_all[va_b] - p_b)
            oof_idx = np.concatenate(oof_idx)
            r_full = np.concatenate(oof_res)
            X_q_full = X_full[oof_idx]
            q_es = int(len(r_full) * 0.85)
            X_q_tr, X_q_va = X_q_full[:q_es], X_q_full[q_es:]
            r_tr, r_va = r_full[:q_es], r_full[q_es:]
        else:
            raise ValueError(f"Unknown interval_mode: {self.interval_mode}")

        self.q05_model = _fit_lgbm(
            X_q_tr, r_tr, X_q_va, r_va, X_q_full, r_full,
            'quantile', alpha_param=0.05, monotone=None, threads=self.threads, preset='conservative',
        )
        self.q95_model = _fit_lgbm(
            X_q_tr, r_tr, X_q_va, r_va, X_q_full, r_full,
            'quantile', alpha_param=0.95, monotone=None, threads=self.threads, preset='conservative',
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
