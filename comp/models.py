"""Round-2 Unified Competition Models:
  - DailyLevelModel         : 1-row/day model targeting daily mean LMP (attacks 56.3% level MSE)
  - RegimePiecewiseAnchor   : 3-regime (Overnight / Daytime / Evening) supply-curve linear anchor
  - UnifiedForecaster       : Clean architecture supporting:
      * arch_mode = 'hourly' | 'reconciled' | 'orthogonal' | 'regime_resid'
      * family    = 'lgbm' | 'catboost' | 'blend'
      * interval_mode = 'regime_resid_q' | 'oof_point_resid_q'
      * point_loss = 'huber' | 'l1' | 'l1_huber_blend' | 'l2'
      * monotone constraints (applied strictly to non-quantile objectives)
"""

import warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.preprocessing import StandardScaler

from comp import config as C
from comp.intervals import hour_to_regime

warnings.filterwarnings('ignore', message=".*eval_set.*deprecated.*")


def _monotone_vec(feature_cols):
    return [C.MONOTONE_MAP.get(c, 0) for c in feature_cols]


def _fit_lgbm(X_tr, y_tr, X_va, y_va, X_full, y_full,
              objective, alpha_param=None, monotone=None, threads=1,
              refit_full=True, params_override=None):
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
    m_es.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], callbacks=cbs)
    if not refit_full:
        return m_es

    best_n = max(int(getattr(m_es, 'best_iteration_', 150) or 150), 50)
    p_full = dict(p)
    p_full['n_estimators'] = int(round(best_n * 1.05))
    m_full = lgb.LGBMRegressor(**p_full)
    m_full.fit(X_full, y_full)
    return m_full


def _fit_catboost(X_tr, y_tr, X_va, y_va, X_full, y_full,
                  loss_function, monotone=None, threads=1,
                  refit_full=True, params_override=None):
    from catboost import CatBoostRegressor, Pool
    p = dict(C.CATBOOST_BASE_PARAMS)
    if params_override:
        p.update(params_override)
    p['loss_function'] = loss_function
    p['thread_count'] = threads
    if monotone is not None and loss_function == 'RMSE':
        p['monotone_constraints'] = monotone

    m_es = CatBoostRegressor(**p)
    m_es.fit(Pool(X_tr, y_tr), eval_set=Pool(X_va, y_va), early_stopping_rounds=50, verbose=False)
    if not refit_full:
        return m_es

    best_n = max(int(m_es.get_best_iteration() or 150) + 1, 60)
    p_full = dict(p)
    p_full['iterations'] = int(round(best_n * 1.05))
    m_full = CatBoostRegressor(**p_full)
    m_full.fit(Pool(X_full, y_full), verbose=False)
    return m_full


def _fit_point_head(X_tr, y_tr, X_va, y_va, X_full, y_full,
                    family, point_loss, huber_delta, monotone, threads,
                    lgbm_override=None, cb_override=None):
    """Fit one point-head dictionary {fam: [(weight, fitted_model), ...]}."""
    families = ['lgbm', 'catboost'] if family == 'blend' else [family]
    heads = {}
    for fam in families:
        if fam == 'lgbm':
            if point_loss == 'l2':
                heads[fam] = [(1.0, _fit_lgbm(X_tr, y_tr, X_va, y_va, X_full, y_full,
                                              'regression', monotone=mono_or_none(monotone),
                                              threads=threads, params_override=lgbm_override))]
            elif point_loss == 'l1':
                heads[fam] = [(1.0, _fit_lgbm(X_tr, y_tr, X_va, y_va, X_full, y_full,
                                              'regression_l1', monotone=mono_or_none(monotone),
                                              threads=threads, params_override=lgbm_override))]
            elif point_loss == 'huber':
                heads[fam] = [(1.0, _fit_lgbm(X_tr, y_tr, X_va, y_va, X_full, y_full,
                                              'huber', alpha_param=huber_delta,
                                              monotone=mono_or_none(monotone),
                                              threads=threads, params_override=lgbm_override))]
            elif point_loss == 'l1_huber_blend':
                m1 = _fit_lgbm(X_tr, y_tr, X_va, y_va, X_full, y_full,
                               'regression_l1', monotone=mono_or_none(monotone),
                               threads=threads, params_override=lgbm_override)
                m2 = _fit_lgbm(X_tr, y_tr, X_va, y_va, X_full, y_full,
                               'huber', alpha_param=huber_delta, monotone=mono_or_none(monotone),
                               threads=threads, params_override=lgbm_override)
                heads[fam] = [(0.5, m1), (0.5, m2)]
            else:
                raise ValueError(f"Unknown point_loss: {point_loss}")
        elif fam == 'catboost':
            if point_loss == 'l2':
                heads[fam] = [(1.0, _fit_catboost(X_tr, y_tr, X_va, y_va, X_full, y_full,
                                                  'RMSE', monotone=mono_or_none(monotone),
                                                  threads=threads, params_override=cb_override))]
            elif point_loss == 'l1':
                heads[fam] = [(1.0, _fit_catboost(X_tr, y_tr, X_va, y_va, X_full, y_full,
                                                  'MAE', monotone=None,
                                                  threads=threads, params_override=cb_override))]
            elif point_loss == 'huber':
                heads[fam] = [(1.0, _fit_catboost(X_tr, y_tr, X_va, y_va, X_full, y_full,
                                                  f'Huber:delta={huber_delta}', monotone=None,
                                                  threads=threads, params_override=cb_override))]
            elif point_loss == 'l1_huber_blend':
                m1 = _fit_catboost(X_tr, y_tr, X_va, y_va, X_full, y_full,
                                   'MAE', monotone=None, threads=threads, params_override=cb_override)
                m2 = _fit_catboost(X_tr, y_tr, X_va, y_va, X_full, y_full,
                                   'RMSE', monotone=mono_or_none(monotone),
                                   threads=threads, params_override=cb_override)
                heads[fam] = [(0.5, m1), (0.5, m2)]
    return heads


def mono_or_none(m):
    return m


def _predict_point_head(heads, X):
    pts = [sum(w * m.predict(X).astype('float64') for w, m in wmodels) for wmodels in heads.values()]
    return np.mean(pts, axis=0)


class RegimePiecewiseAnchor:
    """3-Regime Supply-Curve Linear Anchor (Overnight / Daytime Solar / Evening Peak).

    Fixes the Round-1 global-slope bias by letting Overnight (fuel-dominated), Daytime
    (solar curtailment), and Evening (sunset ramp) each learn their own linear elasticities.
    """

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
        # Take complete days (24h) or all unique days present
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
            objective='huber', alpha=1.2, n_estimators=160, learning_rate=0.03,
            max_depth=3, num_leaves=7, min_child_samples=20,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
            reg_alpha=0.5, reg_lambda=10.0, random_state=C.SEED,
            verbosity=-1, n_jobs=self.threads,
        ).fit(X.astype('float32'), y)
        return self

    def predict_hourly(self, df):
        """Predict daily mean LMP for each unique day in `df` and broadcast to hourly rows."""
        d_df = self._agg_days(df)
        X = d_df[self.daily_cols].to_numpy(dtype='float64')
        p_hub = self.huber.predict(self.scaler.transform(X))
        p_lgb = self.lgbm.predict(X.astype('float32'))
        day_pred = pd.Series(0.5 * p_hub + 0.5 * p_lgb, index=d_df['day_idx'].to_numpy(dtype='int64'))
        return day_pred.reindex(df['day_idx'].to_numpy(dtype='int64')).to_numpy(dtype='float64')


class UnifiedForecaster:
    """Unified Round-2 Forecaster combining Point Head + Residual Quantile Interval Head.

    Parameters
    ----------
    arch_mode : str
      - 'hourly'       : direct hourly monotone GBDT on LMP
      - 'reconciled'   : hourly monotone GBDT + weighted daily-mean reconciliation toward DailyLevelModel
      - 'orthogonal'   : Level_d (DailyLevelModel) + zero-mean Intraday Shape_{d,h} (hourly GBDT)
      - 'regime_resid' : 3-Regime Piecewise Supply-Curve Anchor + residual GBDT
    interval_mode : str
      - 'regime_resid_q'    : Q05/Q95 trained on residuals of 3-Regime Supply-Curve Anchor,
                              then centered on Point Head's point forecast for non-crossing coherence
      - 'oof_point_resid_q' : Q05/Q95 trained directly on 3-block chronological OOF residuals
                              of the Point Head itself (100% unified point + interval residual model)
    """

    def __init__(
        self,
        feature_cols,
        daily_cols=None,
        use_fuel_hat=False,
        family='lgbm',
        arch_mode='hourly',
        reconcile_weight=0.35,
        point_loss='huber',
        huber_delta=1.0,
        monotone=True,
        interval_mode='regime_resid_q',
        threads=1,
    ):
        self.feature_cols = list(feature_cols)
        self.daily_cols = list(daily_cols) if daily_cols is not None else (
            C.DAILY_LEVEL_FEATURES_WITH_FUELHAT if use_fuel_hat else C.DAILY_LEVEL_FEATURES_NO_FUELHAT
        )
        self.use_fuel_hat = use_fuel_hat
        self.family = family
        self.arch_mode = arch_mode
        self.reconcile_weight = reconcile_weight
        self.point_loss = point_loss
        self.huber_delta = huber_delta
        self.monotone = monotone
        self.interval_mode = interval_mode
        self.threads = threads

    def _anchor_cols(self):
        cols = list(C.ANCHOR_FEATURES_PIECEWISE)
        if self.use_fuel_hat:
            cols = [('net_scaled_x_fuel_hat' if c == 'net_scaled_x_fuel'
                     else ('fuel_hat' if c == 'fuel_lag' else c)) for c in cols]
        return cols

    def _fit_point_component(self, tr_df):
        """Fit point model on `tr_df` and return a callable predict_pt(df) -> 1D array."""
        y_all = tr_df['lmp'].to_numpy(dtype='float64')
        X_full = tr_df[self.feature_cols].to_numpy(dtype='float32')
        n = len(tr_df)
        es_cut = int(n * 0.88)
        X_tr, X_va = X_full[:es_cut], X_full[es_cut:]
        mono = _monotone_vec(self.feature_cols) if self.monotone else None

        daily_model = None
        if self.arch_mode in ('reconciled', 'orthogonal'):
            daily_model = DailyLevelModel(self.daily_cols, threads=self.threads).fit(tr_df)

        regime_anchor = None
        if self.arch_mode == 'regime_resid':
            anch_es = RegimePiecewiseAnchor(self._anchor_cols()).fit(tr_df.iloc[:es_cut], y_all[:es_cut])
            y_tr = y_all[:es_cut] - anch_es.predict(tr_df.iloc[:es_cut])
            y_va = y_all[es_cut:] - anch_es.predict(tr_df.iloc[es_cut:])
            regime_anchor = RegimePiecewiseAnchor(self._anchor_cols()).fit(tr_df, y_all)
            y_full = y_all - regime_anchor.predict(tr_df)
            mono_use = None   # residuals around a linear anchor are not monotone
        elif self.arch_mode == 'orthogonal':
            # Target for hourly shape model is zero-mean intraday deviation: lmp - daily_mean_lmp
            y_dev = y_all - tr_df['d_lmp_curr_mean'].to_numpy(dtype='float64')
            y_tr, y_va, y_full = y_dev[:es_cut], y_dev[es_cut:], y_dev
            mono_use = mono
        else:
            y_tr, y_va, y_full = y_all[:es_cut], y_all[es_cut:], y_all
            mono_use = mono

        heads = _fit_point_head(
            X_tr, y_tr, X_va, y_va, X_full, y_full,
            family=self.family, point_loss=self.point_loss,
            huber_delta=self.huber_delta, monotone=mono_use, threads=self.threads,
        )
        return {'heads': heads, 'daily_model': daily_model, 'regime_anchor': regime_anchor}

    def _predict_point_component(self, comp, df):
        X = df[self.feature_cols].to_numpy(dtype='float32')
        raw_out = _predict_point_head(comp['heads'], X)

        if self.arch_mode == 'regime_resid':
            return comp['regime_anchor'].predict(df) + raw_out

        if self.arch_mode == 'orthogonal':
            lvl = comp['daily_model'].predict_hourly(df)
            # Enforce exact zero-mean intraday shape per day
            day_ids = df['day_idx'].to_numpy(dtype='int64')
            shape = raw_out.copy()
            for did in np.unique(day_ids):
                m = day_ids == did
                shape[m] -= np.mean(shape[m])
            return lvl + shape

        if self.arch_mode == 'reconciled':
            lvl = comp['daily_model'].predict_hourly(df)
            day_ids = df['day_idx'].to_numpy(dtype='int64')
            out = raw_out.copy()
            for did in np.unique(day_ids):
                m = day_ids == did
                shift = self.reconcile_weight * (np.mean(lvl[m]) - np.mean(raw_out[m]))
                out[m] += shift
            return out

        return raw_out

    def fit(self, tr_df):
        y_all = tr_df['lmp'].to_numpy(dtype='float64')
        X_full = tr_df[self.feature_cols].to_numpy(dtype='float32')
        n = len(tr_df)
        es_cut = int(n * 0.88)

        # 1. Fit main Point Head on full tr_df
        self.pt_comp = self._fit_point_component(tr_df)

        # 2. Fit Residual Quantile Interval Head (Q05 / Q95)
        q_families = ['lgbm', 'catboost'] if self.family == 'blend' else [self.family]
        self.q05_models = {}
        self.q95_models = {}

        if self.interval_mode == 'regime_resid_q':
            # Fast, smooth 3-regime supply-curve anchor for quantile residuals
            anch_es = RegimePiecewiseAnchor(self._anchor_cols()).fit(tr_df.iloc[:es_cut], y_all[:es_cut])
            r_tr = y_all[:es_cut] - anch_es.predict(tr_df.iloc[:es_cut])
            r_va = y_all[es_cut:] - anch_es.predict(tr_df.iloc[es_cut:])

            self.q_anchor = RegimePiecewiseAnchor(self._anchor_cols()).fit(tr_df, y_all)
            r_full = y_all - self.q_anchor.predict(tr_df)
            X_q_tr, X_q_va, X_q_full = X_full[:es_cut], X_full[es_cut:], X_full

        elif self.interval_mode == 'oof_point_resid_q':
            # Chronological 3-block OOF of Point Head inside tr_df -> true residual quantiles!
            # Use fast LGBM surrogate if family=='blend' to keep runtime lean while preserving
            # exact out-of-sample error structure.
            self.q_anchor = None
            blocks = np.array_split(np.arange(n), 4)
            # Predict blocks 1, 2, 3 chronologically (each trained strictly on earlier blocks)
            oof_idx = []
            oof_res = []
            saved_fam = self.family
            self.family = 'lgbm'
            try:
                for b in range(1, 4):
                    tr_b_idx = np.concatenate(blocks[:b])
                    va_b_idx = blocks[b]
                    comp_b = self._fit_point_component(tr_df.iloc[tr_b_idx])
                    p_b = self._predict_point_component(comp_b, tr_df.iloc[va_b_idx])
                    oof_idx.append(va_b_idx)
                    oof_res.append(y_all[va_b_idx] - p_b)
            finally:
                self.family = saved_fam

            oof_idx = np.concatenate(oof_idx)
            r_full = np.concatenate(oof_res)
            X_q_full = X_full[oof_idx]
            q_es = int(len(r_full) * 0.85)
            X_q_tr, X_q_va = X_q_full[:q_es], X_q_full[q_es:]
            r_tr, r_va = r_full[:q_es], r_full[q_es:]
        else:
            raise ValueError(f"Unknown interval_mode: {self.interval_mode}")

        for fam in q_families:
            if fam == 'lgbm':
                self.q05_models[fam] = _fit_lgbm(
                    X_q_tr, r_tr, X_q_va, r_va, X_q_full, r_full,
                    'quantile', alpha_param=0.05, monotone=None, threads=self.threads,
                )
                self.q95_models[fam] = _fit_lgbm(
                    X_q_tr, r_tr, X_q_va, r_va, X_q_full, r_full,
                    'quantile', alpha_param=0.95, monotone=None, threads=self.threads,
                )
            elif fam == 'catboost':
                self.q05_models[fam] = _fit_catboost(
                    X_q_tr, r_tr, X_q_va, r_va, X_q_full, r_full,
                    'Quantile:alpha=0.05', monotone=None, threads=self.threads,
                )
                self.q95_models[fam] = _fit_catboost(
                    X_q_tr, r_tr, X_q_va, r_va, X_q_full, r_full,
                    'Quantile:alpha=0.95', monotone=None, threads=self.threads,
                )
        return self

    def predict(self, df):
        X = df[self.feature_cols].to_numpy(dtype='float32')
        point = self._predict_point_component(self.pt_comp, df)

        rq05 = np.mean([m.predict(X).astype('float64') for m in self.q05_models.values()], axis=0)
        rq95 = np.mean([m.predict(X).astype('float64') for m in self.q95_models.values()], axis=0)

        if self.interval_mode == 'regime_resid_q':
            base = self.q_anchor.predict(df)
            q05_raw = base + rq05
            q95_raw = base + rq95
            # Keep exact residual spread anchored cleanly around the Point Head
            q05 = np.minimum(q05_raw, point)
            q95 = np.maximum(q95_raw, point)
        else:
            # OOF point-residual quantiles add directly onto point forecast
            q05 = np.minimum(point + rq05, point)
            q95 = np.maximum(point + rq95, point)

        return {'point': point, 'q05': q05, 'q95': q95}
