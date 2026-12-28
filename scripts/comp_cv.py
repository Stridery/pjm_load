"""Phase-2 (Round 6) Single-Pass Heterogeneous Family Tournament (PACE 16 CPUs, ~8-11 min).

Trains each of the 5 distinct model families ONCE per origin (zero redundant training!), then
evaluates cleanly on the exact same 52 weekly Rolling Origins:
  Standalone families:
    01. lgbm_gold      (Leaf-wise Huber 1.8 monotone, 42 cols, 5-block OOF + 100% refit)
    02. xgb_gold       (Depth-wise pseudo-Huber 1.8 monotone, 42 cols, 5-block OOF + 100% refit)
    03. cb6_gold       (Symmetric oblivious-tree depth 6 RMSE, 42 cols, 5-block OOF + 100% refit)
    04. mlp_24h        (Non-tree JOINT 24-hour multi-output residual MLP)
    05. mlp_hourly     (Non-tree smooth continuous hourly MLP on 42 cols)
  Concise combinations (evaluating accuracy vs Simplicity):
    06. ens_lgb_xgb         (50/50 2-tree)
    07. ens_lgb_mlp         (70% LGBM + 30% best smooth MLP — 2-paradigm!)
    08. ens_3trees          (LGBM + XGB + CB6)
    09. ens_lgb_xgb_mlp     (45% LGBM + 35% XGB + 20% smooth MLP — 3-model cross-paradigm!)
    10. ens_cv_opt_simplex  (Out-of-fold cross-fitted optimal simplex weights per horizon!)
  Interval Head A/B (Question 3):
    - Lean 20-col OOF-Residual Quantiles WITHOUT `ens_std` vs WITH `ens_std` (+ 6-mode CQR!)
"""

import sys as _sys
import pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent))

import argparse
import os
import time
import warnings
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import minimize

warnings.filterwarnings('ignore', message=".*eval_set.*deprecated.*")

from comp import config as C
from comp import cv, data, features as F, intervals, metrics
from comp.models import LeanResidualQuantileHead, make_family

FAMILIES = ('lgbm', 'xgb', 'cb6', 'mlp_24h', 'mlp_hr')


def _make_family(name):
    return make_family(name, C.FEATURES_GOLD, threads=1)


def _run_one_origin_all(cutoff, base_d1, base_d2):
    """Fit all 5 base families + lean residual quantile heads (with & without ens_std) ONCE."""
    rows = []
    for d, base_d in ((1, base_d1), (2, base_d2)):
        tr_d, te_d = F.build_fold_data(base_d, d, cutoff, C.FEATURES_GOLD,
                                       extra_required=C.QUANTILE_FEATURES_LEAN)
        y_tr = tr_d['lmp'].to_numpy(dtype='float64')

        oof_tr = {}
        pred_te = {}
        for fam in FAMILIES:
            m = _make_family(fam).fit_oof_and_refit(tr_d)
            oof_tr[fam] = m.oof_pred
            pred_te[fam] = m.predict(te_d)

        # Core cross-paradigm ensemble (LGBM + XGB + MLP_hr + CB6) for residual quantile training
        ens_oof = 0.40 * oof_tr['lgbm'] + 0.30 * oof_tr['xgb'] + 0.15 * oof_tr['cb6'] + 0.15 * oof_tr['mlp_hr']
        ens_te = 0.40 * pred_te['lgbm'] + 0.30 * pred_te['xgb'] + 0.15 * pred_te['cb6'] + 0.15 * pred_te['mlp_hr']

        # Ensemble disagreement std across the 4 distinct paradigms
        std_tr = np.std(np.column_stack([oof_tr['lgbm'], oof_tr['xgb'], oof_tr['cb6'], oof_tr['mlp_hr']]), axis=1)
        std_te = np.std(np.column_stack([pred_te['lgbm'], pred_te['xgb'], pred_te['cb6'], pred_te['mlp_hr']]), axis=1)

        # 1) Standalone LGBM OOF residual quantile head (clean baseline interval)
        qh_lgb = LeanResidualQuantileHead(C.QUANTILE_FEATURES_LEAN, threads=1).fit(tr_d, y_tr - oof_tr['lgbm'])
        lgb_q05, lgb_q95 = qh_lgb.predict(te_d, pred_te['lgbm'])

        # 2) Ensemble OOF residual quantile head WITHOUT ens_std
        qh_ens = LeanResidualQuantileHead(C.QUANTILE_FEATURES_LEAN, threads=1).fit(tr_d, y_tr - ens_oof)
        ens_q05, ens_q95 = qh_ens.predict(te_d, ens_te)

        # 3) Ensemble OOF residual quantile head WITH ens_std (tests Question 3!)
        qh_std = LeanResidualQuantileHead(C.QUANTILE_FEATURES_LEAN, threads=1).fit(
            tr_d, y_tr - ens_oof, extra_std_tr=std_tr
        )
        std_q05, std_q95 = qh_std.predict(te_d, ens_te, extra_std_te=std_te)

        part = pd.DataFrame({
            'origin_t': int(cutoff),
            'origin_week': int(base_d1.iloc[cutoff]['week']),
            't': te_d['t'].to_numpy(dtype='int64'),
            'week': te_d['week'].to_numpy(dtype='int64'),
            'weekday': te_d['weekday'].to_numpy(dtype='int64'),
            'hour': te_d['hour'].to_numpy(dtype='int64'),
            'horizon_day': d,
            'y': te_d['lmp'].to_numpy(dtype='float64'),
            'p05_prev': te_d['lmp_prev_7d_p05'].to_numpy(dtype='float64'),
            'p95_prev': te_d['lmp_prev_7d_p95'].to_numpy(dtype='float64'),
            'pred_lgbm': pred_te['lgbm'],
            'pred_xgb': pred_te['xgb'],
            'pred_cb6': pred_te['cb6'],
            'pred_mlp_24h': pred_te['mlp_24h'],
            'pred_mlp_hr': pred_te['mlp_hr'],
            'ens_std': std_te,
            'lgb_rq05': lgb_q05 - pred_te['lgbm'], 'lgb_rq95': lgb_q95 - pred_te['lgbm'],
            'ens_rq05': ens_q05 - ens_te,          'ens_rq95': ens_q95 - ens_te,
            'std_rq05': std_q05 - ens_te,          'std_rq95': std_q95 - ens_te,
        })
        rows.append(part)
    return pd.concat(rows, ignore_index=True)


def _fit_simplex_weights(P, y):
    """Non-negative simplex weights minimizing 0.5*MAE + 0.5*RMSE (balanced point metric)."""
    k = P.shape[1]

    def loss(w):
        pred = P @ w
        e = pred - y
        return 0.5 * float(np.mean(np.abs(e))) + 0.5 * float(np.sqrt(np.mean(e ** 2)))

    res = minimize(
        loss,
        x0=np.ones(k) / k,
        bounds=[(0.0, 1.0)] * k,
        constraints={'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0},
        method='SLSQP',
    )
    return res.x


def _crossfit_simplex_pred(oof_df, cols, n_blocks=5):
    """Strictly out-of-sample cross-fitted simplex blend per horizon Day+1 / Day+2."""
    origins = np.sort(oof_df['origin_t'].unique())
    blocks = np.array_split(origins, n_blocks)
    pred = np.empty(len(oof_df), dtype='float64')
    learned = {1: [], 2: []}

    for blk in blocks:
        is_val = oof_df['origin_t'].isin(blk).to_numpy()
        for d in C.HORIZONS:
            m_tr = (~is_val) & (oof_df['horizon_day'].to_numpy() == d)
            m_va = is_val & (oof_df['horizon_day'].to_numpy() == d)
            w = _fit_simplex_weights(oof_df.loc[m_tr, cols].to_numpy(), oof_df.loc[m_tr, 'y'].to_numpy())
            learned[d].append(w)
            pred[m_va] = oof_df.loc[m_va, cols].to_numpy() @ w

    mean_w = {d: np.mean(learned[d], axis=0) for d in C.HORIZONS}
    return pred, mean_w


def _score_candidate(base_df, pred_arr, rq05_arr, rq95_arr, cqr_mode='asym_horizon'):
    d = base_df[['origin_t', 'origin_week', 't', 'hour', 'horizon_day', 'y', 'p05_prev', 'p95_prev']].copy()
    d['pred'] = pred_arr
    # Center residual spreads cleanly around each candidate's own point forecast
    d['q05'] = np.minimum(pred_arr + rq05_arr, pred_arr)
    d['q95'] = np.maximum(pred_arr + rq95_arr, pred_arr)
    cal = intervals.cross_fit_cqr(d, mode=cqr_mode, n_blocks=5, alpha=C.PI_ALPHA)
    rep = metrics.dual_report(cal, alpha=C.PI_ALPHA)
    ev = cal[cal['hour'].isin(C.EVENING_HOURS)]
    eve_me = float((ev['pred'] - ev['y']).mean())
    return cal, rep, eve_me


def _flat_row(name, s, eve_me=np.nan):
    row = {
        'model': name,
        'MAE': s['MAE'], 'RMSE': s['RMSE'], 'ME': s['ME'],
        'MAE_d1': s['MAE_d1'], 'MAE_d2': s['MAE_d2'],
        'F1_ext': s['F1_ext'], 'prec_ext': s['prec_ext'], 'rec_ext': s['rec_ext'],
        'F1_hi': s['F1_hi'], 'F1_lo': s['F1_lo'],
        'Winkler': s.get('Winkler', np.nan),
        'Wink_d1': s.get('Winkler_d1', np.nan),
        'Wink_d2': s.get('Winkler_d2', np.nan),
        'cov': s.get('coverage', np.nan),
        'PI_w': s.get('PI_width', np.nan),
    }
    if np.isfinite(eve_me):
        row['eve_ME'] = eve_me
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default='all')
    ap.add_argument('--run', default='ablation_r6_phase2')
    ap.add_argument('--jobs', type=int, default=None)
    args = ap.parse_args()

    out_dir = os.path.join(C.RUN_ROOT, args.run)
    os.makedirs(out_dir, exist_ok=True)

    t0 = time.time()
    df, n_train, clean_stats = data.load(clean_solar=True)
    origins = cv.rolling_origins(df, n_train)
    workers = args.jobs or max(1, min(os.cpu_count() or 4, 16))
    print(f"Phase-2 Single-Pass Tournament | {len(origins)} origins ({len(origins) * 48} h) | "
          f"features={len(C.FEATURES_GOLD)} | q_lean={len(C.QUANTILE_FEATURES_LEAN)} | jobs={workers}")
    print(f"Solar cleaning stats: {clean_stats}", flush=True)

    base_d1 = F.build_base_horizon_frame(df, 1)
    base_d2 = F.build_base_horizon_frame(df, 2)
    for d in C.HORIZONS:
        F.verify_zero_leakage(df, d, int(origins[0]), C.FEATURES_GOLD,
                              extra_required=C.QUANTILE_FEATURES_LEAN)
    print("Zero-leakage check passed. Running 52 origins x 5 families in parallel...", flush=True)

    parts = Parallel(n_jobs=workers)(
        delayed(_run_one_origin_all)(int(c), base_d1, base_d2) for c in origins
    )
    oof = pd.concat(parts, ignore_index=True).sort_values(['origin_t', 't']).reset_index(drop=True)
    oof.to_csv(os.path.join(out_dir, 'oof_all_families.csv'), index=False)
    print(f"All 5 families + quantile heads trained in {(time.time() - t0) / 60:.1f} min.\n", flush=True)

    # Pick whichever smooth MLP is stronger for clean 2/3-model combos
    mae_m24 = float(np.mean(np.abs(oof['pred_mlp_24h'] - oof['y'])))
    mae_mhr = float(np.mean(np.abs(oof['pred_mlp_hr'] - oof['y'])))
    best_mlp_col = 'pred_mlp_24h' if mae_m24 < mae_mhr else 'pred_mlp_hr'

    p_opt, opt_w = _crossfit_simplex_pred(
        oof, ['pred_lgbm', 'pred_xgb', 'pred_cb6', 'pred_mlp_24h', 'pred_mlp_hr']
    )
    print("Out-of-fold learned simplex weights [lgbm, xgb, cb6, mlp_24h, mlp_hr]:")
    for d in C.HORIZONS:
        print(f"  Day+{d}: {np.round(opt_w[d], 3).tolist()}")

    candidates = [
        # Standalone 5 families
        ('01_lgbm_gold',       oof['pred_lgbm'].to_numpy(),     oof['lgb_rq05'].to_numpy(), oof['lgb_rq95'].to_numpy()),
        ('02_xgb_gold',        oof['pred_xgb'].to_numpy(),      oof['lgb_rq05'].to_numpy(), oof['lgb_rq95'].to_numpy()),
        ('03_cb6_gold',        oof['pred_cb6'].to_numpy(),      oof['lgb_rq05'].to_numpy(), oof['lgb_rq95'].to_numpy()),
        ('04_mlp_24h',         oof['pred_mlp_24h'].to_numpy(),  oof['lgb_rq05'].to_numpy(), oof['lgb_rq95'].to_numpy()),
        ('05_mlp_hourly',      oof['pred_mlp_hr'].to_numpy(),   oof['lgb_rq05'].to_numpy(), oof['lgb_rq95'].to_numpy()),
        # Concise combinations (Simplicity vs Accuracy)
        ('06_ens_lgb_xgb',     0.55 * oof['pred_lgbm'].to_numpy() + 0.45 * oof['pred_xgb'].to_numpy(),
                               oof['ens_rq05'].to_numpy(), oof['ens_rq95'].to_numpy()),
        ('07_ens_lgb_mlp',     0.72 * oof['pred_lgbm'].to_numpy() + 0.28 * oof[best_mlp_col].to_numpy(),
                               oof['ens_rq05'].to_numpy(), oof['ens_rq95'].to_numpy()),
        ('08_ens_3trees',      0.45 * oof['pred_lgbm'].to_numpy() + 0.35 * oof['pred_xgb'].to_numpy() + 0.20 * oof['pred_cb6'].to_numpy(),
                               oof['ens_rq05'].to_numpy(), oof['ens_rq95'].to_numpy()),
        ('09_ens_lgb_xgb_mlp', 0.45 * oof['pred_lgbm'].to_numpy() + 0.35 * oof['pred_xgb'].to_numpy() + 0.20 * oof[best_mlp_col].to_numpy(),
                               oof['ens_rq05'].to_numpy(), oof['ens_rq95'].to_numpy()),
        ('10_ens_4fam_nostd',  0.40 * oof['pred_lgbm'].to_numpy() + 0.30 * oof['pred_xgb'].to_numpy() + 0.15 * oof['pred_cb6'].to_numpy() + 0.15 * oof['pred_mlp_hr'].to_numpy(),
                               oof['ens_rq05'].to_numpy(), oof['ens_rq95'].to_numpy()),
        ('11_ens_4fam_withstd', 0.40 * oof['pred_lgbm'].to_numpy() + 0.30 * oof['pred_xgb'].to_numpy() + 0.15 * oof['pred_cb6'].to_numpy() + 0.15 * oof['pred_mlp_hr'].to_numpy(),
                                oof['std_rq05'].to_numpy(), oof['std_rq95'].to_numpy()),
        ('12_ens_opt_simplex', p_opt, oof['std_rq05'].to_numpy(), oof['std_rq95'].to_numpy()),
    ]

    full_rows, l70_rows, jf_rows, win_rows = [], [], [], []
    cal_oofs = {}
    for name, p, q05, q95 in candidates:
        cal, rep, eve_me = _score_candidate(oof, p, q05, q95, cqr_mode='asym_horizon')
        cal_oofs[name] = cal
        full_rows.append(_flat_row(name, rep['full_year'], eve_me))
        l70_rows.append(_flat_row(name, rep['last_70d']))
        jf_rows.append(_flat_row(name, rep['jan_feb']))
        win_rows.append(_flat_row(name, rep['winter']))

    df_full = pd.DataFrame(full_rows)
    df_l70 = pd.DataFrame(l70_rows)
    df_jf = pd.DataFrame(jf_rows)
    df_win = pd.DataFrame(win_rows)
    df_full.to_csv(os.path.join(out_dir, 'scoreboard_full_year.csv'), index=False)
    df_l70.to_csv(os.path.join(out_dir, 'scoreboard_last_70d.csv'), index=False)
    df_jf.to_csv(os.path.join(out_dir, 'scoreboard_jan_feb.csv'), index=False)
    df_win.to_csv(os.path.join(out_dir, 'scoreboard_winter.csv'), index=False)

    # CQR calibration ablation on 10_ens_4fam_nostd vs 11_ens_4fam_withstd vs 12_ens_opt_simplex
    cqr_rows = []
    for target_nm in ('01_lgbm_gold', '10_ens_4fam_nostd', '11_ens_4fam_withstd', '12_ens_opt_simplex'):
        for mode in ('raw', 'sym_horizon', 'asym_horizon', 'asym_regime', 'asym_horizon_winter', 'rolling_asym'):
            cal_c = intervals.cross_fit_cqr(cal_oofs[target_nm], mode=mode, n_blocks=5, alpha=C.PI_ALPHA)
            r = metrics.dual_report(cal_c, alpha=C.PI_ALPHA)
            cqr_rows.append({
                'model': target_nm, 'cqr_mode': mode,
                'ALL_Wink': r['full_year']['Winkler'], 'ALL_cov': r['full_year']['coverage'],
                'ALL_width': r['full_year']['PI_width'],
                'L70_Wink': r['last_70d']['Winkler'],
                'JF_Wink': r['jan_feb']['Winkler'], 'JF_cov': r['jan_feb']['coverage'],
                'WIN_Wink': r['winter']['Winkler'], 'WIN_cov': r['winter']['coverage'],
            })
    df_cqr = pd.DataFrame(cqr_rows)
    df_cqr.to_csv(os.path.join(out_dir, 'cqr_ablation.csv'), index=False)

    with pd.option_context('display.width', 240, 'display.max_columns', 25):
        print("\n=== 1. FULL-YEAR 52-WINDOW ROLLING CV (2496 hours) ===")
        print(df_full.round(4).to_string(index=False))
        print("\n=== 2. LAST 70 DAYS (Weeks 95-104, comparable to VAL_DAYS=70) ===")
        print(df_l70.round(4).to_string(index=False))
        print("\n=== 3. EXACT MID-JAN TO MID-FEB TARGET SEASON (Weeks 53-57 & 103-104) ===")
        print(df_jf.round(4).to_string(index=False))
        print("\n=== 4. EXTENDED WINTER SUBSET (Weeks 53-60 & 98-104) ===")
        print(df_win.round(4).to_string(index=False))
        print("\n=== 5. CQR & ENS_STD INTERVAL ABLATION ===")
        print(df_cqr.round(4).to_string(index=False))

    print(f"\nAll outputs saved to {out_dir}/  (total {(time.time() - t0) / 60:.1f} min)")


if __name__ == '__main__':
    main()
