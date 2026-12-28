"""Phase-3 (Round 8) Final Locking Tournament (PACE 16 CPUs, ~8-11 min).

Clean two-stage architecture locking EVERY remaining decision with 52-week DM/Wilcoxon/Bootstrap
significance tests:

  STAGE A (~1.5 min) — Feature Disambiguation (Single Conservative LGBM `es88`):
    - F0_42_gold    : 42 cols (`FEATURES_GOLD`)
    - F1_46_7d      : 46 cols (+4 periodic 7d/14d deltas & wdtype14d anchor)
    - F2_50_7d_bess : 50 cols (+4 BESS daytime-solar & Day-0 shape; NO fuel momentum)
    - F3_52_all     : 52 cols (+2 fuel momentum cols)
    -> Automatically picks the best clean feature set (maximizing Full-Year while guarding Jan-Feb).

  STAGE B (~7-9 min) — Single-Pass Final Architecture & Interval Locking on Winning Features:
    Trains each of the 7 clean components ONCE per origin (with `Parallel(verbose=5)` live progress):
      1. lgb_raw  : Conservative LGBM (20/40/10), Huber 1.8 monotone, Expand-4 forward OOF + 100% refit
      2. lgb_es88 : Conservative LGBM (20/40/10), single-tail es88 + 100% refit (A/B vs Expand-4)
      3. xgb_raw  : Conservative XGB (pseudo-Huber 1.8 monotone), Expand-4 forward OOF + 100% refit
      4. cb6_raw  : Conservative CatBoost depth-6 RMSE, Expand-4 forward OOF + 100% refit
      5. lgb_wd14 : Conservative LGBM on `wdtype14d` periodic anchor, Expand-4 forward OOF + 100% refit
      6. lgb_reg3 : Conservative 3-Regime (Overnight/Midday/Evening) LGBM (marginal survival A/B)
      7. lgb_cosw : Conservative LGBM with gentle circular seasonality weight amp=0.30 (survival A/B)
    Plus 3 Pure-Forward Expanding OOF Residual Quantile Heads (20-col lean):
      - q_3tree_nostd : 3-tree forward OOF residuals (20 cols)
      - q_3tree_std   : 3-tree forward OOF residuals (20 cols + ens_std)
      - q_4br_std     : 3-tree + 25% wd14 forward OOF residuals (20 cols + ens_std)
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

warnings.filterwarnings('ignore', message=".*eval_set.*deprecated.*")

from comp import config as C
from comp import cv, data, features as F, intervals, metrics, stats as S
from comp.models import LeanResidualQuantileHead, make_family

STAGE_B_FAMS = ('lgb_raw', 'lgb_es88', 'xgb_raw', 'cb6_raw', 'lgb_wd14', 'lgb_reg3', 'lgb_cosw')


def _run_stage_a_one(fcols, base_d1, base_d2, origins, workers):
    """Fast single conservative LGBM `es88` run for Stage-A feature disambiguation."""
    def _one(cutoff):
        rows = []
        for d, bd in ((1, base_d1), (2, base_d2)):
            tr_d, te_d = F.build_fold_data(bd, d, cutoff, fcols)
            m = make_family('lgb_es88', fcols, threads=1).fit_oof_and_refit(tr_d)
            pred = m.predict(te_d)
            rows.append(pd.DataFrame({
                'origin_t': int(cutoff),
                'origin_week': int(base_d1.iloc[cutoff]['week']),
                't': te_d['t'].to_numpy(dtype='int64'),
                'week': te_d['week'].to_numpy(dtype='int64'),
                'weekday': te_d['weekday'].to_numpy(dtype='int64'),
                'hour': te_d['hour'].to_numpy(dtype='int64'),
                'horizon_day': d,
                'y': te_d['lmp'].to_numpy(dtype='float64'),
                'pred': pred,
                'lo': np.nan,
                'hi': np.nan,
                'p05_prev': te_d['lmp_prev_7d_p05'].to_numpy(dtype='float64'),
                'p95_prev': te_d['lmp_prev_7d_p95'].to_numpy(dtype='float64'),
            }))
        return pd.concat(rows, ignore_index=True)

    t0 = time.time()
    parts = Parallel(n_jobs=workers)(delayed(_one)(int(c)) for c in origins)
    oof = pd.concat(parts, ignore_index=True).sort_values(['origin_t', 't']).reset_index(drop=True)
    return oof, time.time() - t0


def _run_stage_b_origin(cutoff, base_d1, base_d2, fcols):
    """Single-pass training of all 7 components + 3 pure-forward OOF residual quantile heads."""
    extra_req = list(dict.fromkeys(list(C.QUANTILE_FEATURES_LEAN) + ['lmp_14d_wdtype_hr_mean']))
    rows = []
    for d, bd in ((1, base_d1), (2, base_d2)):
        tr_d, te_d = F.build_fold_data(bd, d, cutoff, fcols, extra_required=extra_req)
        y_tr = tr_d['lmp'].to_numpy(dtype='float64')
        ref_t = float(te_d['t'].iloc[0])

        oof_tr = {}
        pred_te = {}
        for fam in STAGE_B_FAMS:
            m = make_family(fam, fcols, threads=1).fit_oof_and_refit(tr_d, ref_t=ref_t)
            oof_tr[fam] = m.oof_pred
            pred_te[fam] = m.predict(te_d)

        # Horizon-specialized 3-tree core (Day+1 favors LGBM+CB6; Day+2 favors XGB+CB6)
        w_l, w_x, w_c = (0.45, 0.20, 0.35) if d == 1 else (0.30, 0.45, 0.25)
        core_oof = w_l * oof_tr['lgb_raw'] + w_x * oof_tr['xgb_raw'] + w_c * oof_tr['cb6_raw']
        core_te = w_l * pred_te['lgb_raw'] + w_x * pred_te['xgb_raw'] + w_c * pred_te['cb6_raw']

        br4_oof = 0.75 * core_oof + 0.25 * oof_tr['lgb_wd14']
        br4_te = 0.75 * core_te + 0.25 * pred_te['lgb_wd14']

        # Ensemble disagreement across the 4 orthogonal forward models
        std_tr = np.std(np.column_stack([
            oof_tr['lgb_raw'], oof_tr['xgb_raw'], oof_tr['cb6_raw'], oof_tr['lgb_wd14']
        ]), axis=1)
        std_te = np.std(np.column_stack([
            pred_te['lgb_raw'], pred_te['xgb_raw'], pred_te['cb6_raw'], pred_te['lgb_wd14']
        ]), axis=1)

        # 3 Pure-Forward Expanding OOF Residual Quantile Heads (20-col lean)
        qh_3_nostd = LeanResidualQuantileHead(C.QUANTILE_FEATURES_LEAN, threads=1).fit(
            tr_d, y_tr - core_oof
        )
        q3n_05, q3n_95 = qh_3_nostd.predict(te_d, core_te)

        qh_3_std = LeanResidualQuantileHead(C.QUANTILE_FEATURES_LEAN, threads=1).fit(
            tr_d, y_tr - core_oof, extra_std_tr=std_tr
        )
        q3s_05, q3s_95 = qh_3_std.predict(te_d, core_te, extra_std_te=std_te)

        qh_4_std = LeanResidualQuantileHead(C.QUANTILE_FEATURES_LEAN, threads=1).fit(
            tr_d, y_tr - br4_oof, extra_std_tr=std_tr
        )
        q4s_05, q4s_95 = qh_4_std.predict(te_d, br4_te, extra_std_te=std_te)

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
            'p_lgb_raw': pred_te['lgb_raw'],
            'p_lgb_es88': pred_te['lgb_es88'],
            'p_xgb_raw': pred_te['xgb_raw'],
            'p_cb6_raw': pred_te['cb6_raw'],
            'p_lgb_wd14': pred_te['lgb_wd14'],
            'p_lgb_reg3': pred_te['lgb_reg3'],
            'p_lgb_cosw': pred_te['lgb_cosw'],
            'ens_std': std_te,
            'rq3n_05': q3n_05 - core_te, 'rq3n_95': q3n_95 - core_te,
            'rq3s_05': q3s_05 - core_te, 'rq3s_95': q3s_95 - core_te,
            'rq4s_05': q4s_05 - br4_te,  'rq4s_95': q4s_95 - br4_te,
        })
        rows.append(part)
    return pd.concat(rows, ignore_index=True)


def _score_candidate(base_df, pred_arr, rq05_arr, rq95_arr, cqr_mode='asym_regime'):
    d = base_df[['origin_t', 'origin_week', 't', 'hour', 'horizon_day', 'y', 'p05_prev', 'p95_prev']].copy()
    d['pred'] = pred_arr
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
    ap.add_argument('--run', default='ablation_r8_final')
    ap.add_argument('--jobs', type=int, default=None)
    args = ap.parse_args()

    out_dir = os.path.join(C.RUN_ROOT, args.run)
    os.makedirs(out_dir, exist_ok=True)

    t0 = time.time()
    df, n_train, clean_stats = data.load(clean_solar=True)
    origins = cv.rolling_origins(df, n_train)
    workers = args.jobs or max(1, min(os.cpu_count() or 4, 16))

    print(f"Phase-3 Final Locking Tournament | {len(origins)} origins ({len(origins) * 48} h) | jobs={workers}")
    print(f"Solar cleaning stats: {clean_stats}", flush=True)

    base_d1 = F.build_base_horizon_frame(df, 1)
    base_d2 = F.build_base_horizon_frame(df, 2)
    for d in C.HORIZONS:
        F.verify_zero_leakage(df, d, int(origins[0]), C.FEATURES_F52,
                              extra_required=C.QUANTILE_FEATURES_LEAN)
    print(f"Zero-leakage check passed across all {len(C.FEATURES_F52)} features.\n", flush=True)

    # ==========================================================================================
    # STAGE A: Feature Disambiguation (42 vs 46 vs 50 vs 52)
    # ==========================================================================================
    print("=== STAGE A: FEATURE DISAMBIGUATION (Single Conservative LGBM es88) ===", flush=True)
    feat_sets = [
        ('00_F42_gold',    C.FEATURES_GOLD),
        ('01_F46_7d',      C.FEATURES_F46),
        ('02_F50_7d_bess', C.FEATURES_F50),
        ('03_F52_all',     C.FEATURES_F52),
    ]
    oofs_a = {}
    reps_a = {}
    for nm, fcols in feat_sets:
        oof_a, secs = _run_stage_a_one(fcols, base_d1, base_d2, origins, workers)
        oofs_a[nm] = oof_a
        rep = metrics.dual_report(oof_a, alpha=C.PI_ALPHA)
        reps_a[nm] = rep
        fy, l70, jf, wi = rep['full_year'], rep['last_70d'], rep['jan_feb'], rep['winter']
        print(f"  {nm:16s} ({len(fcols):2d} cols) | ALL MAE {fy['MAE']:.4f} RMSE {fy['RMSE']:.4f} F1 {fy['F1_ext']:.3f} | "
              f"L70d {l70['MAE']:.4f} | JF MAE {jf['MAE']:.4f} ME {jf['ME']:+.3f} F1 {jf['F1_ext']:.3f} | "
              f"WIN {wi['MAE']:.4f} ({secs:.1f}s)", flush=True)

    sig_a = pd.DataFrame([
        S.paired_weekly_significance(oofs_a['00_F42_gold'], oofs_a[nm], nm, alpha=C.PI_ALPHA)
        for nm, _ in feat_sets
    ])
    sig_a.to_csv(os.path.join(out_dir, 'stage_a_feature_significance.csv'), index=False)
    with pd.option_context('display.width', 240, 'display.max_columns', 25):
        print("\n--- Stage A 52-Week Paired Significance (vs 00_F42_gold) ---")
        print(sig_a[['exp', 'MAE', 'dMAE', 'DM_mae', 'p_DM', 'p_Wilc', 'win', 'RMSE', 'F1',
                     'L70_dMAE', 'JF_MAE', 'JF_dMAE', 'JF_ME', 'JF_F1', 'WIN_dMAE', 'verdict']].round(4).to_string(index=False))

    # Select winning clean feature set for Stage B:
    # Balanced score = 0.55 * ALL_MAE + 0.25 * JF_MAE + 0.20 * WIN_MAE (guards against JF bias!)
    best_name, best_cols, best_score = None, None, 1e9
    for nm, fcols in feat_sets[1:]:  # choose among F46, F50, F52 (or fallback to F42 if all worse)
        r = reps_a[nm]
        sc = 0.55 * r['full_year']['MAE'] + 0.25 * r['jan_feb']['MAE'] + 0.20 * r['winter']['MAE']
        if sc < best_score:
            best_name, best_cols, best_score = nm, fcols, sc
    r0 = reps_a['00_F42_gold']
    sc0 = 0.55 * r0['full_year']['MAE'] + 0.25 * r0['jan_feb']['MAE'] + 0.20 * r0['winter']['MAE']
    if sc0 < best_score:
        best_name, best_cols, best_score = '00_F42_gold', C.FEATURES_GOLD, sc0

    print(f"\n>>> STAGE A WINNER FOR STAGE B: {best_name} ({len(best_cols)} cols, dual-score={best_score:.4f}) <<<\n", flush=True)

    # ==========================================================================================
    # STAGE B: Single-Pass Final Architecture & Interval Locking on Winning Feature Set
    # ==========================================================================================
    print(f"=== STAGE B: 7 COMPONENTS + 3 PURE-FORWARD OOF QUANTILE HEADS ON {best_name} ===", flush=True)
    t_b = time.time()
    parts = Parallel(n_jobs=workers, verbose=5)(
        delayed(_run_stage_b_origin)(int(c), base_d1, base_d2, best_cols) for c in origins
    )
    oof = pd.concat(parts, ignore_index=True).sort_values(['origin_t', 't']).reset_index(drop=True)
    oof.to_csv(os.path.join(out_dir, 'oof_stage_b_all.csv'), index=False)
    print(f"\nStage B completed in {(time.time() - t_b) / 60:.1f} min.\n", flush=True)

    is_d1 = (oof['horizon_day'].to_numpy() == 1)
    p_lgb = oof['p_lgb_raw'].to_numpy()
    p_es8 = oof['p_lgb_es88'].to_numpy()
    p_xgb = oof['p_xgb_raw'].to_numpy()
    p_cb6 = oof['p_cb6_raw'].to_numpy()
    p_wd14 = oof['p_lgb_wd14'].to_numpy()
    p_reg3 = oof['p_lgb_reg3'].to_numpy()
    p_cosw = oof['p_lgb_cosw'].to_numpy()

    p_3unif = 0.45 * p_lgb + 0.35 * p_xgb + 0.20 * p_cb6
    p_3hspec = np.where(
        is_d1,
        0.45 * p_lgb + 0.20 * p_xgb + 0.35 * p_cb6,
        0.30 * p_lgb + 0.45 * p_xgb + 0.25 * p_cb6,
    )
    p_4br_15 = 0.85 * p_3hspec + 0.15 * p_wd14
    p_4br_25 = 0.75 * p_3hspec + 0.25 * p_wd14
    p_4br_35 = 0.65 * p_3hspec + 0.35 * p_wd14
    p_4unif_25 = 0.75 * p_3unif + 0.25 * p_wd14
    p_plus_reg3 = 0.85 * p_4br_25 + 0.15 * p_reg3
    p_plus_cosw = 0.80 * p_4br_25 + 0.20 * p_cosw

    rq3n_05, rq3n_95 = oof['rq3n_05'].to_numpy(), oof['rq3n_95'].to_numpy()
    rq3s_05, rq3s_95 = oof['rq3s_05'].to_numpy(), oof['rq3s_95'].to_numpy()
    rq4s_05, rq4s_95 = oof['rq4s_05'].to_numpy(), oof['rq4s_95'].to_numpy()

    candidates = [
        # Standalone 7 components
        ('00_lgb_raw',       p_lgb,       rq3n_05, rq3n_95),
        ('01_lgb_es88',      p_es8,       rq3n_05, rq3n_95),
        ('02_xgb_raw',       p_xgb,       rq3n_05, rq3n_95),
        ('03_cb6_raw',       p_cb6,       rq3n_05, rq3n_95),
        ('04_lgb_wd14',      p_wd14,      rq4s_05, rq4s_95),
        ('05_lgb_reg3',      p_reg3,      rq3n_05, rq3n_95),
        ('06_lgb_cosw',      p_cosw,      rq3n_05, rq3n_95),
        # Core 3-Tree Backbone
        ('07_3tree_unif',    p_3unif,     rq3n_05, rq3n_95),
        ('08_3tree_hspec',   p_3hspec,    rq3n_05, rq3n_95),
        ('09_3tree_h_std',   p_3hspec,    rq3s_05, rq3s_95),
        # 3-Tree + wdtype14d Periodic Anchor Sweep
        ('10_4br_wd14_15',   p_4br_15,    rq4s_05, rq4s_95),
        ('11_4br_wd14_25',   p_4br_25,    rq4s_05, rq4s_95),
        ('12_4br_wd14_35',   p_4br_35,    rq4s_05, rq4s_95),
        ('13_4br_unif_25',   p_4unif_25,  rq4s_05, rq4s_95),
        # Marginal survival A/B for Regime-3 and Cosine Season Weighting
        ('14_plus_reg3_15',  p_plus_reg3, rq4s_05, rq4s_95),
        ('15_plus_cosw_20',  p_plus_cosw, rq4s_05, rq4s_95),
    ]

    full_rows, l70_rows, jf_rows, win_rows = [], [], [], []
    cal_oofs = {}
    for name, p, r05, r95 in candidates:
        cal, rep, eve_me = _score_candidate(oof, p, r05, r95, cqr_mode='asym_regime')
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

    # 52-Week Paired Statistical Significance vs Single Tree (`00_lgb_raw`) AND vs 3-Tree (`08_3tree_hspec`)
    sig_vs_lgb = pd.DataFrame([
        S.paired_weekly_significance(cal_oofs['00_lgb_raw'], cal_oofs[nm], nm, alpha=C.PI_ALPHA)
        for nm, _, _, _ in candidates
    ])
    sig_vs_lgb.to_csv(os.path.join(out_dir, 'significance_vs_lgb.csv'), index=False)

    sig_vs_3t = pd.DataFrame([
        S.paired_weekly_significance(cal_oofs['08_3tree_hspec'], cal_oofs[nm], nm, alpha=C.PI_ALPHA)
        for nm in ('08_3tree_hspec', '10_4br_wd14_15', '11_4br_wd14_25', '12_4br_wd14_35',
                   '13_4br_unif_25', '14_plus_reg3_15', '15_plus_cosw_20')
    ])
    sig_vs_3t.to_csv(os.path.join(out_dir, 'significance_vs_3tree.csv'), index=False)

    # Interval & CQR Final Showdown
    cqr_rows = []
    for nm in ('08_3tree_hspec', '09_3tree_h_std', '10_4br_wd14_15', '11_4br_wd14_25', '14_plus_reg3_15'):
        for mode in ('raw', 'sym_horizon', 'asym_horizon', 'asym_regime', 'asym_horizon_winter', 'rolling_asym'):
            cal_c = intervals.cross_fit_cqr(cal_oofs[nm], mode=mode, n_blocks=5, alpha=C.PI_ALPHA)
            r = metrics.dual_report(cal_c, alpha=C.PI_ALPHA)
            cqr_rows.append({
                'model': nm, 'cqr_mode': mode,
                'ALL_Wink': r['full_year']['Winkler'], 'ALL_cov': r['full_year']['coverage'],
                'ALL_width': r['full_year']['PI_width'],
                'L70_Wink': r['last_70d']['Winkler'],
                'JF_Wink': r['jan_feb']['Winkler'], 'JF_cov': r['jan_feb']['coverage'],
                'WIN_Wink': r['winter']['Winkler'], 'WIN_cov': r['winter']['coverage'],
            })
    df_cqr = pd.DataFrame(cqr_rows)
    df_cqr.to_csv(os.path.join(out_dir, 'cqr_ablation.csv'), index=False)

    with pd.option_context('display.width', 260, 'display.max_columns', 30):
        print("\n=== 1. FULL-YEAR 52-WINDOW ROLLING CV (2496 hours) ===")
        print(df_full.round(4).to_string(index=False))
        print("\n=== 2. LAST 70 DAYS (Weeks 95-104) ===")
        print(df_l70.round(4).to_string(index=False))
        print("\n=== 3. EXACT MID-JAN TO MID-FEB TARGET SEASON (Weeks 53-57 & 103-104) ===")
        print(df_jf.round(4).to_string(index=False))
        print("\n=== 4. EXTENDED WINTER SUBSET (Weeks 53-60 & 98-104) ===")
        print(df_win.round(4).to_string(index=False))
        print("\n=== 5. 52-WEEK STATISTICAL SIGNIFICANCE (vs 00_lgb_raw) ===")
        print(sig_vs_lgb[['exp', 'MAE', 'dMAE', 'DM_mae', 'p_DM', 'p_Wilc', 'win', 'CI_dMAE',
                          'dRMSE', 'p_MSE', 'F1', 'dF1', 'JF_MAE', 'JF_dMAE', 'JF_F1', 'WIN_dMAE',
                          'Wink', 'p_Wink', 'verdict']].round(4).to_string(index=False))
        print("\n=== 6. INCREMENTAL SIGNIFICANCE OVER 3-TREE CORE (vs 08_3tree_hspec) ===")
        print(sig_vs_3t[['exp', 'MAE', 'dMAE', 'DM_mae', 'p_DM', 'p_Wilc', 'win', 'dRMSE',
                         'F1', 'dF1', 'JF_MAE', 'JF_dMAE', 'JF_F1', 'WIN_dMAE', 'Wink', 'p_Wink']].round(4).to_string(index=False))
        print("\n=== 7. PURE-FORWARD OOF INTERVAL & CQR FINAL SHOWDOWN ===")
        print(df_cqr.round(4).to_string(index=False))

    print(f"\nAll outputs saved to {out_dir}/  (total {(time.time() - t0) / 60:.1f} min)")


if __name__ == '__main__':
    main()
