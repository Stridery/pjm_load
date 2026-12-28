"""Round-4 High-Performance Rolling Origin CV Suite (PACE 16 CPUs, ~10-15 min).

Tests:
  1. Per-hour causal adaptive local detrending (`exog_hr_ewm{3,7,14}d`) + Day-Ahead SCUC
     cross-hour/forward-lead/48h-coupling features (`01` vs `02`)
  2. Direct Local-Detrended Target `y - exog_hr_ewm7d` (`02` vs `03`)
  3. Released tree capacity (`num_leaves=35, max_depth=6, min_child=20`) (`03` vs `04`, `05`)
  4. 3-Regime Separate LightGBMs on detrended target (`06`)
  5. Heterogeneous model diversity: XGBoost pseudo-Huber (`07`), CatBoost depth-7 RMSE (`08`)
  6. Clean 3-Family Ensemble + Daily-Level Reconciliation (`09`)
  7. Ultimate Hybrid + True OOF Point-Residual Quantiles (`10`) + 6-mode CQR ablation

Reports 4 windows: Full-Year (52wk), Last-70d (Wk 95-104), Exact Jan-Feb, Extended Winter.
"""

import sys as _sys
import pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent))

import argparse
import importlib.util
import os
import time
import warnings
import pandas as pd

warnings.filterwarnings('ignore', message=".*eval_set.*deprecated.*")

from comp import config as C
from comp import cv, data, intervals, metrics
from comp.models import EnsembleForecaster


def _has(pkg):
    return importlib.util.find_spec(pkg) is not None


def _flat_row(name, subset_dict, elapsed_s):
    return {
        'experiment': name,
        'MAE': subset_dict['MAE'],
        'RMSE': subset_dict['RMSE'],
        'ME': subset_dict['ME'],
        'MAE_d1': subset_dict['MAE_d1'],
        'MAE_d2': subset_dict['MAE_d2'],
        'F1_ext': subset_dict['F1_ext'],
        'prec_ext': subset_dict['prec_ext'],
        'rec_ext': subset_dict['rec_ext'],
        'F1_hi': subset_dict['F1_hi'],
        'F1_lo': subset_dict['F1_lo'],
        'Winkler': subset_dict.get('Winkler', float('nan')),
        'Wink_d1': subset_dict.get('Winkler_d1', float('nan')),
        'Wink_d2': subset_dict.get('Winkler_d2', float('nan')),
        'cov': subset_dict.get('coverage', float('nan')),
        'PI_w': subset_dict.get('PI_width', float('nan')),
        'sec': elapsed_s,
    }


def _evening_bias(oof_df):
    ev = oof_df[oof_df['hour'].isin(C.EVENING_HOURS)]
    return float((ev['pred'] - ev['y']).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default='all')
    ap.add_argument('--run', default='ablation_r4')
    ap.add_argument('--jobs', type=int, default=None)
    args = ap.parse_args()

    out_dir = os.path.join(C.RUN_ROOT, args.run)
    os.makedirs(out_dir, exist_ok=True)

    df, n_train, clean_stats = data.load(clean_solar=True)
    origins = cv.rolling_origins(df, n_train)
    has_xgb, has_cb = _has('xgboost'), _has('catboost')
    print(f"Dataset: {n_train} h ({n_train // 24} days) | Origins: {len(origins)} weekly windows "
          f"({len(origins) * 48} h) | jobs={args.jobs} | xgb={has_xgb} | cb={has_cb}")
    print(f"Solar cleaning stats: {clean_stats}", flush=True)

    f_r1 = C.CORE_FEATURES_R1
    f_r4 = C.CORE_FEATURES_R4
    d_cols = C.DAILY_LEVEL_FEATURES

    experiments = [
        # 1. Exact Round-1 anchor
        ('01_r1_baseline', f_r1, (),
         lambda: EnsembleForecaster(f_r1, [(1.0, dict(family='lgbm', target_mode='raw', preset='conservative'))])),

        # 2. Pure A/B of Round-4 per-hour EWMA + SCUC features (conservative LGBM, raw target)
        ('02_r4_scuc_raw', f_r4, (),
         lambda: EnsembleForecaster(f_r4, [(1.0, dict(family='lgbm', target_mode='raw', preset='conservative'))])),

        # 3. Pure A/B of Adaptive Local-Detrended Target (y - exog_hr_ewm7d)
        ('03_r4_detrend_cons', f_r4, (),
         lambda: EnsembleForecaster(f_r4, [(1.0, dict(family='lgbm', target_mode='detrend_ewm7', preset='conservative'))])),

        # 4. Released tree capacity (num_leaves=35, depth=6, min_child=20) on detrended target
        ('04_r4_detrend_tuned', f_r4, (),
         lambda: EnsembleForecaster(f_r4, [(1.0, dict(family='lgbm', target_mode='detrend_ewm7', preset='tuned'))])),

        # 5. Released tree capacity on raw target
        ('05_r4_raw_tuned', f_r4, (),
         lambda: EnsembleForecaster(f_r4, [(1.0, dict(family='lgbm', target_mode='raw', preset='tuned'))])),

        # 6. 3-Regime separate LightGBMs on detrended target
        ('06_r4_regime3_detrend', f_r4, (),
         lambda: EnsembleForecaster(f_r4, [(1.0, dict(family='lgbm', target_mode='detrend_ewm7', preset='tuned', regime_split=True))])),
    ]

    if has_xgb:
        experiments.append(
            ('07_r4_xgb_detrend', f_r4, (),
             lambda: EnsembleForecaster(f_r4, [(1.0, dict(family='xgb', target_mode='detrend_ewm7'))]))
        )
    if has_cb:
        experiments.append(
            ('08_r4_cb7_detrend', f_r4, (),
             lambda: EnsembleForecaster(f_r4, [(1.0, dict(family='catboost', target_mode='detrend_ewm7'))]))
        )

    # 9. Clean 3-Family Ensemble on detrended target + Daily-Level reconciliation
    ens_specs = [(0.45, dict(family='lgbm', target_mode='detrend_ewm7', preset='tuned'))]
    if has_xgb:
        ens_specs.append((0.35, dict(family='xgb', target_mode='detrend_ewm7')))
    if has_cb:
        ens_specs.append((0.20, dict(family='catboost', target_mode='detrend_ewm7')))
    experiments.append(
        ('09_r4_ens3_detrend', f_r4, d_cols,
         lambda: EnsembleForecaster(f_r4, ens_specs, reconcile_weight=0.20, interval_mode='regime_resid_q'))
    )

    # 10. Ultimate Hybrid (detrended 3-family + raw tuned LGBM) + True OOF Point-Residual Quantiles
    hyb_specs = [
        (0.35, dict(family='lgbm', target_mode='detrend_ewm7', preset='tuned')),
        (0.20, dict(family='lgbm', target_mode='raw', preset='tuned')),
    ]
    if has_xgb:
        hyb_specs.append((0.25, dict(family='xgb', target_mode='detrend_ewm7')))
    if has_cb:
        hyb_specs.append((0.20, dict(family='catboost', target_mode='detrend_ewm7')))
    experiments.append(
        ('10_r4_ens_hybrid_oof', f_r4, d_cols,
         lambda: EnsembleForecaster(f_r4, hyb_specs, reconcile_weight=0.20, interval_mode='oof_point_resid_q'))
    )

    full_rows, l70_rows, jf_rows, winter_rows = [], [], [], []
    oofs = {}
    t_start = time.time()

    for idx, (name, fcols, extra_req, factory) in enumerate(experiments):
        oof, rep, secs = cv.run_rolling_cv(
            df, n_train, fcols, factory, origins=origins,
            extra_required=extra_req, cqr_mode='sym_horizon',
            n_jobs=args.jobs, check_leakage=(idx in (0, 1)),
        )
        oofs[name] = oof
        row_fy = _flat_row(name, rep['full_year'], secs)
        row_fy['eve_ME'] = _evening_bias(oof)
        full_rows.append(row_fy)
        l70_rows.append(_flat_row(name, rep['last_70d'], secs))
        jf_rows.append(_flat_row(name, rep['jan_feb'], secs))
        winter_rows.append(_flat_row(name, rep['winter'], secs))

        fy, l70, jf, wi = rep['full_year'], rep['last_70d'], rep['jan_feb'], rep['winter']
        print(
            f"  [{idx + 1:2d}/{len(experiments)}] {name:22s} | "
            f"ALL MAE {fy['MAE']:.4f} RMSE {fy['RMSE']:.4f} F1 {fy['F1_ext']:.3f} Wink {fy['Winkler']:.3f} eveME {row_fy['eve_ME']:+.3f} | "
            f"L70d MAE {l70['MAE']:.4f} | JF MAE {jf['MAE']:.4f} Wink {jf['Winkler']:.3f} | "
            f"WIN MAE {wi['MAE']:.4f} Wink {wi['Winkler']:.3f} ({secs:.1f}s)",
            flush=True,
        )

    df_full = pd.DataFrame(full_rows)
    df_l70 = pd.DataFrame(l70_rows)
    df_jf = pd.DataFrame(jf_rows)
    df_winter = pd.DataFrame(winter_rows)
    df_full.to_csv(os.path.join(out_dir, 'scoreboard_full_year.csv'), index=False)
    df_l70.to_csv(os.path.join(out_dir, 'scoreboard_last_70d.csv'), index=False)
    df_jf.to_csv(os.path.join(out_dir, 'scoreboard_jan_feb.csv'), index=False)
    df_winter.to_csv(os.path.join(out_dir, 'scoreboard_winter.csv'), index=False)

    best_mae = df_full.sort_values('MAE').iloc[0]['experiment']
    for nm in dict.fromkeys([best_mae, '10_r4_ens_hybrid_oof']):
        if nm in oofs:
            oofs[nm].to_csv(os.path.join(out_dir, f'oof_{nm}.csv'), index=False)

    cqr_modes = ['raw', 'sym_horizon', 'asym_horizon', 'asym_regime', 'asym_horizon_winter', 'rolling_asym']
    cqr_rows = []
    for target_nm in dict.fromkeys([best_mae, '10_r4_ens_hybrid_oof']):
        if target_nm not in oofs:
            continue
        for mode in cqr_modes:
            cal_oof = intervals.cross_fit_cqr(oofs[target_nm], mode=mode, n_blocks=5, alpha=C.PI_ALPHA)
            rep = metrics.dual_report(cal_oof, alpha=C.PI_ALPHA)
            cqr_rows.append({
                'model': target_nm,
                'cqr_mode': mode,
                'ALL_Wink': rep['full_year']['Winkler'],
                'ALL_cov': rep['full_year']['coverage'],
                'ALL_width': rep['full_year']['PI_width'],
                'L70_Wink': rep['last_70d']['Winkler'],
                'JF_Wink': rep['jan_feb']['Winkler'],
                'JF_cov': rep['jan_feb']['coverage'],
                'WIN_Wink': rep['winter']['Winkler'],
                'WIN_cov': rep['winter']['coverage'],
            })
    df_cqr = pd.DataFrame(cqr_rows)
    df_cqr.to_csv(os.path.join(out_dir, 'cqr_ablation.csv'), index=False)

    with pd.option_context('display.width', 240, 'display.max_columns', 25):
        print(f"\n=== 1. FULL-YEAR 52-WINDOW ROLLING CV ({len(origins) * 48} hours) ===")
        print(df_full.round(4).to_string(index=False))
        print(f"\n=== 2. LAST 70 DAYS (Weeks 95-104, comparable to VAL_DAYS=70) ===")
        print(df_l70.round(4).to_string(index=False))
        print(f"\n=== 3. EXACT MID-JAN TO MID-FEB TARGET SEASON (Weeks 53-57 & 103-104) ===")
        print(df_jf.round(4).to_string(index=False))
        print(f"\n=== 4. EXTENDED WINTER SUBSET (Weeks 53-60 & 98-104) ===")
        print(df_winter.round(4).to_string(index=False))
        print(f"\n=== 5. CQR CALIBRATION ABLATION ===")
        print(df_cqr.round(4).to_string(index=False))

    print(f"\nAll outputs saved to {out_dir}/  (total {(time.time() - t_start) / 60:.1f} min)")


if __name__ == '__main__':
    main()
