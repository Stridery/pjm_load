"""Round-2 52-Window Expanding Rolling Origin CV Ablation Suite (designed for PACE CPU nodes).

Tests each Round-2 hypothesis cleanly with controlled A/B ablations:
  A. Round-1 champion baseline (`10_lgbm_raw_monotone` + 3-regime residual quantiles)
  B. Transition & cleaned-solar features (NO fuel_hat) vs WITH Stage-0 `fuel_hat` A/B
  C. Tighter Huber delta (0.8 / 1.2) & L1+Huber blend (targeting +0.07 evening bias)
  D. Architecture comparison: Hourly vs Daily-Level Reconciled vs Orthogonal (Level + Shape)
     vs 3-Regime Physics-Residual boosting
  E. Interval Head comparison: 3-Regime Anchor Residual Quantiles vs True OOF Point-Residual Quantiles
  F. CatBoost raw + LightGBM/CatBoost clean 2-model blend (auto-skipped if catboost not installed)
  G. Step-5 CQR calibration ablation (incl. strictly causal trailing-window rolling_asym)

Usage:
    python scripts/comp_cv.py --stage all --run ablation_r2 --jobs 16
    python scripts/comp_cv.py --stage lgbm --run ablation_r2 --jobs 8
"""

import sys as _sys
import pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent))

import argparse
import importlib.util
import os
import time
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore', message=".*eval_set.*deprecated.*")

from comp import config as C
from comp import cv, data, intervals, metrics
from comp.models import UnifiedForecaster


def _has_catboost():
    return importlib.util.find_spec('catboost') is not None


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
    ap.add_argument('--stage', choices=('lgbm', 'all'), default='all')
    ap.add_argument('--run', default='ablation_r2')
    ap.add_argument('--jobs', type=int, default=None)
    args = ap.parse_args()

    out_dir = os.path.join(C.RUN_ROOT, args.run)
    os.makedirs(out_dir, exist_ok=True)

    df, n_train, clean_stats = data.load(clean_solar=True)
    origins = cv.rolling_origins(df, n_train)
    has_cb = _has_catboost()
    print(f"Dataset: {n_train} h ({n_train // 24} days) | Origins: {len(origins)} weekly windows "
          f"({len(origins) * 48} h) | jobs={args.jobs} | catboost={has_cb}")
    print(f"Solar cleaning stats: {clean_stats}", flush=True)

    f_r1 = C.CORE_FEATURES_R1
    f_no_fh = C.CORE_FEATURES_R2_NO_FUELHAT
    f_fh = C.CORE_FEATURES_R2_WITH_FUELHAT
    d_no_fh = C.DAILY_LEVEL_FEATURES_NO_FUELHAT
    d_fh = C.DAILY_LEVEL_FEATURES_WITH_FUELHAT

    experiments = [
        # --- A. Round-1 champion anchor (R1 features + unified 3-regime residual quantiles) ---
        ('01_r1_lgbm_mono_hub18', f_r1, (),
         lambda: UnifiedForecaster(f_r1, use_fuel_hat=False, family='lgbm', arch_mode='hourly',
                                   point_loss='huber', huber_delta=1.8, monotone=True,
                                   interval_mode='regime_resid_q')),

        # --- B. Clean A/B: R2 transition/solar features (NO fuel_hat) vs WITH fuel_hat ---
        ('02_r2_nofuelhat_hub18', f_no_fh, (),
         lambda: UnifiedForecaster(f_no_fh, use_fuel_hat=False, family='lgbm', arch_mode='hourly',
                                   point_loss='huber', huber_delta=1.8, monotone=True,
                                   interval_mode='regime_resid_q')),
        ('03_r2_fuelhat_hub18', f_fh, (),
         lambda: UnifiedForecaster(f_fh, use_fuel_hat=True, family='lgbm', arch_mode='hourly',
                                   point_loss='huber', huber_delta=1.8, monotone=True,
                                   interval_mode='regime_resid_q')),

        # --- C. Tighter Huber delta & L1+Huber (kill +0.07 evening summer-spike bias) ---
        ('04_r2_fuelhat_hub10', f_fh, (),
         lambda: UnifiedForecaster(f_fh, use_fuel_hat=True, family='lgbm', arch_mode='hourly',
                                   point_loss='huber', huber_delta=1.0, monotone=True,
                                   interval_mode='regime_resid_q')),
        ('05_r2_fuelhat_l1hub', f_fh, (),
         lambda: UnifiedForecaster(f_fh, use_fuel_hat=True, family='lgbm', arch_mode='hourly',
                                   point_loss='l1_huber_blend', huber_delta=1.0, monotone=True,
                                   interval_mode='regime_resid_q')),
        ('06_r2_nofuelhat_hub10', f_no_fh, (),
         lambda: UnifiedForecaster(f_no_fh, use_fuel_hat=False, family='lgbm', arch_mode='hourly',
                                   point_loss='huber', huber_delta=1.0, monotone=True,
                                   interval_mode='regime_resid_q')),

        # --- D. Level + Shape architecture comparison (Reconciled vs Orthogonal vs 3-Regime Resid) ---
        ('07_r2_reconciled_w35', f_fh, d_fh,
         lambda: UnifiedForecaster(f_fh, daily_cols=d_fh, use_fuel_hat=True, family='lgbm',
                                   arch_mode='reconciled', reconcile_weight=0.35,
                                   point_loss='huber', huber_delta=1.0, monotone=True,
                                   interval_mode='regime_resid_q')),
        ('08_r2_reconciled_nofh', f_no_fh, d_no_fh,
         lambda: UnifiedForecaster(f_no_fh, daily_cols=d_no_fh, use_fuel_hat=False, family='lgbm',
                                   arch_mode='reconciled', reconcile_weight=0.35,
                                   point_loss='huber', huber_delta=1.0, monotone=True,
                                   interval_mode='regime_resid_q')),
        ('09_r2_orthogonal_lvsh', f_fh, d_fh,
         lambda: UnifiedForecaster(f_fh, daily_cols=d_fh, use_fuel_hat=True, family='lgbm',
                                   arch_mode='orthogonal', point_loss='huber', huber_delta=1.0,
                                   monotone=True, interval_mode='regime_resid_q')),
        ('10_r2_regime_resid_pt', f_fh, (),
         lambda: UnifiedForecaster(f_fh, use_fuel_hat=True, family='lgbm',
                                   arch_mode='regime_resid', point_loss='huber', huber_delta=1.0,
                                   monotone=False, interval_mode='regime_resid_q')),

        # --- E. True OOF Point-Residual Quantiles vs 3-Regime Anchor Residual Quantiles ---
        ('11_r2_oof_point_resid_q', f_fh, d_fh,
         lambda: UnifiedForecaster(f_fh, daily_cols=d_fh, use_fuel_hat=True, family='lgbm',
                                   arch_mode='reconciled', reconcile_weight=0.35,
                                   point_loss='huber', huber_delta=1.0, monotone=True,
                                   interval_mode='oof_point_resid_q')),
    ]

    if args.stage == 'all' and has_cb:
        experiments.extend([
            # --- F. Raw CatBoost & clean 2-model LightGBM + CatBoost blend ---
            ('12_r2_catboost_hourly', f_fh, (),
             lambda: UnifiedForecaster(f_fh, use_fuel_hat=True, family='catboost', arch_mode='hourly',
                                       point_loss='huber', huber_delta=1.0, monotone=False,
                                       interval_mode='regime_resid_q')),
            ('13_r2_blend_hourly', f_fh, (),
             lambda: UnifiedForecaster(f_fh, use_fuel_hat=True, family='blend', arch_mode='hourly',
                                       point_loss='huber', huber_delta=1.0, monotone=True,
                                       interval_mode='regime_resid_q')),
            ('14_r2_blend_reconciled', f_fh, d_fh,
             lambda: UnifiedForecaster(f_fh, daily_cols=d_fh, use_fuel_hat=True, family='blend',
                                       arch_mode='reconciled', reconcile_weight=0.35,
                                       point_loss='huber', huber_delta=1.0, monotone=True,
                                       interval_mode='regime_resid_q')),
            ('15_r2_blend_rec_oof_q', f_fh, d_fh,
             lambda: UnifiedForecaster(f_fh, daily_cols=d_fh, use_fuel_hat=True, family='blend',
                                       arch_mode='reconciled', reconcile_weight=0.35,
                                       point_loss='huber', huber_delta=1.0, monotone=True,
                                       interval_mode='oof_point_resid_q')),
        ])
    elif args.stage == 'all' and not has_cb:
        print("NOTE: catboost not installed in this .venv; skipping CatBoost/blend rows.\n"
              "      To include them, run `.venv/bin/pip install catboost` on a login node.",
              flush=True)

    full_rows, winter_rows = [], []
    oofs = {}
    t_start = time.time()

    for idx, (name, fcols, extra_req, factory) in enumerate(experiments):
        oof, rep, secs = cv.run_rolling_cv(
            df, n_train, fcols, factory, origins=origins,
            extra_required=extra_req, cqr_mode='sym_horizon',
            n_jobs=args.jobs, check_leakage=(idx in (0, 2)),
        )
        oofs[name] = oof
        row_fy = _flat_row(name, rep['full_year'], secs)
        row_fy['eve_ME'] = _evening_bias(oof)
        row_wi = _flat_row(name, rep['winter'], secs)
        full_rows.append(row_fy)
        winter_rows.append(row_wi)

        fy, wi = rep['full_year'], rep['winter']
        print(
            f"  [{idx + 1:2d}/{len(experiments)}] {name:24s} | "
            f"ALL MAE {fy['MAE']:.4f} RMSE {fy['RMSE']:.4f} F1 {fy['F1_ext']:.3f} "
            f"Wink {fy['Winkler']:.3f} cov {fy['coverage']:.3f} eveME {row_fy['eve_ME']:+.3f} | "
            f"WIN MAE {wi['MAE']:.4f} RMSE {wi['RMSE']:.4f} F1 {wi['F1_ext']:.3f} "
            f"Wink {wi['Winkler']:.3f} ({secs:.1f}s)",
            flush=True,
        )

    df_full = pd.DataFrame(full_rows)
    df_winter = pd.DataFrame(winter_rows)
    df_full.to_csv(os.path.join(out_dir, 'scoreboard_full_year.csv'), index=False)
    df_winter.to_csv(os.path.join(out_dir, 'scoreboard_winter.csv'), index=False)

    # Save best-MAE and best-Winkler OOFs for inspection & plots
    best_mae = df_full.sort_values('MAE').iloc[0]['experiment']
    best_wink = df_full.sort_values('Winkler').iloc[0]['experiment']
    oofs[best_mae].to_csv(os.path.join(out_dir, f'oof_{best_mae}.csv'), index=False)
    if best_wink != best_mae:
        oofs[best_wink].to_csv(os.path.join(out_dir, f'oof_{best_wink}.csv'), index=False)

    # Step G: CQR calibration ablation on best overall model
    cqr_modes = ['raw', 'sym_horizon', 'asym_horizon', 'asym_regime', 'asym_horizon_winter', 'rolling_asym']
    cqr_rows = []
    for mode in cqr_modes:
        cal_oof = intervals.cross_fit_cqr(oofs[best_mae], mode=mode, n_blocks=5, alpha=C.PI_ALPHA)
        rep = metrics.dual_report(cal_oof, alpha=C.PI_ALPHA)
        cqr_rows.append({
            'cqr_mode': mode,
            'ALL_Wink': rep['full_year']['Winkler'],
            'ALL_Wink_d1': rep['full_year']['Winkler_d1'],
            'ALL_Wink_d2': rep['full_year']['Winkler_d2'],
            'ALL_cov': rep['full_year']['coverage'],
            'ALL_miss_lo': rep['full_year']['miss_lo'],
            'ALL_miss_hi': rep['full_year']['miss_hi'],
            'ALL_width': rep['full_year']['PI_width'],
            'WIN_Wink': rep['winter']['Winkler'],
            'WIN_cov': rep['winter']['coverage'],
            'WIN_width': rep['winter']['PI_width'],
        })
    df_cqr = pd.DataFrame(cqr_rows)
    df_cqr.to_csv(os.path.join(out_dir, 'cqr_ablation.csv'), index=False)

    with pd.option_context('display.width', 240, 'display.max_columns', 25):
        print(f"\n=== FULL-YEAR 52-WINDOW ROLLING CV ({len(origins) * 48} hours) ===")
        print(df_full.round(4).to_string(index=False))
        print(f"\n=== WINTER-MATCHED SUBSET (Weeks 53-62 & 96-104) ===")
        print(df_winter.round(4).to_string(index=False))
        print(f"\n=== CQR CALIBRATION ABLATION ON [{best_mae}] ===")
        print(df_cqr.round(4).to_string(index=False))

    print(f"\nAll outputs saved to {out_dir}/  (total {(time.time() - t_start) / 60:.1f} min)")


if __name__ == '__main__':
    main()
