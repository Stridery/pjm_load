"""Phase-1 (Round 5) Controlled Systematic Backbone + Feature Pruning Ablation (PACE 16 CPUs).

9 clean, one-factor-at-a-time A/B experiments (~8-12 min on PACE 16 CPUs):
  01. Round-1 legacy anchor (`F0` 35 cols, single-tail `es=88%`, `regime_resid_q`)
  02. + Purged 5-Block CV Bagging + FREE OOF-Residual Bagged Lean Quantiles (same `F0`)
  03. + Feature Set `F1` (38 cols: adds fixed 5-block OOF `exog_hr_lag/ewm3d/ewm7d`)
  04. + Feature Set `F2` (45 cols: adds 7 clean SCUC block/lead/48h/BESS features)
  05. + Tuned LightGBM Capacity (`num_leaves=32, depth=6, min_child=25`) on `F2`
  06. + Per-Hour Median-MAD `asinh` VST (L2 in `asinh` space, median inverse) on `F2`
  07. + 50/50 Blend of `asinh` VST + `raw Huber(1.8)` on `F2`
  08. + Multi-Calibration-Window Ensembling `[120d, 270d, full]` (`Huber`)
  09. + Multi-Calibration-Window Ensembling `[120d, 270d, full]` (`asinh` VST)
  + Full 6-mode CQR ablation on the top-2 winners!

Reports 4 windows: Full-Year (52wk), Last-70d (Wk 95-104), Exact Jan-Feb, Extended Winter.
"""

import sys as _sys
import pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent))

import argparse
import os
import time
import warnings
import pandas as pd

warnings.filterwarnings('ignore', message=".*eval_set.*deprecated.*")

from comp import config as C
from comp import cv, data, intervals, metrics
from comp.models import Phase1Forecaster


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
    ap.add_argument('--run', default='ablation_r5_phase1')
    ap.add_argument('--jobs', type=int, default=None)
    args = ap.parse_args()

    out_dir = os.path.join(C.RUN_ROOT, args.run)
    os.makedirs(out_dir, exist_ok=True)

    df, n_train, clean_stats = data.load(clean_solar=True)
    origins = cv.rolling_origins(df, n_train)
    print(f"Dataset: {n_train} h ({n_train // 24} days) | Origins: {len(origins)} weekly windows "
          f"({len(origins) * 48} h) | jobs={args.jobs}")
    print(f"Solar cleaning stats: {clean_stats}", flush=True)

    f0, f1, f2 = C.FEATURES_F0, C.FEATURES_F1, C.FEATURES_F2
    q_lean = C.QUANTILE_FEATURES_LEAN

    experiments = [
        # 1. Exact Round-1 legacy anchor (single-tail es=88%, F0 35 cols)
        ('01_r1_legacy_es88', f0, f0,
         lambda: Phase1Forecaster(f0, quantile_cols=f0, bagging=False, target_mode='huber',
                                  preset='conservative', window_days=(None,))),

        # 2. Pure A/B: Purged 5-Block Bagging + FREE OOF Bagged Lean Quantiles (same F0!)
        ('02_p1_5blk_F0', f0, q_lean,
         lambda: Phase1Forecaster(f0, quantile_cols=q_lean, bagging=True, target_mode='huber',
                                  preset='conservative', window_days=(None,))),

        # 3. Pure A/B: F0 -> F1 (adds fixed 5-block OOF exog_hr_lag/ewm3d/ewm7d)
        ('03_p1_5blk_F1_ewm', f1, q_lean,
         lambda: Phase1Forecaster(f1, quantile_cols=q_lean, bagging=True, target_mode='huber',
                                  preset='conservative', window_days=(None,))),

        # 4. Pure A/B: F1 -> F2 (adds ONLY the 7 clean SCUC block/lead/48h/BESS features)
        ('04_p1_5blk_F2_scuc', f2, q_lean,
         lambda: Phase1Forecaster(f2, quantile_cols=q_lean, bagging=True, target_mode='huber',
                                  preset='conservative', window_days=(None,))),

        # 5. Pure A/B: Tuned LightGBM capacity (num_leaves=32, depth=6, min_child=25) on F2
        ('05_p1_F2_tuned', f2, q_lean,
         lambda: Phase1Forecaster(f2, quantile_cols=q_lean, bagging=True, target_mode='huber',
                                  preset='tuned', window_days=(None,))),

        # 6. Pure A/B: Per-Hour Median-MAD asinh VST (L2 in asinh space, exact median inverse)
        ('06_p1_F2_asinh', f2, q_lean,
         lambda: Phase1Forecaster(f2, quantile_cols=q_lean, bagging=True, target_mode='asinh',
                                  preset='tuned', window_days=(None,))),

        # 7. Pure A/B: 50/50 Blend of asinh VST + Huber(1.8)
        ('07_p1_F2_asinh_hub', f2, q_lean,
         lambda: Phase1Forecaster(f2, quantile_cols=q_lean, bagging=True,
                                  target_mode='asinh_huber_blend', preset='tuned',
                                  window_days=(None,))),

        # 8. Pure A/B: Multi-Calibration-Window Ensembling [120d, 270d, full] (Huber)
        ('08_p1_mwin_huber', f2, q_lean,
         lambda: Phase1Forecaster(f2, quantile_cols=q_lean, bagging=True, target_mode='huber',
                                  preset='tuned', window_days=(120, 270, None))),

        # 9. Pure A/B: Multi-Calibration-Window Ensembling [120d, 270d, full] (asinh VST)
        ('09_p1_mwin_asinh', f2, q_lean,
         lambda: Phase1Forecaster(f2, quantile_cols=q_lean, bagging=True, target_mode='asinh',
                                  preset='tuned', window_days=(120, 270, None))),
    ]

    full_rows, l70_rows, jf_rows, winter_rows = [], [], [], []
    oofs = {}
    t_start = time.time()

    for idx, (name, fcols, qcols, factory) in enumerate(experiments):
        oof, rep, secs = cv.run_rolling_cv(
            df, n_train, fcols, factory, origins=origins,
            extra_required=qcols, cqr_mode='asym_horizon',
            n_jobs=args.jobs, check_leakage=(idx in (0, 3)),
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
            f"  [{idx + 1}/{len(experiments)}] {name:20s} | "
            f"ALL MAE {fy['MAE']:.4f} RMSE {fy['RMSE']:.4f} F1 {fy['F1_ext']:.3f} Wink {fy['Winkler']:.3f} cov {fy['coverage']:.3f} eveME {row_fy['eve_ME']:+.3f} | "
            f"L70d {l70['MAE']:.4f} | JF MAE {jf['MAE']:.4f} Wink {jf['Winkler']:.3f} | "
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
    best_wink = df_full.sort_values('Winkler').iloc[0]['experiment']
    for nm in dict.fromkeys([best_mae, best_wink]):
        oofs[nm].to_csv(os.path.join(out_dir, f'oof_{nm}.csv'), index=False)

    cqr_modes = ['raw', 'sym_horizon', 'asym_horizon', 'asym_regime', 'asym_horizon_winter', 'rolling_asym']
    cqr_rows = []
    for target_nm in dict.fromkeys([best_mae, best_wink]):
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
