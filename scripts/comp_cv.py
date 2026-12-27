"""Round-3 Streamlined CAISO + Mid-Jan-to-Mid-Feb Rolling Origin CV Ablation Suite.

9 lean, high-signal LightGBM experiments (~5-8 min total on PACE 16 CPUs) with 3-tier reporting:
  1. Full-Year 52 weekly origins (2,496 h)
  2. Exact Mid-Jan to Mid-Feb target season (Weeks 53-57 & 103-104; 336 h)
  3. Extended Winter (Weeks 53-60 & 98-104; 720 h)

Usage:
    python scripts/comp_cv.py --run ablation_r3 --jobs 16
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
from comp.models import CAISOForecaster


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
    ap.add_argument('--stage', default='all')   # kept for CLI compatibility with sbatch
    ap.add_argument('--run', default='ablation_r3')
    ap.add_argument('--jobs', type=int, default=None)
    args = ap.parse_args()

    out_dir = os.path.join(C.RUN_ROOT, args.run)
    os.makedirs(out_dir, exist_ok=True)

    df, n_train, clean_stats = data.load(clean_solar=True)
    origins = cv.rolling_origins(df, n_train)
    print(f"Dataset: {n_train} h ({n_train // 24} days) | Origins: {len(origins)} weekly windows "
          f"({len(origins) * 48} h) | jobs={args.jobs}")
    print(f"Solar cleaning stats: {clean_stats}", flush=True)

    f_r1 = C.CORE_FEATURES_R1
    f_r3 = C.CORE_FEATURES_R3
    d_cols = C.DAILY_LEVEL_FEATURES

    experiments = [
        # 1. Exact Round-1 champion anchor
        ('01_r1_raw_mono', f_r1, (),
         lambda: CAISOForecaster(f_r1, target_mode='raw', regime_split=False,
                                 huber_delta=1.8, monotone=True, half_life_days=None,
                                 reconcile_weight=0.0, interval_mode='regime_resid_q')),

        # 2. Pure A/B of the 7 surgical CAISO + 7d-delta features
        ('02_r3_raw_mono', f_r3, (),
         lambda: CAISOForecaster(f_r3, target_mode='raw', regime_split=False,
                                 huber_delta=1.8, monotone=True, half_life_days=None,
                                 reconcile_weight=0.0, interval_mode='regime_resid_q')),

        # 3. Exponential recency weighting (180d half-life) to kill Year-1 pre-BESS bias
        ('03_r3_raw_rec180', f_r3, (),
         lambda: CAISOForecaster(f_r3, target_mode='raw', regime_split=False,
                                 huber_delta=1.8, monotone=True, half_life_days=180,
                                 reconcile_weight=0.0, interval_mode='regime_resid_q')),

        # 4. NEW: Supply-Curve 7d-Residual Delta Model (lmp - lmp_7d_same_hr_mean)
        ('04_r3_delta7d', f_r3, (),
         lambda: CAISOForecaster(f_r3, target_mode='delta7d', regime_split=False,
                                 huber_delta=1.8, monotone=True, half_life_days=None,
                                 reconcile_weight=0.0, interval_mode='regime_resid_q')),

        # 5. Supply-Curve 7d-Residual Delta + 180d recency weighting
        ('05_r3_delta7d_rec180', f_r3, (),
         lambda: CAISOForecaster(f_r3, target_mode='delta7d', regime_split=False,
                                 huber_delta=1.8, monotone=True, half_life_days=180,
                                 reconcile_weight=0.0, interval_mode='regime_resid_q')),

        # 6. 3-Regime Separate LightGBMs (Overnight / Daytime Solar / Evening Peak) on Raw
        ('06_r3_regime3_raw', f_r3, (),
         lambda: CAISOForecaster(f_r3, target_mode='raw', regime_split=True,
                                 huber_delta=1.8, monotone=True, half_life_days=180,
                                 reconcile_weight=0.0, interval_mode='regime_resid_q')),

        # 7. 3-Regime Separate LightGBMs on 7d-Residual Delta
        ('07_r3_regime3_delta7d', f_r3, (),
         lambda: CAISOForecaster(f_r3, target_mode='delta7d', regime_split=True,
                                 huber_delta=1.8, monotone=True, half_life_days=180,
                                 reconcile_weight=0.0, interval_mode='regime_resid_q')),

        # 8. Clean 2-Head Hybrid (50% Raw + 50% Delta7d, rec180) + Daily Reconciliation (w=0.25)
        ('08_r3_hybrid_rec', f_r3, d_cols,
         lambda: CAISOForecaster(f_r3, target_mode='hybrid', hybrid_delta_weight=0.5,
                                 regime_split=False, huber_delta=1.8, monotone=True,
                                 half_life_days=180, reconcile_weight=0.25,
                                 interval_mode='regime_resid_q')),

        # 9. Best Hybrid + True OOF Point-Residual Quantiles
        ('09_r3_hybrid_oof_q', f_r3, d_cols,
         lambda: CAISOForecaster(f_r3, target_mode='hybrid', hybrid_delta_weight=0.5,
                                 regime_split=False, huber_delta=1.8, monotone=True,
                                 half_life_days=180, reconcile_weight=0.25,
                                 interval_mode='oof_point_resid_q')),
    ]

    full_rows, jf_rows, winter_rows = [], [], []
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
        row_jf = _flat_row(name, rep['jan_feb'], secs)
        row_wi = _flat_row(name, rep['winter'], secs)
        full_rows.append(row_fy)
        jf_rows.append(row_jf)
        winter_rows.append(row_wi)

        fy, jf, wi = rep['full_year'], rep['jan_feb'], rep['winter']
        print(
            f"  [{idx + 1}/{len(experiments)}] {name:22s} | "
            f"ALL MAE {fy['MAE']:.4f} RMSE {fy['RMSE']:.4f} F1 {fy['F1_ext']:.3f} Wink {fy['Winkler']:.3f} eveME {row_fy['eve_ME']:+.3f} | "
            f"JF MAE {jf['MAE']:.4f} ME {jf['ME']:+.3f} Wink {jf['Winkler']:.3f} | "
            f"WIN MAE {wi['MAE']:.4f} F1 {wi['F1_ext']:.3f} Wink {wi['Winkler']:.3f} ({secs:.1f}s)",
            flush=True,
        )

    df_full = pd.DataFrame(full_rows)
    df_jf = pd.DataFrame(jf_rows)
    df_winter = pd.DataFrame(winter_rows)
    df_full.to_csv(os.path.join(out_dir, 'scoreboard_full_year.csv'), index=False)
    df_jf.to_csv(os.path.join(out_dir, 'scoreboard_jan_feb.csv'), index=False)
    df_winter.to_csv(os.path.join(out_dir, 'scoreboard_winter.csv'), index=False)

    best_mae = df_full.sort_values('MAE').iloc[0]['experiment']
    best_wink = df_full.sort_values('Winkler').iloc[0]['experiment']
    for nm in dict.fromkeys([best_mae, best_wink, '09_r3_hybrid_oof_q']):
        oofs[nm].to_csv(os.path.join(out_dir, f'oof_{nm}.csv'), index=False)

    # CQR calibration ablation on both best-MAE and 09_r3_hybrid_oof_q
    cqr_modes = ['raw', 'sym_horizon', 'asym_horizon', 'asym_regime', 'asym_horizon_winter', 'rolling_asym']
    cqr_rows = []
    for target_nm in dict.fromkeys([best_mae, '09_r3_hybrid_oof_q']):
        for mode in cqr_modes:
            cal_oof = intervals.cross_fit_cqr(oofs[target_nm], mode=mode, n_blocks=5, alpha=C.PI_ALPHA)
            rep = metrics.dual_report(cal_oof, alpha=C.PI_ALPHA)
            cqr_rows.append({
                'model': target_nm,
                'cqr_mode': mode,
                'ALL_Wink': rep['full_year']['Winkler'],
                'ALL_cov': rep['full_year']['coverage'],
                'ALL_width': rep['full_year']['PI_width'],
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
        print(f"\n=== 2. EXACT MID-JAN TO MID-FEB TARGET SEASON (Weeks 53-57 & 103-104) ===")
        print(df_jf.round(4).to_string(index=False))
        print(f"\n=== 3. EXTENDED WINTER SUBSET (Weeks 53-60 & 98-104) ===")
        print(df_winter.round(4).to_string(index=False))
        print(f"\n=== 4. CQR CALIBRATION ABLATION ===")
        print(df_cqr.round(4).to_string(index=False))

    print(f"\nAll outputs saved to {out_dir}/  (total {(time.time() - t_start) / 60:.1f} min)")


if __name__ == '__main__':
    main()
