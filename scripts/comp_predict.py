"""Production inference script for the 4 sequential weekly competition tasks.

    python scripts/comp_predict.py \
        --train data/comp/raw/train.csv \
        --test data/comp/raw/test.csv \
        --out comp/runs/submission_task1.csv
"""

import sys as _sys
import pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent))

import argparse
import os
import pandas as pd

from comp import config as C
from comp import cv, data, features as F, intervals, submit
from comp.models import CAISOForecaster


def make_production_model(target_mode='hybrid', regime_split=False, half_life_days=180,
                          reconcile_weight=0.25, interval_mode='oof_point_resid_q'):
    return CAISOForecaster(
        feature_cols=C.CORE_FEATURES_R3,
        target_mode=target_mode,
        hybrid_delta_weight=0.5,
        regime_split=regime_split,
        huber_delta=1.8,
        monotone=True,
        half_life_days=half_life_days,
        reconcile_weight=reconcile_weight,
        interval_mode=interval_mode,
        threads=1,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train', default=C.TRAIN_CSV)
    ap.add_argument('--test', default=C.TEST_CSV)
    ap.add_argument('--out', default=os.path.join(C.RUN_ROOT, 'submission.csv'))
    ap.add_argument('--target-mode', default='hybrid', choices=('raw', 'delta7d', 'hybrid'))
    ap.add_argument('--regime-split', action='store_true')
    ap.add_argument('--half-life', type=float, default=180.0)
    ap.add_argument('--reconcile-weight', type=float, default=0.25)
    ap.add_argument('--interval-mode', default='oof_point_resid_q',
                    choices=('regime_resid_q', 'oof_point_resid_q'))
    ap.add_argument('--cqr-mode', default='sym_horizon',
                    choices=('raw', 'sym_horizon', 'asym_horizon', 'asym_regime',
                             'asym_horizon_winter', 'rolling_asym'))
    ap.add_argument('--jobs', type=int, default=None)
    args = ap.parse_args()

    if not os.path.exists(args.test):
        raise SystemExit(f"Test CSV not found: {args.test}")

    fcols = C.CORE_FEATURES_R3
    dcols = C.DAILY_LEVEL_FEATURES if args.reconcile_weight > 0 else ()

    df, n_train, stats = data.load(train_csv=args.train, test_csv=args.test, clean_solar=True)
    print(f"Loaded train ({n_train} h) + test (48 h) | solar cleaning: {stats}")

    factory = lambda: make_production_model(
        args.target_mode, args.regime_split, args.half_life, args.reconcile_weight, args.interval_mode
    )

    # Step 1: Fit CQR calibrator strictly on historical Rolling Origin OOF
    df_tr_only = df.iloc[:n_train].copy()
    oof_cal, rep, secs = cv.run_rolling_cv(
        df_tr_only, n_train, fcols, factory, extra_required=dcols,
        cqr_mode=args.cqr_mode, n_jobs=args.jobs, check_leakage=True,
    )
    print(f"Rolling CV ({secs:.1f}s) | ALL MAE={rep['full_year']['MAE']:.4f} "
          f"RMSE={rep['full_year']['RMSE']:.4f} F1={rep['full_year']['F1_ext']:.3f} "
          f"Wink={rep['full_year']['Winkler']:.3f} cov={rep['full_year']['coverage']:.3f} | "
          f"JF MAE={rep['jan_feb']['MAE']:.4f} Wink={rep['jan_feb']['Winkler']:.3f}")

    cal_df = oof_cal
    if args.cqr_mode == 'rolling_asym':
        recent_origins = sorted(oof_cal['origin_t'].unique())[-24:]
        cal_df = oof_cal[oof_cal['origin_t'].isin(recent_origins)]
    calibrator = intervals.NormalizedCQR(mode=args.cqr_mode, alpha=C.PI_ALPHA).fit(cal_df)
    print(f"Fitted CQR ({args.cqr_mode}) params: {calibrator.params}")

    # Step 2: Fit full Day+1 and Day+2 models on all n_train rows and predict 48h test
    pred_parts = []
    for d in C.HORIZONS:
        base_d = F.build_base_horizon_frame(df, d)
        tr_d, te_d = F.build_fold_data(base_d, d, n_train, fcols, extra_required=dcols)
        m = factory()
        m.threads = max(1, min(os.cpu_count() or 4, 16))
        m.fit(tr_d)
        p = m.predict(te_d)
        pred_parts.append(pd.DataFrame({
            't': te_d['t'].to_numpy(dtype='int64'),
            'hour': te_d['hour'].to_numpy(dtype='int64'),
            'horizon_day': d,
            'pred': p['point'],
            'q05': p['q05'],
            'q95': p['q95'],
        }))
    pred_df = pd.concat(pred_parts, ignore_index=True).sort_values('t').reset_index(drop=True)
    lo, hi = calibrator.apply(pred_df)

    sub = submit.write(args.out, df, n_train, pred_df['pred'].to_numpy(), lo, hi)
    print(f"\nValidated submission written to {args.out} ({len(sub)} rows):")
    print(sub.head(6).to_string(index=False))
    print("...")
    print(sub.tail(4).to_string(index=False))


if __name__ == '__main__':
    main()
