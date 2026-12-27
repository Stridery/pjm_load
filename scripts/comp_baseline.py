"""Competition baseline: train the twelve models on the challenge data, score them on validation.

    python scripts/comp_baseline.py                                  # all 12, 4 at a time x 2 threads
    python scripts/comp_baseline.py --jobs 2                         # 2 at a time x 4 threads
    python scripts/comp_baseline.py --models xgboost,lstm_residual
    python scripts/comp_baseline.py --resume                         # skip models already scored
    python scripts/comp_baseline.py --run smoke --epochs 2 --n-estimators 20   # plumbing check

Writes comp/runs/{run}/: one folder per model (model.pkl, val_pred.npz, metrics.json,
train.log, history.csv with the per-epoch / per-round train and val curves; trees also
history_steps.npz), the scoreboard (scoreboard.csv), and, when data/comp/raw/test.csv exists, one
submission per model. Nothing outside comp/runs/ is written.
"""

# Entry points live in scripts/ but import from the repo root.
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent))

import argparse
import json
import os
import time

import pandas as pd

import comp  # noqa: F401  (pins PJM_DATASET before src.config is imported)
from comp import config as C
from comp import intervals, metrics, runner

COLS = ['model', 'MAE', 'RMSE', 'ME', 'MAE_d1', 'MAE_d2', 'F1_ext', 'n_ext', 'Winkler',
        'coverage', 'PI_width', 'train_s']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', default=','.join(C.MODELS), help='comma-separated, default all 12')
    ap.add_argument('--run', default='baseline', help='output folder under comp/runs/')
    ap.add_argument('--jobs', type=int, default=4, help='models trained at the same time')
    ap.add_argument('--threads', type=int,
                    help='cores per model (default: available cores // jobs)')
    ap.add_argument('--resume', action='store_true', help='reuse models that have metrics.json')
    ap.add_argument('--epochs', type=int, help="override every net's epoch cap (smoke tests)")
    ap.add_argument('--n-estimators', type=int, help="override both boosters' tree count")
    args = ap.parse_args()

    names = [m.strip() for m in args.models.split(',') if m.strip()]
    unknown = set(names) - set(C.MODELS)
    if unknown:
        raise SystemExit(f"Unknown model(s) {sorted(unknown)}. Valid: {C.MODELS}")
    names = [n for n in runner.ORDER if n in names]          # longest first
    cores = len(os.sched_getaffinity(0))
    threads = args.threads or max(1, cores // args.jobs)
    overrides = {'epochs': args.epochs, 'n_estimators': args.n_estimators}
    runner.apply_overrides(overrides)

    run_dir = os.path.join(C.RUN_ROOT, args.run)
    os.makedirs(run_dir, exist_ok=True)

    P = runner.prepare()
    runner.save_scaler(P, run_dir)
    va = P['va']
    print(f"Data: {P['n_train']} h = {P['n_train'] // 24} days | samples: {len(P['tr']['y'])} "
          f"train, {len(va['y'])} val (last {C.VAL_DAYS} days) | 3D {P['shape3']}, "
          f"2D {P['shape2']}" + (" | test.csv found: writing submissions" if P['sub'] else ""))

    rows = []
    lo, hi = intervals.cross_fit(va['y'], va['base'])
    rows.append({'model': 'naive_7d_hourly',
                 **metrics.score(va['y'], va['base'], va['past'], lo, hi), 'train_s': 0.0})

    todo = []
    for n in names:
        mj = os.path.join(run_dir, n, 'metrics.json')
        if args.resume and os.path.exists(mj):
            with open(mj) as f:
                rows.append(json.load(f))
            print(f"  reused   {n}")
        else:
            todo.append(n)

    print(f"Training {len(todo)} model(s): {args.jobs} at a time x {threads} thread(s) "
          f"on {cores} cores. Per-model logs: {run_dir}/<model>/train.log")
    t0 = time.time()
    failed = []
    for name, row, err in runner.run_all(todo, run_dir, args.jobs, threads, overrides):
        el = (time.time() - t0) / 60
        if err is not None:
            failed.append(name)
            print(f"  FAILED   {name} after {el:.1f} min: {err!r}  (see {run_dir}/{name}/train.log)")
            continue
        rows.append(row)
        print(f"  done     {name:22s} MAE {row['MAE']:.4f}  RMSE {row['RMSE']:.4f}  "
              f"F1_ext {row['F1_ext']:.3f}  Winkler {row['Winkler']:.3f}  "
              f"cov {row['coverage']:.2f}  ({row['train_s'] / 60:.1f} min, at {el:.1f} min)",
              flush=True)

    board = pd.DataFrame(rows).sort_values('MAE').reset_index(drop=True)
    board.to_csv(os.path.join(run_dir, 'scoreboard.csv'), index=False)
    with pd.option_context('display.width', 200, 'display.max_columns', 20):
        print(f"\n=== Validation scoreboard ({len(va['y'])} days) ===")
        print(board[COLS].round(4).to_string(index=False))
    print(f"\nSaved to {run_dir}/  (total {(time.time() - t0) / 60:.1f} min)")
    if failed:
        raise SystemExit(f"{len(failed)} model(s) failed: {failed}")


if __name__ == '__main__':
    main()
