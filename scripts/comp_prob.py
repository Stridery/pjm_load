"""Interval model for the challenge: ProbGARCHFormer, sigma-scaled mode + per-step conformal
alignment (comp/prob.py; Chapter 3 Sec. 4.2 and Sec. 12).

    python scripts/comp_prob.py                         # residual target, 5 seeds in parallel
    python scripts/comp_prob.py --variant direct
    python scripts/comp_prob.py --seeds 42 --epochs 2 --run prob_smoke    # plumbing check

Writes comp/runs/{run}/{probgf_residual|probgf}/: one model per seed (seed{N}.pkl), its
per-epoch train/val curves (history_seed{N}.csv), val_pred.npz, metrics.json, and
submission.csv when data/comp/raw/test.csv exists.

Validation is used three ways, as in the paper: early stopping (pinball), the conformal
delta_h, and the reported scores. The aligned scores are therefore CROSS-FITTED: each half of
the validation days is aligned with deltas fitted on the other half, so the reported post-
alignment coverage and Winkler are out-of-sample. The submission uses deltas from all of it.
"""

# Entry points live in scripts/ but import from the repo root.
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent))

import argparse
import contextlib
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import comp  # noqa: F401  (pins PJM_DATASET before src.config is imported)
from comp import config as C
from comp import metrics, prob, runner, submit

_P = None


def _init(epochs):
    global _P
    import comp  # noqa: F401
    if epochs:
        C.ARCHFORMER_PARAMS['epochs'] = epochs
    _P = runner.prepare()


def _member(seed, residual, threads, out_dir):
    import torch
    torch.set_num_threads(threads)
    m = prob.ProbGF(_P['scaler'], residual=residual, seed=seed)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f'seed{seed}.log'), 'w', buffering=1) as log, \
            contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        m.fit(_P['tr'], _P['va'])
    m.save(os.path.join(out_dir, f'seed{seed}.pkl'))
    import pandas as pd
    pd.DataFrame(m.history).to_csv(os.path.join(out_dir, f'history_seed{seed}.csv'), index=False)
    return {'seed': seed, 'best_epoch': m.best_epoch, 'val': m.predict(_P['va']),
            'sub': m.predict(_P['sub']) if _P['sub'] is not None else None}


def _interval_scores(y, q, past):
    """Challenge metrics on the median + interval, plus the paper's pinball / PICP / MPIW."""
    s = metrics.score(y, q[..., 1], past, q[..., 0], q[..., -1])
    s['pinball'] = prob.pinball_np(q, y)
    return s


def _crossfit_align(y, q):
    """Each half of the validation days aligned with deltas fitted on the other half."""
    n = len(y)
    halves = (np.arange(n) < n // 2), (np.arange(n) >= n // 2)
    out = q.copy()
    for this, other in (halves, halves[::-1]):
        d = prob.fit_delta(q[other, :, 0], q[other, :, -1], y[other])
        out[this] = prob.align(q[this], d)
    return out


def _spearman(a, b):
    from scipy.stats import spearmanr
    return float(spearmanr(np.ravel(a), np.ravel(b)).correlation)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', choices=('residual', 'direct'), default='residual')
    ap.add_argument('--seeds', default='42,43,44,45,46')
    ap.add_argument('--run', default='prob')
    ap.add_argument('--jobs', type=int, help='seeds trained at once (default: all, capped by cores)')
    ap.add_argument('--epochs', type=int, help='override the epoch cap (smoke tests)')
    args = ap.parse_args()

    residual = args.variant == 'residual'
    name = 'probgf_residual' if residual else 'probgf'
    seeds = [int(s) for s in args.seeds.split(',') if s.strip()]
    cores = len(os.sched_getaffinity(0))
    jobs = args.jobs or min(len(seeds), cores)
    threads = max(1, cores // jobs)
    out_dir = os.path.join(C.RUN_ROOT, args.run, name)
    os.makedirs(out_dir, exist_ok=True)

    P = runner.prepare()
    va = P['va']
    y, past = va['y'], va['past']
    print(f"{name}: {len(seeds)} seed(s) {seeds}, {jobs} at a time x {threads} thread(s) | "
          f"{len(P['tr']['y'])} train / {len(y)} val days | logs: {out_dir}/seed*.log")

    t0 = time.time()
    with ProcessPoolExecutor(jobs, mp_context=mp.get_context('spawn'), initializer=_init,
                             initargs=(args.epochs,)) as ex:
        members = list(ex.map(_member, seeds, [residual] * len(seeds), [threads] * len(seeds),
                              [out_dir] * len(seeds)))
    print(f"trained in {(time.time() - t0) / 60:.1f} min; best epochs "
          f"{[m['best_epoch'] for m in members]}")

    ens = prob.ensemble([m['val'] for m in members])
    q = ens['q']

    # --- scores -------------------------------------------------------------------------
    rows = {}
    for m in members:
        rows[f"seed {m['seed']} raw"] = _interval_scores(y, m['val']['q'], past)
        rows[f"seed {m['seed']} aligned (cross-fit)"] = _interval_scores(
            y, _crossfit_align(y, m['val']['q']), past)
    rows['ENSEMBLE raw'] = _interval_scores(y, q, past)
    q_cf = _crossfit_align(y, q)
    rows['ENSEMBLE aligned (cross-fit)'] = _interval_scores(y, q_cf, past)

    delta = prob.fit_delta(q[..., 0], q[..., -1], y)          # all of validation: for submission
    abs_err = np.abs(y - q[..., 1])
    diag = {
        'multipliers_m': [float(v) for v in ens['m']],
        'delta_mean': float(delta.mean()), 'delta_min': float(delta.min()),
        'delta_max': float(delta.max()),
        'sigma_min': float(ens['sigma'].min()), 'sigma_median': float(np.median(ens['sigma'])),
        'sigma_max': float(ens['sigma'].max()),
        'spearman_sigma_abs_err': _spearman(ens['sigma'], abs_err),
        'spearman_sigma_abs_err_within_step': float(np.nanmean(
            [_spearman(ens['sigma'][:, h], abs_err[:, h]) for h in range(C.HORIZON)])),
        'MAE_mu': float(np.mean(np.abs(y - ens['mu']))),
        'best_epochs': [m['best_epoch'] for m in members],
    }

    cols = ['MAE', 'RMSE', 'F1_ext', 'pinball', 'coverage', 'PI_width', 'Winkler']
    print(f"\n=== {name} on validation ({len(y)} days); point = median ===")
    print(f"{'':34s}" + ''.join(f'{c:>10s}' for c in cols))
    for k, s in rows.items():
        print(f"{k:34s}" + ''.join(f'{s[c]:10.4f}' for c in cols))
    ref = os.path.join(C.RUN_ROOT, 'baseline', 'archformer_residual', 'metrics.json')
    if os.path.exists(ref):
        with open(ref) as f:
            r = json.load(f)
        print(f"{'ref: archformer_residual (baseline)':34s}" + ''.join(
            f"{r.get(c, float('nan')):10.4f}" for c in cols))
    print("\ndiagnostics:")
    for k, v in diag.items():
        print(f"  {k:36s} {np.round(v, 4) if not isinstance(v, list) else np.round(v, 4).tolist()}")

    np.savez(os.path.join(out_dir, 'val_pred.npz'), y=y, q=q, q_aligned_crossfit=q_cf,
             mu=ens['mu'], sigma=ens['sigma'], delta=delta, cut=va['cut'])
    with open(os.path.join(out_dir, 'metrics.json'), 'w') as f:
        json.dump({'model': name, 'seeds': seeds, 'scores': rows, 'diagnostics': diag}, f, indent=2)

    if P['sub'] is not None:
        qs = prob.align(prob.ensemble([m['sub'] for m in members])['q'], delta)[0]
        submit.write(os.path.join(out_dir, 'submission.csv'), P['df'], P['n_train'],
                     qs[:, 1], qs[:, 0], qs[:, -1])
        print(f"submission written: {out_dir}/submission.csv")
    print(f"\nSaved to {out_dir}/")


if __name__ == '__main__':
    main()
