"""Run models in parallel worker processes: `jobs` at a time, `threads` cores each.

Why processes with few threads rather than one process with all of them: these nets are small
(batch 32, ~0.1-0.8M parameters) and scale badly across threads. Measured per epoch on this
node, LSTM: 43 s at 1 thread, 27 s at 2, 18 s at 4, 13 s at 8 -- so eight threads buy 3.4x,
not 8x, and running several models side by side uses the cores far better.

Models are started longest-first so the slowest (LSTM) is never the one left queued at the end.
Each model's own output goes to {run_dir}/{model}/train.log and its per-epoch (or per-round)
train/val curves to {run_dir}/{model}/history.csv; the parent prints one line per
finished model. Nothing outside run_dir is written.
"""

import contextlib
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import joblib
import numpy as np

from comp import config as C
from comp import data, features, intervals, metrics, submit

# Rough cost rank, longest first (measured epoch times / booster fits on 8 cores).
ORDER = ['lstm', 'lstm_residual', 'xgboost', 'xgboost_residual', 'transformer',
         'transformer_residual', 'archformer', 'archformer_residual', 'lightgbm',
         'lightgbm_residual', 'mstnn', 'mstnn_residual']


def prepare():
    """Everything a model needs, built from the CSVs. Cheap (a few seconds)."""
    test_csv = data.default_test_csv()
    df, n_train = data.load(test_csv=test_csv)
    cuts = features.cutoffs(n_train)
    scaler = features.fit_scaler(df, features.val_start(n_train))
    allx = features.build(df, cuts, scaler)
    tr_pos, va_pos = features.split(cuts, n_train)
    return {'df': df, 'n_train': n_train, 'scaler': scaler,
            'tr': features.subset(allx, tr_pos), 'va': features.subset(allx, va_pos),
            'sub': features.build(df, [n_train], scaler) if test_csv else None,
            'shape3': allx['X3'].shape, 'shape2': allx['X2'].shape}


def apply_overrides(ov):
    """Run-time overrides. Applied in EVERY process: a worker re-imports comp.config and would
    otherwise see the file's defaults."""
    if ov.get('epochs'):
        for p in C.NET_PARAMS.values():
            p['epochs'] = ov['epochs']
    if ov.get('n_estimators'):
        C.XGB_PARAMS['n_estimators'] = C.LGBM_PARAMS['n_estimators'] = ov['n_estimators']


def run_model(name, P, run_dir, threads):
    """Fit one model, score it on validation, save everything. Returns its scoreboard row."""
    import torch
    from comp.models import make
    torch.set_num_threads(threads)

    va = P['va']
    t0 = time.time()
    m = make(name, P['scaler']).fit(P['tr'], va, workers=threads)
    secs = time.time() - t0
    pred = m.predict(va)
    lo, hi = intervals.cross_fit(va['y'], pred)
    row = {'model': name, **metrics.score(va['y'], pred, va['past'], lo, hi), 'train_s': secs}

    out = os.path.join(run_dir, name)
    m.save(out)
    np.savez(os.path.join(out, 'val_pred.npz'), y=va['y'], pred=pred, lo=lo, hi=hi, cut=va['cut'])
    with open(os.path.join(out, 'metrics.json'), 'w') as f:
        json.dump(row, f, indent=2)
    write_history(m, out)
    if P['sub'] is not None:
        p_sub = m.predict(P['sub'])[0]
        l_sub, h_sub = intervals.apply(p_sub, intervals.calibrate(va['y'], pred))
        submit.write(os.path.join(out, 'submission.csv'), P['df'], P['n_train'], p_sub, l_sub, h_sub)
    return row


def write_history(m, out):
    """history.csv: one row per epoch (nets; per seed) or per boosting round (trees, mean over
    the 48 step-boosters). Trees also get history_steps.npz, the (48, rounds) curves per step."""
    import pandas as pd
    if getattr(m, 'history', None):
        pd.DataFrame(m.history).to_csv(os.path.join(out, 'history.csv'), index=False)
    if getattr(m, 'curves', None):
        np.savez(os.path.join(out, 'history_steps.npz'), **m.curves)


# --- worker side -----------------------------------------------------------------------------

_P = None


def _init(ov):
    global _P
    import comp  # noqa: F401  (pins PJM_DATASET before src.config is imported)
    apply_overrides(ov)
    _P = prepare()


def _task(name, run_dir, threads):
    out = os.path.join(run_dir, name)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, 'train.log'), 'w', buffering=1) as log, \
            contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        return run_model(name, _P, run_dir, threads)


def run_all(names, run_dir, jobs, threads, overrides):
    """Run `names` (already ordered) on a pool of `jobs` spawned workers; yield rows as they land."""
    ctx = mp.get_context('spawn')      # fresh interpreters: no inherited torch/OpenMP state
    with ProcessPoolExecutor(max_workers=jobs, mp_context=ctx, initializer=_init,
                             initargs=(overrides,)) as ex:
        futs = {ex.submit(_task, n, run_dir, threads): n for n in names}
        for f in as_completed(futs):
            name = futs[f]
            try:
                yield name, f.result(), None
            except Exception as e:           # one failed model must not take the others down
                yield name, None, e


def save_scaler(P, run_dir):
    joblib.dump(P['scaler'], os.path.join(run_dir, 'scaler.pkl'))
