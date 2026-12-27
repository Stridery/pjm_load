"""Plot the train/val learning curves written during training, to check for overfitting.

    python scripts/comp_curves.py                  # comp/runs/baseline + comp/runs/prob
    python scripts/comp_curves.py --run smoke

Reads every history.csv (nets: per epoch; trees: per boosting round, mean over the 48 step-
boosters) and every history_seed*.csv (ProbGF), and writes one figure, curves.png, beside the
scoreboard: per model, train vs val MAE in lmp units, with the kept (best-val) epoch marked.
Also prints a table: best epoch / round, where training stopped, and train vs val MAE there.

Read the shapes, not the levels: the validation window (last 70 days) is calmer than the
training years, so val MAE sits below train MAE for every model. Overfitting shows as val
MAE turning up while train MAE keeps falling.
"""

# Entry points live in scripts/ but import from the repo root.
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent))

import argparse
import glob
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from comp import config as C
from comp.runner import ORDER


def _load(run_root, run, prob_run):
    out = []
    for name in ORDER:
        p = os.path.join(run_root, run, name, 'history.csv')
        if os.path.exists(p):
            out.append((name, pd.read_csv(p)))
    for d in sorted(glob.glob(os.path.join(run_root, prob_run, '*'))):
        files = sorted(glob.glob(os.path.join(d, 'history_seed*.csv')))
        if files:
            h = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
            out.append((os.path.basename(d), h.rename(columns={
                'train_mae_median': 'train_mae', 'val_mae_median': 'val_mae'})))
    return out


def _summary(name, h):
    rows = []
    if 'round' in h:                                           # trees: no early stopping
        i = h['val_mae'].idxmin()
        last = h.iloc[-1]
        rows.append({'model': name, 'seed': '', 'x': 'round', 'best': int(h.loc[i, 'round']),
                     'stopped': int(last['round']), 'train_mae_best': h.loc[i, 'train_mae'],
                     'val_mae_best': h.loc[i, 'val_mae'], 'val_mae_last': last['val_mae']})
        return rows
    for seed, g in h.groupby('seed'):
        b = g[g['best']].iloc[-1]
        rows.append({'model': name, 'seed': seed, 'x': 'epoch', 'best': int(b['epoch']),
                     'stopped': int(g['epoch'].max()), 'train_mae_best': b['train_mae'],
                     'val_mae_best': b['val_mae'], 'val_mae_last': g['val_mae'].iloc[-1]})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='baseline')
    ap.add_argument('--prob-run', default='prob')
    args = ap.parse_args()

    hs = _load(C.RUN_ROOT, args.run, args.prob_run)
    if not hs:
        raise SystemExit(f"No history files under {C.RUN_ROOT}/{args.run}")
    ncol = 4
    nrow = int(np.ceil(len(hs) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.0 * nrow), squeeze=False)
    rows = []
    for ax, (name, h) in zip(axes.flat, hs):
        rows += _summary(name, h)
        xk = 'round' if 'round' in h else 'epoch'
        groups = [(None, h)] if xk == 'round' else list(h.groupby('seed'))
        for j, (seed, g) in enumerate(groups):
            lab = '' if seed is None or len(groups) == 1 else f' s{seed}'
            a = 1.0 if len(groups) == 1 else 0.55
            ax.plot(g[xk], g['train_mae'], color='#1f77b4', alpha=a, lw=1.2,
                    label='train' if j == 0 else None)
            ax.plot(g[xk], g['val_mae'], color='#d62728', alpha=a, lw=1.2,
                    label='val' if j == 0 else None)
            if xk == 'epoch':
                b = g[g['best']].iloc[-1]
                ax.axvline(b['epoch'], color='grey', ls=':', lw=0.8)
            else:
                ax.axvline(g.loc[g['val_mae'].idxmin(), 'round'], color='grey', ls=':', lw=0.8)
        ax.set_title(name, fontsize=10)
        ax.set_xlabel(xk, fontsize=8)
        ax.set_ylabel('MAE (lmp)', fontsize=8)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=7, frameon=False)
    for ax in list(axes.flat)[len(hs):]:
        ax.axis('off')
    fig.suptitle('Train vs val MAE per epoch / boosting round (dotted: kept checkpoint; '
                 'trees: best round, no early stopping)', fontsize=10)
    fig.tight_layout()
    path = os.path.join(C.RUN_ROOT, args.run, 'curves.png')
    fig.savefig(path, dpi=110)

    t = pd.DataFrame(rows)
    with pd.option_context('display.width', 200):
        print(t.round(4).to_string(index=False))
    print(f"\nSaved {path}")


if __name__ == '__main__':
    main()
