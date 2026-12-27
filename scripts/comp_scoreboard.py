"""Fold the interval model into the baseline scoreboard, with each model scored on its role.

    python scripts/comp_scoreboard.py

Roles in the submission: ARCHFormer supplies the point forecast, ProbGF (comp/prob.py) the 90 %
interval. So in comp/runs/baseline/scoreboard.csv
  * archformer, archformer_residual  keep only the point metrics (interval columns blanked);
  * probgf*                          one row per comp/runs/prob/<name>/metrics.json, with only the
                                     interval metrics (5-seed ensemble, conformal-aligned,
                                     cross-fitted) plus pinball;
  * every other row is left as it is.
Idempotent: the probgf rows are replaced, not appended, on a rerun. Re-run it after
scripts/comp_baseline.py, which rewrites the file from scratch.
"""

# Entry points live in scripts/ but import from the repo root.
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent))

import glob
import json
import os

import numpy as np
import pandas as pd

BOARD = 'comp/runs/baseline/scoreboard.csv'
PROB_GLOB = 'comp/runs/prob/*/metrics.json'
PROB_ROW = 'ENSEMBLE aligned (cross-fit)'

POINT = ['MAE', 'RMSE', 'ME', 'F1_ext', 'prec_ext', 'rec_ext', 'n_ext', 'MAE_d1', 'MAE_d2']
INTERVAL = ['Winkler', 'coverage', 'PI_width', 'pinball']
POINT_ONLY = ('archformer', 'archformer_residual')


def main():
    board = pd.read_csv(BOARD)
    board = board[~board['model'].str.startswith('probgf')]          # idempotent
    if 'pinball' not in board.columns:
        board['pinball'] = np.nan
    board['scored_as'] = 'point + interval'

    po = board['model'].isin(POINT_ONLY)
    board.loc[po, ['Winkler', 'coverage', 'PI_width', 'pinball']] = np.nan
    board.loc[po, 'scored_as'] = 'point only'

    rows = []
    for path in sorted(glob.glob(PROB_GLOB)):
        with open(path) as f:
            m = json.load(f)
        s = m['scores'][PROB_ROW]
        rows.append({'model': m['model'], **{k: s[k] for k in INTERVAL}, 'scored_as': 'interval only'})
    if rows:
        board = pd.concat([board, pd.DataFrame(rows)], ignore_index=True)

    board['n_ext'] = board['n_ext'].astype('Int64')       # stays an integer beside the blank row
    board = board.sort_values(['MAE', 'Winkler'], na_position='last').reset_index(drop=True)
    board.to_csv(BOARD, index=False)

    cols = ['model', 'scored_as', 'MAE', 'RMSE', 'F1_ext', 'MAE_d1', 'MAE_d2', 'Winkler',
            'coverage', 'PI_width', 'pinball']
    with pd.option_context('display.width', 200, 'display.max_columns', 20):
        print(board[cols].round(4).to_string(index=False, na_rep='-'))
    print(f"\nUpdated {BOARD}")


if __name__ == '__main__':
    main()
