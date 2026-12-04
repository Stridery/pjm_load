import os

import numpy as np

from src.config import DATASET, split_tag


def run_tag(cfg=None, dataset=None):
    """The run's directory name: the split dates, config.split_tag(dataset).

    A run trained on one split can never be mistaken for, or overwrite, a run on another.
    `cfg` is accepted for the callers that still pass their feature config; the split no
    longer lives there.
    """
    return split_tag(dataset)


def seed_path(model_path, seed):
    """`.../archformer_best.pth` -> `.../archformer_best_seed42.pth`: one ensemble member."""
    stem, ext = os.path.splitext(model_path)
    return f'{stem}_seed{seed}{ext}'


def _make_run_dir(base, model_type, cfg, dataset=None):
    """Directory a run writes into: {base}/{dataset}/{model_type}/{run tag}.

    Defaults to the configured DATASET. Must agree with cfg.MODEL_ROOT, which the evaluator
    and serving resolve.
    """
    path = os.path.join(base, dataset or DATASET, model_type, run_tag(cfg, dataset))
    os.makedirs(path, exist_ok=True)
    return path


def booster_matrix(X, models):
    """A DataFrame of flattened-window features as a contiguous float32 array, in the order
    the boosters were fitted on. Anything that is not a DataFrame is returned untouched.

    Serving hands the tree models one row of 3750 columns per target day, once per hour, and
    XGBoost's pandas path walks that frame column by column: pandas_transform_data was called
    540,000 times for three days of forecasts, and 24 boosters took 5,411 ms. The same values
    as an ndarray go through inplace_predict in 15 ms -- 360x, bit-identical output. At eight
    scored days nobody noticed; at ninety it is forty minutes of CI time.

    The column order comes from the fitted model's own feature_names_in_, not from the
    caller's frame. Dropping to a positional array removes the name check that was silently
    protecting us, so the order has to be re-established from the side that knows it --
    otherwise a builder that reordered its output would feed hour 3's column to hour 17's
    split and still return a plausible number.
    """
    if not hasattr(X, 'columns'):
        return X
    names = getattr(models[0], 'feature_names_in_', None)
    if names is not None:
        missing = [c for c in names if c not in X.columns]
        if missing:
            raise KeyError(f"{len(missing)} feature(s) the boosters were fitted on are absent "
                           f"from the sample, first few: {missing[:5]}")
        X = X[list(names)]
    return np.ascontiguousarray(X.to_numpy(dtype='float32'))
