"""The twelve competition models behind one interface:

    m = make('transformer_residual')
    m.fit(train, val)          # build() dicts from comp.features
    m.predict(d) -> (N, 48)    raw lmp
    m.save(dir) / Model.load(dir)

Trees: one booster per forecast step on the 2D view (as src/models/xgboost.py does per hour).
Nets: the src.models classes, unmodified, on the 3D view; the training loop is a copy of
src/models/_seq_trainer.train_sequence without its run-dir and date-split plumbing.
Residual variants regress on lmp minus the 7-day same-hour baseline and add it back.
"""

import os
import random

import joblib
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from comp import config as C
from src.models.archformer import ARCHFormerNet
from src.models.lstm import LSTMModel
from src.models.mstnn import MSTNN
from src.models.transformer import TimeSeriesTransformer3D

NET_CLS = {'transformer': TimeSeriesTransformer3D, 'lstm': LSTMModel, 'mstnn': MSTNN,
           'archformer': ARCHFormerNet}


def _split_name(name):
    residual = name.endswith('_residual')
    family = name[:-len('_residual')] if residual else name
    if family not in C.FAMILIES:
        raise ValueError(f"Unknown model {name!r}. Valid: {C.MODELS}")
    return family, residual


def make(name, scaler):
    family, residual = _split_name(name)
    cls = TreeModel if family in ('xgboost', 'lightgbm') else NetModel
    return cls(name, family, residual, scaler)


class _Base:
    def __init__(self, name, family, residual, scaler):
        self.name, self.family, self.residual, self.scaler = name, family, residual, scaler

    def _target(self, d):
        return d['y'] - d['base'] if self.residual else d['y']

    def _restore(self, out, d):
        return out + d['base'] if self.residual else out

    def save(self, out_dir):
        os.makedirs(out_dir, exist_ok=True)
        joblib.dump(self, os.path.join(out_dir, 'model.pkl'))

    @staticmethod
    def load(out_dir):
        return joblib.load(os.path.join(out_dir, 'model.pkl'))


# --- Trees -----------------------------------------------------------------------------------

def _fit_booster(family, params, X, y, Xv=None, yv=None):
    """One single-threaded booster. Module-level so joblib can ship it to a worker.

    `params` is passed in, not read from comp.config here: a worker process re-imports the
    module and would see the file's defaults, not overrides the parent made at run time.

    Returns (model, curves): curves holds train/val RMSE and MAE after every boosting round,
    read from eval_set. There is no early stopping, so evaluating changes nothing in the fit.
    """
    evals = [(X, y)] + ([(Xv, yv)] if Xv is not None else [])
    if family == 'xgboost':
        import xgboost as xgb
        m = xgb.XGBRegressor(**{**params, 'n_jobs': 1, 'eval_metric': ['rmse', 'mae']})
        m.fit(X, y, eval_set=evals, verbose=False)
        res, keys = m.evals_result(), ('validation_0', 'validation_1')
        get = lambda r, metric: r[metric]
    else:
        import lightgbm as lgb
        m = lgb.LGBMRegressor(**{**params, 'n_jobs': 1})
        m.fit(X, y, eval_set=evals, eval_names=['train', 'val'][:len(evals)],
              eval_metric=['rmse', 'mae'])
        res, keys = m.evals_result_, ('train', 'val')
        get = lambda r, metric: r['l1' if metric == 'mae' else metric]
    curves = {}
    for split, key in zip(('train', 'val'), keys):
        if key in res:
            for metric in ('rmse', 'mae'):
                curves[f'{split}_{metric}'] = np.asarray(get(res[key], metric), dtype='float64')
    for attr in ('evals_result_', '_evals_result'):          # keep model.pkl lean
        if hasattr(m, attr):
            try:
                setattr(m, attr, None)
            except AttributeError:
                pass
    return m, curves


class TreeModel(_Base):
    def fit(self, tr, va=None, workers=None):
        """48 boosters, one per forecast step, fitted in parallel with one thread each.

        Measured on 653 x 1208: a threaded XGBoost fit takes 20 s and barely uses the cores
        (the data is too small to split well across threads); eight single-threaded fits side
        by side take 59 s, i.e. 7.4 s per step.
        """
        from joblib import Parallel, delayed
        X = np.ascontiguousarray(tr['X2'].to_numpy(dtype='float32'))
        Y = self._target(tr)
        self.columns = list(tr['X2'].columns)
        params = C.XGB_PARAMS if self.family == 'xgboost' else C.LGBM_PARAMS
        workers = workers or len(os.sched_getaffinity(0))
        Xv = Yv = None
        if va is not None:
            Xv = np.ascontiguousarray(va['X2'][self.columns].to_numpy(dtype='float32'))
            Yv = self._target(va)
        out = Parallel(n_jobs=workers)(
            delayed(_fit_booster)(self.family, params, X, Y[:, k],
                                  None if Xv is None else Xv, None if Yv is None else Yv[:, k])
            for k in range(C.HORIZON))
        self.models = [m for m, _ in out]
        # Per-round curves, (48 steps, rounds) per metric, in lmp units (the residual target's
        # errors equal lmp errors). history = mean over the 48 step-boosters.
        self.curves = {k: np.stack([c[k] for _, c in out]) for k in out[0][1]}
        n = next(iter(self.curves.values())).shape[1]
        self.history = [{'round': r + 1, **{k: float(v[:, r].mean()) for k, v in self.curves.items()}}
                        for r in range(n)]
        return self

    def predict(self, d):
        X = np.ascontiguousarray(d['X2'][self.columns].to_numpy(dtype='float32'))
        out = np.stack([m.predict(X) for m in self.models], axis=1)
        return self._restore(out, d)


# --- Nets ------------------------------------------------------------------------------------

def _criterion(params):
    name = str(params.get('loss', 'huber')).lower()
    if name == 'huber':
        return nn.HuberLoss(delta=float(params.get('huber_delta', 1.0)))
    return {'mse': nn.MSELoss, 'l1': nn.L1Loss}[name]()


def _device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def _seed_all(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def _eval_full(model, crit, X, y, dev, bs=256):
    """Eval-mode loss and MAE (scaled units) over a whole set, in chunks. Plain criterion, no
    aux term, so it is comparable with the validation loss."""
    loss = mae = 0.0
    for i in range(0, len(X), bs):
        bx, by = X[i:i + bs].to(dev), y[i:i + bs].to(dev)
        o = model(bx)
        w = len(bx) / len(X)
        loss += crit(o, by).item() * w
        mae += (o - by).abs().mean().item() * w
    return loss, mae


class NetModel(_Base):
    """Targets are standardized: direct by the lmp channel's own scaler (as src scales y),
    residual by a scaler fitted on the training residuals (as src/models/_residual does)."""

    def _params(self):
        return C.NET_PARAMS[self.family]

    def _seeds(self):
        return C.ARCHFORMER_SEEDS if self.family == 'archformer' else (C.SEED,)

    def _y_scaled(self, d):
        return ((self._target(d) - self.t_mean) / self.t_std).astype('float32')

    def fit(self, tr, va, workers=None):
        """`workers` is accepted for interface parity with TreeModel; the caller sets
        torch's thread count."""
        if self.residual:
            r = self._target(tr)
            self.t_mean, self.t_std = float(r.mean()), float(r.std())
        else:
            j = C.NUMERIC.index('lmp')
            self.t_mean, self.t_std = float(self.scaler['mean'][j]), float(self.scaler['std'][j])
        self.history = []
        self.states = [self._train_one(tr, va, s) for s in self._seeds()]
        return self

    def _train_one(self, tr, va, seed):
        """src/models/_seq_trainer.train_sequence: AdamW, grad-clip 1.0, ReduceLROnPlateau,
        early stopping on val loss, best-val checkpoint kept, model aux_loss hook."""
        p = self._params()
        dev = _device()
        _seed_all(seed)
        X_tr = torch.from_numpy(tr['X3'])
        y_tr = torch.from_numpy(self._y_scaled(tr))
        X_va = torch.from_numpy(va['X3']).to(dev)
        y_va = torch.from_numpy(self._y_scaled(va)).to(dev)
        loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=p['batch_size'], shuffle=True)

        model = NET_CLS[self.family](num_features=tr['X3'].shape[2], params=p).to(dev)
        crit = _criterion(p)
        opt = optim.AdamW(model.parameters(), lr=p['learning_rate'], weight_decay=p['weight_decay'])
        sched = optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.5, patience=10)
        patience = p.get('early_stop_patience', 30)
        n_par = sum(t.numel() for t in model.parameters())
        print(f"  {self.name} seed {seed}: {n_par:,} params, {len(X_tr)} train / "
              f"{len(X_va)} val samples, device {dev}")

        best, best_state, stale, best_ep = float('inf'), None, 0, 0
        for ep in range(p['epochs']):
            model.train()
            tot = 0.0
            for bx, by in loader:
                bx, by = bx.to(dev), by.to(dev)
                opt.zero_grad()
                out = model(bx)
                loss = crit(out, by)
                if hasattr(model, 'aux_loss'):
                    loss = loss + model.aux_loss(out, by)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                opt.step()
                tot += loss.item()
            model.eval()
            with torch.no_grad():
                out_va = model(X_va)
                v = crit(out_va, y_va).item()
                t_loss, t_mae = _eval_full(model, crit, X_tr, y_tr, dev)
                v_mae = (out_va - y_va).abs().mean().item()
            lr = opt.param_groups[0]['lr']        # the rate this epoch trained with
            sched.step(v)
            improved = v < best
            if improved:
                best, stale, best_ep = v, 0, ep + 1
                best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
            else:
                stale += 1
            self.history.append({
                'seed': seed, 'epoch': ep + 1,
                'train_loss_running': tot / len(loader),     # dropout on, weights moving, + aux
                'train_loss': t_loss, 'val_loss': v,          # eval mode, same criterion
                'train_mae': t_mae * self.t_std, 'val_mae': v_mae * self.t_std,   # lmp units
                'lr': lr, 'best': improved})
            if (ep + 1) % 10 == 0:
                print(f"    epoch {ep + 1:3d}  train {tot / len(loader):.4f} (eval {t_loss:.4f})  "
                      f"val {v:.4f}  MAE train {t_mae * self.t_std:.4f} val "
                      f"{v_mae * self.t_std:.4f}  lr {lr:.2e}")
            if stale >= patience:
                break
        print(f"  {self.name} seed {seed}: best val loss {best:.4f} at epoch {best_ep}, "
              f"stopped at {ep + 1}")
        return best_state

    def predict(self, d):
        dev = _device()
        X = torch.from_numpy(d['X3']).to(dev)
        outs = []
        for state in self.states:
            model = NET_CLS[self.family](num_features=d['X3'].shape[2], params=self._params())
            model.load_state_dict(state)
            model.to(dev).eval()
            with torch.no_grad():
                outs.append(model(X).cpu().numpy())
        out = np.mean(outs, axis=0) * self.t_std + self.t_mean
        return self._restore(out, d)
