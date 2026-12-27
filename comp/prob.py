"""ProbGARCHFormer, sigma-scaled mode, with per-step conformal alignment.

Implements the best configuration of Moyi Guo's Chapter 3 working draft for the proposed model:

  Output (Sec. 4.2, eq. 4)   q_{h,k} = mu_h + m_k * sigma_h
                             m_1 = c, m_k = c + sum_{j=2..k} softplus(delta_j)
      mu_h and sigma_h^2 are ARCHFormer3's own mean and GARCH-variance outputs (the vendored
      class, unmodified, so sigma comes from the GARCH(omega, alpha, beta) recursion of the
      decoder through the "per-step (reconstructed)" path of Table 1). c and the gaps are three
      scalars shared across the 48 steps, initialized at the standard normal quantiles.
  Loss (Sec. 5, eq. 7)       pinball averaged over samples, steps and the levels
                             T = {0.05, 0.5, 0.95}; end to end, no variance-consistency term.
                             Early stopping on validation pinball.
  Alignment (Sec. 12, eq. 13-15)
                             E_{d,h} = max(l_{d,h} - y_{d,h}, y_{d,h} - u_{d,h})
                             delta_h = Quantile_{(1-alpha)(1+1/n)}({E_{d,h}}_d), one per step,
                             fitted on validation; the interval becomes [l_h - delta_h, u_h + delta_h].

Point forecast = the median q_{.,2}: its pinball is half the absolute error, so it is the
output trained for the challenge's MAE.

Everything else is taken from the comp/ pipeline unchanged: the 216-step window, the residual
target (lmp minus the 7-day same-hour baseline), the split, the ARCHFormer hyperparameters and
training recipe in comp/config.ARCHFORMER_PARAMS. Seeds are ensembled by averaging each
quantile across members (the average of ordered vectors stays ordered).

Self-contained on purpose: nothing in comp/models.py, comp/intervals.py or src/ is modified.
"""

import math
import os
import random

import joblib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from comp import config as C
from src.models._garchformer.pointmodels import ARCHFormer3

TAUS = (0.05, 0.5, 0.95)
ALPHA = 1.0 - (TAUS[-1] - TAUS[0])   # [q_0.05, q_0.95] has nominal coverage 0.9 -> alpha 0.1
_Z = 1.6448536269514722              # standard normal 0.95 quantile


# --- Network ---------------------------------------------------------------------------------

class SigmaScaledARCHFormer(nn.Module):
    def __init__(self, num_features, params):
        super().__init__()
        self.net = ARCHFormer3(
            seq_length_enc=params['lookback_hours'],
            seq_length_dec=params.get('seq_length_dec', params['lookback_hours']),
            num_features=num_features,
            patch_len=params.get('patch_len', 24),
            d_model=params['d_model'],
            num_heads=params['num_heads'],
            num_encoder_layers=params['num_encoder_layers'],
            num_decoder_layers=params['num_decoder_layers'],
            intermediate_dim=params['intermediate_dim'],
            out_len=params['out_dim'],
            dropout=params['dropout'],
        )
        # eq. (4): base c and K-1 gaps, initialized at N(0,1) quantiles of TAUS = (-z, 0, +z).
        self.c = nn.Parameter(torch.tensor(-_Z))
        self.gaps = nn.Parameter(torch.full((len(TAUS) - 1,), math.log(math.expm1(_Z))))

    def multipliers(self):
        inc = F.softplus(self.gaps)
        return torch.cat([self.c.view(1), self.c + torch.cumsum(inc, dim=0)])

    def forward(self, x):
        mu, sigma_sq = self.net(x)                    # (B, H), (B, H); sigma_sq > 0 upstream
        sigma = torch.sqrt(sigma_sq)
        q = mu.unsqueeze(-1) + self.multipliers() * sigma.unsqueeze(-1)   # (B, H, K)
        return q, mu, sigma


def pinball(q, y, taus=TAUS):
    """eq. (7): mean over samples, steps and levels. q (B, H, K), y (B, H)."""
    t = torch.as_tensor(taus, dtype=q.dtype, device=q.device)
    u = y.unsqueeze(-1) - q
    return torch.maximum(t * u, (t - 1) * u).mean()


def pinball_np(q, y, taus=TAUS):
    t = np.asarray(taus)
    u = y[..., None] - q
    return float(np.mean(np.maximum(t * u, (t - 1) * u)))


# --- Conformal alignment (Sec. 12) -----------------------------------------------------------

def conformity(lo, hi, y):
    """eq. (13): escape distance of a miss (> 0) or margin of a hit (< 0)."""
    return np.maximum(lo - y, y - hi)


def fit_delta(lo, hi, y, alpha=ALPHA):
    """eq. (15): one finite-sample-corrected quantile per horizon step. Inputs (n_days, H)."""
    E = conformity(lo, hi, y)
    n = E.shape[0]
    level = min(1.0, (1 - alpha) * (1 + 1 / n))
    return np.quantile(E, level, axis=0, method='higher')          # (H,)


def align(q, delta):
    """Shift the outer quantiles by delta_h; the median is untouched."""
    out = q.copy()
    out[..., 0] -= delta
    out[..., -1] += delta
    return out


def _eval_train(model, X, y, dev, bs=256):
    """Eval-mode pinball, median MAE (scaled units) and raw coverage over the training set."""
    pin = mae = cov = 0.0
    for i in range(0, len(X), bs):
        bx, by = X[i:i + bs].to(dev), y[i:i + bs].to(dev)
        q = model(bx)[0]
        w = len(bx) / len(X)
        pin += pinball(q, by).item() * w
        mae += (q[..., 1] - by).abs().mean().item() * w
        cov += ((by >= q[..., 0]) & (by <= q[..., -1])).float().mean().item() * w
    return pin, mae, cov


# --- Model wrapper ---------------------------------------------------------------------------

def _device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class ProbGF:
    """fit(tr, va) / predict(d) -> dict(q (N,H,K), mu, sigma) in lmp units, one seed."""

    def __init__(self, scaler, residual=True, seed=C.SEED):
        self.scaler, self.residual, self.seed = scaler, residual, seed
        self.name = 'probgf_residual' if residual else 'probgf'
        self.params = dict(C.ARCHFORMER_PARAMS)

    def _target(self, d):
        return d['y'] - d['base'] if self.residual else d['y']

    def _offset(self, d):
        return d['base'] if self.residual else 0.0

    def _y_scaled(self, d):
        return ((self._target(d) - self.t_mean) / self.t_std).astype('float32')

    def fit(self, tr, va):
        if self.residual:
            r = self._target(tr)
            self.t_mean, self.t_std = float(r.mean()), float(r.std())
        else:
            j = C.NUMERIC.index('lmp')
            self.t_mean, self.t_std = float(self.scaler['mean'][j]), float(self.scaler['std'][j])

        p, dev = self.params, _device()
        torch.manual_seed(self.seed); np.random.seed(self.seed); random.seed(self.seed)
        X_tr, y_tr = torch.from_numpy(tr['X3']), torch.from_numpy(self._y_scaled(tr))
        X_va = torch.from_numpy(va['X3']).to(dev)
        y_va = torch.from_numpy(self._y_scaled(va)).to(dev)
        loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=p['batch_size'], shuffle=True)

        model = SigmaScaledARCHFormer(tr['X3'].shape[2], p).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=p['learning_rate'],
                                weight_decay=p['weight_decay'])
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.5, patience=10)
        patience = p.get('early_stop_patience', 30)
        print(f"  {self.name} seed {self.seed}: "
              f"{sum(t.numel() for t in model.parameters()):,} params, {len(X_tr)} train / "
              f"{len(X_va)} val, device {dev}")

        best, best_state, stale, best_ep = float('inf'), None, 0, 0
        self.history = []
        for ep in range(p['epochs']):
            model.train()
            tot = 0.0
            for bx, by in loader:
                bx, by = bx.to(dev), by.to(dev)
                opt.zero_grad()
                q, _, _ = model(bx)
                loss = pinball(q, by)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                opt.step()
                tot += loss.item()
            model.eval()
            with torch.no_grad():
                q_va = model(X_va)[0]
                v = pinball(q_va, y_va).item()
                v_mae = (q_va[..., 1] - y_va).abs().mean().item()
                v_cov = ((y_va >= q_va[..., 0]) & (y_va <= q_va[..., -1])).float().mean().item()
                t_pin, t_mae, t_cov = _eval_train(model, X_tr, y_tr, dev)
            lr = opt.param_groups[0]['lr']
            sched.step(v)
            improved = v < best
            if improved:
                best, stale, best_ep = v, 0, ep + 1
                best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
            else:
                stale += 1
            m = model.multipliers().detach().cpu().numpy()
            self.history.append({
                'seed': self.seed, 'epoch': ep + 1,
                'train_pinball_running': tot / len(loader),   # dropout on, weights moving
                'train_pinball': t_pin, 'val_pinball': v,     # eval mode, scaled units
                'train_mae_median': t_mae * self.t_std, 'val_mae_median': v_mae * self.t_std,
                'train_coverage_raw': t_cov, 'val_coverage_raw': v_cov,   # before conformal
                **{f'm{k}': float(x) for k, x in enumerate(m)}, 'lr': lr, 'best': improved})
            if (ep + 1) % 5 == 0:
                print(f"    epoch {ep + 1:3d}  train pinball {tot / len(loader):.4f} "
                      f"(eval {t_pin:.4f})  val {v:.4f}  MAE train {t_mae * self.t_std:.4f} "
                      f"val {v_mae * self.t_std:.4f}  m {m.round(3)}  lr {lr:.1e}")
            if stale >= patience:
                break
        print(f"  {self.name} seed {self.seed}: best val pinball {best:.4f} at epoch {best_ep}, "
              f"stopped at {ep + 1}")
        self.state, self.best_epoch, self.best_val_pinball = best_state, best_ep, best
        return self

    def predict(self, d):
        dev = _device()
        model = SigmaScaledARCHFormer(d['X3'].shape[2], self.params)
        model.load_state_dict(self.state)
        model.to(dev).eval()
        with torch.no_grad():
            q, mu, sigma = model(torch.from_numpy(d['X3']).to(dev))
            m = model.multipliers().cpu().numpy()
        off = self._offset(d)
        off3 = off[..., None] if isinstance(off, np.ndarray) else off
        return {'q': q.cpu().numpy() * self.t_std + self.t_mean + off3,
                'mu': mu.cpu().numpy() * self.t_std + self.t_mean + off,
                'sigma': sigma.cpu().numpy() * self.t_std,
                'm': m}

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self, path)


def ensemble(outs):
    """Average each quantile (and mu, sigma) across seed members."""
    return {k: np.mean([o[k] for o in outs], axis=0) for k in ('q', 'mu', 'sigma', 'm')}
