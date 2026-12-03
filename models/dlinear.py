"""DLinear forecaster (Zeng et al., AAAI 2023, "Are Transformers Effective for
Time Series Forecasting?").

Decomposes each multivariate input window into a moving-average trend component
and a seasonal/remainder component along the time axis, applies separate linear
projections over time for trend and remainder, and aggregates across channels
into a scalar horizon-ahead log-return forecast.

Matches the `fit(X, y)` / `predict(X)` contract of :mod:`models.moderntcn` and
:mod:`models.patchtst`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

from models._common import NotFittedError, TrainConfig, make_windows, set_seed, train_loop


@dataclass
class DLinearConfig:
    window: int = 96
    kernel_size: int = 25
    individual: bool = False
    lr: float = 1e-3
    batch_size: int = 64
    max_epochs: int = 80
    patience: int = 10
    val_fraction: float = 0.15
    seed: int = 42
    device: str = "cpu"
    use_amp: bool = False


class _MovingAvgBlock(nn.Module):
    """Causal-padded symmetric window moving average inside a historical window."""

    def __init__(self, kernel_size: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, n_vars)
        pad_left = (self.kernel_size - 1) // 2
        pad_right = self.kernel_size - 1 - pad_left
        front = x[:, :1, :].repeat(1, pad_left, 1)
        end = x[:, -1:, :].repeat(1, pad_right, 1)
        xp = torch.cat([front, x, end], dim=1)
        return self.avg(xp.permute(0, 2, 1)).permute(0, 2, 1)


class DLinearNet(nn.Module):
    def __init__(self, n_vars: int, cfg: DLinearConfig):
        super().__init__()
        self.n_vars = n_vars
        self.cfg = cfg
        self.decomp = _MovingAvgBlock(cfg.kernel_size)
        if cfg.individual:
            self.linear_seasonal = nn.ModuleList([nn.Linear(cfg.window, 1) for _ in range(n_vars)])
            self.linear_trend = nn.ModuleList([nn.Linear(cfg.window, 1) for _ in range(n_vars)])
        else:
            self.linear_seasonal = nn.Linear(cfg.window, 1)
            self.linear_trend = nn.Linear(cfg.window, 1)
        self.channel_head = nn.Linear(n_vars, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, n_vars)
        trend = self.decomp(x)
        seasonal = x - trend
        s_perm = seasonal.permute(0, 2, 1)  # (B, C, L)
        t_perm = trend.permute(0, 2, 1)
        if self.cfg.individual:
            out_c = torch.cat(
                [
                    self.linear_seasonal[i](s_perm[:, i, :]) + self.linear_trend[i](t_perm[:, i, :])
                    for i in range(self.n_vars)
                ],
                dim=-1,
            )
        else:
            out_c = (self.linear_seasonal(s_perm) + self.linear_trend(t_perm)).squeeze(-1)
        return self.channel_head(out_c).squeeze(-1)


class DLinear:
    def __init__(self, cfg: Optional[DLinearConfig] = None):
        self.cfg = cfg or DLinearConfig()
        self.net_: Optional[DLinearNet] = None
        self.scaler_: Optional[StandardScaler] = None
        self.feature_cols_: Optional[List[str]] = None
        self.y_mean_: float = 0.0
        self.y_std_: float = 1.0
        self.n_params: int = 0
        self.epochs_used_: int = 0
        self.train_seconds_: float = 0.0

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "DLinear":
        import time

        t0 = time.perf_counter()
        set_seed(self.cfg.seed)
        self.feature_cols_ = list(X.columns)
        X_arr = X.to_numpy(dtype=np.float64)
        y_arr = y.to_numpy(dtype=np.float64)

        n = len(X_arr)
        val_start = max(self.cfg.window + 4, int(n * (1.0 - self.cfg.val_fraction)))
        self.scaler_ = StandardScaler().fit(X_arr[:val_start])
        X_scaled = self.scaler_.transform(X_arr)

        valid_tr_y = y_arr[:val_start]
        valid_tr_y = valid_tr_y[np.isfinite(valid_tr_y)]
        self.y_mean_ = float(np.mean(valid_tr_y)) if len(valid_tr_y) else 0.0
        self.y_std_ = float(np.std(valid_tr_y)) if len(valid_tr_y) else 1.0
        if self.y_std_ < 1e-12:
            self.y_std_ = 1.0
        y_scaled = (y_arr - self.y_mean_) / self.y_std_

        Xw, yw, idx = make_windows(X_scaled, y_scaled, self.cfg.window)
        mask = np.isfinite(yw)
        Xw, yw, idx_arr = Xw[mask], yw[mask], np.array(idx)[mask]
        if len(Xw) < 16:
            raise ValueError(f"Not enough windows ({len(Xw)}) for DLinear.")

        is_val = idx_arr >= val_start
        if is_val.sum() < 4 or (~is_val).sum() < 8:
            cut = max(8, int(len(Xw) * (1.0 - self.cfg.val_fraction)))
            X_tr, y_tr = Xw[:cut], yw[:cut]
            X_val, y_val = Xw[cut:], yw[cut:]
        else:
            X_tr, y_tr = Xw[~is_val], yw[~is_val]
            X_val, y_val = Xw[is_val], yw[is_val]

        net = DLinearNet(X_arr.shape[1], self.cfg)
        self.n_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
        tcfg = TrainConfig(
            lr=self.cfg.lr,
            batch_size=self.cfg.batch_size,
            max_epochs=self.cfg.max_epochs,
            patience=self.cfg.patience,
            use_amp=self.cfg.use_amp,
            device=self.cfg.device,
        )
        self.net_, self.epochs_used_ = train_loop(net, X_tr, y_tr, X_val, y_val, tcfg)
        self.train_seconds_ = time.perf_counter() - t0
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.net_ is None or self.scaler_ is None or self.feature_cols_ is None:
            raise NotFittedError("DLinear.predict() called before fit().")
        X_arr = X[self.feature_cols_].to_numpy(dtype=np.float64)
        X_scaled = self.scaler_.transform(X_arr)
        Xw, _, idx = make_windows(X_scaled, None, self.cfg.window)
        out = np.full(len(X_arr), np.nan, dtype=np.float64)
        if len(idx) == 0:
            return out
        self.net_.eval()
        with torch.no_grad():
            preds = self.net_(torch.tensor(Xw, dtype=torch.float32)).numpy()
        out[np.array(idx)] = preds * self.y_std_ + self.y_mean_
        return out
