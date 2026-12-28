"""Deep Learning model family: PyTorch LSTM sequence regressor."""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

logger = logging.getLogger(__name__)


class _LSTMNet(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 48, num_layers: int = 2, dropout: float = 0.15) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 24),
            nn.ReLU(),
            nn.Linear(24, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        last = out[:, -1, :]
        return self.head(last).squeeze(-1)


class LSTMForecaster:
    """Sliding-window PyTorch LSTM predicting a single metric 24h ahead.

    Uses sequences of length `seq_len` ending at row `t` to predict `target(t)`.
    For the first `seq_len - 1` rows of a prediction batch (when no prefix history
    is supplied), repeats the first observation cleanly.
    """

    def __init__(
        self,
        seq_len: int = 12,
        hidden_dim: int = 48,
        num_layers: int = 2,
        epochs: int = 18,
        batch_size: int = 64,
        lr: float = 1e-3,
        random_state: int = 42,
    ) -> None:
        self.seq_len = seq_len
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.random_state = random_state

        self.x_scaler = StandardScaler()
        self.y_mean: float = 0.0
        self.y_std: float = 1.0
        self.feature_cols: list[str] = []
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net: Optional[_LSTMNet] = None
        self._last_train_tail: Optional[np.ndarray] = None

    def _make_sequences(self, X_scaled: np.ndarray) -> np.ndarray:
        n, d = X_scaled.shape
        if n < self.seq_len:
            pad = np.repeat(X_scaled[:1], self.seq_len - n, axis=0)
            X_padded = np.vstack([pad, X_scaled])
            return X_padded[-self.seq_len :][None, :, :]
        seqs = np.lib.stride_tricks.sliding_window_view(X_scaled, (self.seq_len, d)).squeeze(1)
        return np.array(seqs, copy=True)

    def _make_aligned_sequences(self, X_scaled: np.ndarray, prefix: Optional[np.ndarray] = None) -> np.ndarray:
        n = len(X_scaled)
        if prefix is not None and len(prefix) >= self.seq_len - 1:
            combined = np.vstack([prefix[-(self.seq_len - 1) :], X_scaled])
        else:
            pad = np.repeat(X_scaled[:1], self.seq_len - 1, axis=0)
            combined = np.vstack([pad, X_scaled])
        d = X_scaled.shape[1]
        seqs = np.lib.stride_tricks.sliding_window_view(combined, (self.seq_len, d)).squeeze(1)
        assert len(seqs) == n
        return np.array(seqs, copy=True)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "LSTMForecaster":
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        self.feature_cols = list(X.columns)
        X_arr = X.astype(float).ffill().bfill().fillna(0.0).to_numpy()
        y_arr = np.asarray(y, dtype=float)

        X_scaled = self.x_scaler.fit_transform(X_arr)
        self.y_mean = float(np.mean(y_arr))
        self.y_std = float(np.std(y_arr)) if float(np.std(y_arr)) > 1e-6 else 1.0
        y_scaled = (y_arr - self.y_mean) / self.y_std

        seqs = self._make_aligned_sequences(X_scaled)
        self._last_train_tail = X_scaled[-(self.seq_len - 1) :].copy()

        ds = TensorDataset(
            torch.tensor(seqs, dtype=torch.float32),
            torch.tensor(y_scaled, dtype=torch.float32),
        )
        loader = DataLoader(ds, batch_size=self.batch_size, shuffle=True)

        self.net = _LSTMNet(
            input_dim=X_scaled.shape[1],
            hidden_dim=self.hidden_dim,
            num_layers=self.num_layers,
        ).to(self.device)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        loss_fn = nn.MSELoss()

        self.net.train()
        for _ in range(self.epochs):
            for bx, by in loader:
                bx, by = bx.to(self.device), by.to(self.device)
                opt.zero_grad()
                pred = self.net(bx)
                loss = loss_fn(pred, by)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if len(X) == 0:
            return np.array([], dtype=float)
        if self.net is None:
            return np.full(len(X), self.y_mean, dtype=float)

        X_arr = X[self.feature_cols].astype(float).ffill().bfill().fillna(0.0).to_numpy()
        X_scaled = self.x_scaler.transform(X_arr)
        seqs = self._make_aligned_sequences(X_scaled, prefix=self._last_train_tail)

        self.net.eval()
        with torch.no_grad():
            bx = torch.tensor(seqs, dtype=torch.float32).to(self.device)
            preds_scaled = self.net(bx).cpu().numpy()
        return preds_scaled * self.y_std + self.y_mean
