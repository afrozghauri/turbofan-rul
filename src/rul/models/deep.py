"""Sequence models in PyTorch: a 1D-CNN and an LSTM.

Input shape for both: (batch, seq_len, n_sensors).

* 1D-CNN slides small filters along the time axis and detects local shapes
  (a bump, a ramp). Fast to train, good at short-range patterns.
* LSTM reads the window step by step and keeps a memory, so it can track a
  slow drift over the whole window.

Both use dropout. At prediction time we can leave dropout ON and run the model
many times ("Monte-Carlo dropout"): the spread of those predictions is a cheap
estimate of how unsure the model is -> the uncertainty band.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class CNN1D(nn.Module):
    def __init__(self, n_features: int, channels=(32, 64, 64), kernel_size: int = 5,
                 dropout: float = 0.2, hidden: int = 64) -> None:
        super().__init__()
        layers, c_in = [], n_features
        for c in channels:
            layers += [nn.Conv1d(c_in, c, kernel_size, padding=kernel_size // 2), nn.ReLU(), nn.Dropout(dropout)]
            c_in = c
        self.conv = nn.Sequential(*layers)
        # average over the window (overall state) + last step (most recent state)
        self.head = nn.Sequential(
            nn.Linear(2 * c_in, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.conv(x.transpose(1, 2))           # (B, C, L)
        z = torch.cat([z.mean(dim=-1), z[..., -1]], dim=1)
        return self.head(z).squeeze(-1)


class LSTMNet(nn.Module):
    def __init__(self, n_features: int, hidden_size: int = 64, num_layers: int = 2,
                 dropout: float = 0.2, head_hidden: int = 32) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            n_features, hidden_size, num_layers=num_layers, batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(hidden_size, head_hidden), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(head_hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)                       # (B, L, H)
        return self.head(out[:, -1]).squeeze(-1)    # use the last time step


ARCHITECTURES = {"cnn": CNN1D, "lstm": LSTMNet}


def build_network(kind: str, n_features: int, arch: dict) -> nn.Module:
    arch = dict(arch)
    if "channels" in arch:
        arch["channels"] = tuple(arch["channels"])
    return ARCHITECTURES[kind](n_features, **arch)


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_network(
    model: nn.Module,
    X_train: np.ndarray, y_train: np.ndarray,
    X_val: np.ndarray, y_val: np.ndarray,
    *, epochs: int = 40, batch_size: int = 256, lr: float = 1e-3,
    weight_decay: float = 1e-4, patience: int = 8, target_scale: float = 125.0,
    seed: int = 42, verbose: bool = True,
) -> dict:
    """Train with early stopping on validation RMSE; restores the best weights.

    Targets are divided by `target_scale` (the RUL cap) so the network predicts
    numbers around 0-1, which keeps gradients well-behaved.
    """
    torch.manual_seed(seed)
    device = _device()
    model.to(device)
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train / target_scale).float()),
        batch_size=batch_size, shuffle=True, generator=gen,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=max(1, patience // 3))
    loss_fn = nn.MSELoss()

    history = {"train_rmse": [], "val_rmse": []}
    best_rmse, best_state, bad_epochs = np.inf, None, 0
    for epoch in range(1, epochs + 1):
        model.train()
        sq_err, count = 0.0, 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sq_err += loss.item() * len(xb)
            count += len(xb)
        train_rmse = float(np.sqrt(sq_err / count) * target_scale)
        val_pred, _ = predict_network(model, X_val, target_scale)
        val_rmse = float(np.sqrt(np.mean((val_pred - y_val) ** 2)))
        sched.step(val_rmse)
        history["train_rmse"].append(train_rmse)
        history["val_rmse"].append(val_rmse)
        if verbose:
            print(f"    epoch {epoch:3d}  train RMSE {train_rmse:6.2f}  val RMSE {val_rmse:6.2f}")
        if val_rmse < best_rmse - 1e-3:
            best_rmse, best_state, bad_epochs = val_rmse, copy.deepcopy(model.state_dict()), 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                if verbose:
                    print(f"    early stop at epoch {epoch} (best val RMSE {best_rmse:.2f})")
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.to("cpu")
    history["best_val_rmse"] = float(best_rmse)
    return history


@torch.no_grad()
def predict_network(
    model: nn.Module, X: np.ndarray, target_scale: float = 125.0,
    batch_size: int = 2048, mc_samples: int = 0,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Return (mean prediction, MC samples of shape (S, N) or None)."""
    device = next(model.parameters()).device
    X_t = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))

    def one_pass() -> np.ndarray:
        outs = [model(X_t[i:i + batch_size].to(device)).cpu().numpy() for i in range(0, len(X_t), batch_size)]
        return np.concatenate(outs) * target_scale

    if mc_samples <= 0:
        model.eval()
        return one_pass(), None
    model.train()  # keep dropout active (no batch-norm layers, so this is safe)
    samples = np.stack([one_pass() for _ in range(mc_samples)])
    model.eval()
    return samples.mean(axis=0), samples
