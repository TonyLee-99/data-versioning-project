"""
train_dp.py — Differential Privacy training with Opacus.

Key constraints imposed by Opacus:
  - No BatchNorm layers (per-sample gradient hooks are incompatible with BN)
  - DataLoader must use drop_last=True (consistent batch sizes required)
  - PrivacyEngine wraps the model, optimizer, and data_loader in-place
"""
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from opacus import PrivacyEngine

from src.config import (
    SEED, DP_EPOCHS, DP_BATCH_SIZE, DP_LR,
    DP_NOISE_MULTIPLIER, DP_MAX_GRAD_NORM, DP_TARGET_DELTA,
    MLP_HIDDEN1, MLP_HIDDEN2,
)

torch.manual_seed(SEED)


# ── Model ─────────────────────────────────────────────────────────────────────

class MLP(nn.Module):
    """Minimal MLP regressor. No BatchNorm — incompatible with Opacus."""
    def __init__(self, n_in: int, h1: int = MLP_HIDDEN1, h2: int = MLP_HIDDEN2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, h1), nn.ReLU(),
            nn.Linear(h1, h2),   nn.ReLU(),
            nn.Linear(h2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ── Data helpers ──────────────────────────────────────────────────────────────

def make_loaders(X_train, y_train, X_test, y_test, batch_size: int = DP_BATCH_SIZE):
    """
    Scale features with StandardScaler, normalise target, return DataLoaders.
    drop_last=True is mandatory for Opacus (uniform batch sizes).
    """
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_train.values.astype(np.float32))
    X_te = scaler.transform(X_test.values.astype(np.float32))

    y_mean, y_std = float(y_train.mean()), float(y_train.std())
    y_tr = ((y_train - y_mean) / y_std).astype(np.float32)
    y_te = ((y_test  - y_mean) / y_std).astype(np.float32)

    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_tr), torch.tensor(y_tr).unsqueeze(1)),
        batch_size=batch_size, shuffle=True, drop_last=True,
    )
    test_loader = DataLoader(
        TensorDataset(torch.tensor(X_te), torch.tensor(y_te).unsqueeze(1)),
        batch_size=batch_size, shuffle=False,
    )
    return train_loader, test_loader, scaler, y_mean, y_std


# ── Training loops ────────────────────────────────────────────────────────────

def _epoch(model, loader, optimizer, criterion):
    model.train()
    total = 0.0
    for Xb, yb in loader:
        optimizer.zero_grad()
        loss = criterion(model(Xb), yb)
        loss.backward()
        optimizer.step()
        total += loss.item()
    return total / len(loader)


def eval_mlp(model, loader, y_mean: float, y_std: float) -> dict:
    """Evaluate MLP on a DataLoader; denormalise predictions before metrics."""
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for Xb, yb in loader:
            preds.extend(model(Xb).squeeze().cpu().numpy() * y_std + y_mean)
            trues.extend(yb.squeeze().numpy() * y_std + y_mean)
    p, t = np.array(preds), np.array(trues)
    return {
        "RMSE":  float(np.sqrt(mean_squared_error(t, p))),
        "MAE":   float(mean_absolute_error(t, p)),
        "R2":    float(r2_score(t, p)),
        "preds": p,
        "trues": t,
    }


def train_nodp(
    train_loader, test_loader, n_features: int, y_mean: float, y_std: float,
    epochs: int = DP_EPOCHS, lr: float = DP_LR,
) -> tuple:
    """Train a standard (non-DP) MLP. Returns (model, metrics, loss_history)."""
    model = MLP(n_features)
    opt   = torch.optim.Adam(model.parameters(), lr=lr)
    crit  = nn.MSELoss()
    losses = []

    print(f"Training non-DP MLP  ({epochs} epochs, lr={lr}) ...")
    for ep in range(epochs):
        loss = _epoch(model, train_loader, opt, crit)
        losses.append(loss)
        if (ep + 1) % 5 == 0:
            print(f"  Epoch {ep+1:2d}/{epochs}  loss={loss:.5f}")

    metrics = eval_mlp(model, test_loader, y_mean, y_std)
    print(f"  → RMSE={metrics['RMSE']:.2f}  MAE={metrics['MAE']:.2f}  R²={metrics['R2']:.4f}")
    return model, metrics, losses


def train_dp(
    train_loader, test_loader, n_features: int, y_mean: float, y_std: float,
    epochs: int = DP_EPOCHS, lr: float = DP_LR,
    noise_multiplier: float = DP_NOISE_MULTIPLIER,
    max_grad_norm: float = DP_MAX_GRAD_NORM,
    target_delta: float = DP_TARGET_DELTA,
) -> tuple:
    """
    Train an MLP with Opacus DP-SGD.
    Returns (model, metrics, final_epsilon, loss_history).
    """
    model = MLP(n_features)
    opt   = torch.optim.Adam(model.parameters(), lr=lr)
    crit  = nn.MSELoss()

    privacy_engine = PrivacyEngine()
    model, opt, dp_loader = privacy_engine.make_private(
        module=model,
        optimizer=opt,
        data_loader=train_loader,
        noise_multiplier=noise_multiplier,
        max_grad_norm=max_grad_norm,
    )

    losses = []
    print(
        f"Training DP-SGD MLP  ({epochs} epochs, "
        f"noise={noise_multiplier}, clip={max_grad_norm}) ..."
    )
    for ep in range(epochs):
        loss = _epoch(model, dp_loader, opt, crit)
        losses.append(loss)
        if (ep + 1) % 5 == 0:
            eps = privacy_engine.get_epsilon(delta=target_delta)
            print(f"  Epoch {ep+1:2d}/{epochs}  loss={loss:.5f}  ε={eps:.3f}")

    # Task 14: final privacy budget
    final_eps = privacy_engine.get_epsilon(delta=target_delta)
    print(f"  Final privacy budget: ε={final_eps:.4f}, δ={target_delta}")

    metrics = eval_mlp(model, test_loader, y_mean, y_std)
    metrics["epsilon"] = final_eps
    metrics["delta"]   = target_delta
    print(f"  → RMSE={metrics['RMSE']:.2f}  MAE={metrics['MAE']:.2f}  R²={metrics['R2']:.4f}")
    return model, metrics, final_eps, losses
