
from __future__ import annotations

import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple, List

import hdbscan
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.decomposition import PCA


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(path: str | Path) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def clustering_accuracy(y_true: np.ndarray, labels: np.ndarray) -> float:
    y_true = np.asarray(y_true)
    labels = np.asarray(labels)
    true_labs = np.unique(y_true)
    pred_labs = np.unique(labels)
    W = np.zeros((len(pred_labs), len(true_labs)), dtype=np.int64)
    for i, p in enumerate(pred_labs):
        for j, t in enumerate(true_labs):
            W[i, j] = np.sum((labels == p) & (y_true == t))
    row_ind, col_ind = linear_sum_assignment(W.max() - W)
    return float(W[row_ind, col_ind].sum() / len(y_true))


def safe_metrics(X: np.ndarray, y_true: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    labels = np.asarray(labels)
    mask = labels != -1
    out = {
        "noise": float((~mask).mean()),
        "coverage": float(mask.mean()),
        "n_clusters": float(len(set(labels[mask]))),
    }
    if mask.sum() < 2 or len(np.unique(labels[mask])) < 2:
        out.update({"ari": np.nan, "nmi": np.nan, "acc": np.nan, "purity": np.nan, "silhouette": np.nan})
        return out

    Xm = X[mask]
    ym = y_true[mask]
    lm = labels[mask]

    try:
        sil = silhouette_score(Xm, lm)
    except Exception:
        sil = np.nan

    purity = 0
    for c in np.unique(lm):
        idx = lm == c
        _, counts = np.unique(ym[idx], return_counts=True)
        purity += counts.max()
    purity = purity / len(ym)

    out.update({
        "ari": float(adjusted_rand_score(ym, lm)),
        "nmi": float(normalized_mutual_info_score(ym, lm)),
        "acc": float(clustering_accuracy(ym, lm)),
        "purity": float(purity),
        "silhouette": float(sil),
    })
    return out


class ScalarField(nn.Module):
    def __init__(self, dim: int, hidden: Tuple[int, ...] = (128, 128), dropout: float = 0.0):
        super().__init__()
        layers: List[nn.Module] = [nn.LayerNorm(dim)]
        prev = dim
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU()]
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def fit_gaussian_reference(X: np.ndarray, eps: float = 1e-4) -> Tuple[np.ndarray, np.ndarray]:
    mu = X.mean(axis=0).astype(np.float32)
    cov = np.atleast_2d(np.cov(X.T)).astype(np.float32)
    cov = cov + eps * np.eye(X.shape[1], dtype=np.float32)
    return mu, cov


def sample_gaussian_reference(mu: np.ndarray, cov: np.ndarray, n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.multivariate_normal(mu, cov, size=n).astype(np.float32)


def train_scalar_field(
    X: np.ndarray,
    X_ref: np.ndarray,
    hidden: Tuple[int, ...],
    epochs: int,
    batch_size: int,
    lr: float,
    device: str,
    dropout: float = 0.0,
) -> ScalarField:
    model = ScalarField(dim=X.shape[1], hidden=hidden, dropout=dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    bce = nn.BCEWithLogitsLoss()

    X_all = np.vstack([X, X_ref]).astype(np.float32)
    y_all = np.concatenate([
        np.ones(len(X), dtype=np.float32),
        np.zeros(len(X_ref), dtype=np.float32),
    ])[:, None]

    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.tensor(X_all), torch.tensor(y_all)),
        batch_size=batch_size,
        shuffle=True,
    )

    model.train()
    for epoch in range(epochs):
        losses = []
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad(set_to_none=True)
            loss = bce(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            losses.append(float(loss.item()))
        if epoch % max(1, epochs // 5) == 0:
            print(f"Epoch {epoch:03d} | loss={np.mean(losses):.4f}")
    return model


def dggc_transform(
    X: np.ndarray,
    model: ScalarField,
    flow_steps: int,
    flow_step_size: float,
    device: str,
    renormalize: bool = False,
) -> np.ndarray:
    model.eval()
    x = torch.tensor(X, dtype=torch.float32, device=device)

    for _ in range(flow_steps):
        x = x.detach().requires_grad_(True)
        score = model(x).sum()
        grad = torch.autograd.grad(score, x, create_graph=False)[0]
        grad = grad / (grad.norm(dim=1, keepdim=True) + 1e-6)
        x = x + flow_step_size * grad

    X_out = x.detach().cpu().numpy().astype(np.float32)
    if renormalize:
        X_out = normalize(X_out).astype(np.float32)
    return X_out


def standardize_transform(X: np.ndarray) -> np.ndarray:
    return StandardScaler().fit_transform(X).astype(np.float32)


def pca_transform(X: np.ndarray, max_components: int = 10) -> np.ndarray:
    n_components = min(max_components, X.shape[1], len(X) - 1)
    return PCA(n_components=n_components, random_state=42).fit_transform(StandardScaler().fit_transform(X)).astype(np.float32)


def whitening_transform(X: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    Xc = X - X.mean(axis=0, keepdims=True)
    cov = np.atleast_2d(np.cov(Xc, rowvar=False))
    vals, vecs = np.linalg.eigh(cov)
    vals = np.maximum(vals, eps)
    W = vecs @ np.diag(1.0 / np.sqrt(vals)) @ vecs.T
    return (Xc @ W).astype(np.float32)


def cosine_transform(X: np.ndarray) -> np.ndarray:
    return normalize(X).astype(np.float32)


def local_scaling_transform(X: np.ndarray, k: int = 10) -> np.ndarray:
    n_neighbors = min(k + 1, len(X))
    dists, _ = NearestNeighbors(n_neighbors=n_neighbors).fit(X).kneighbors(X)
    r = dists[:, -1:]
    return (X / (r + 1e-8)).astype(np.float32)


def run_hdbscan_grid(
    X: np.ndarray,
    y: np.ndarray,
    method: str,
    dataset: str,
    min_cluster_sizes: List[int],
    min_samples_values: List[int],
    run: int = 0,
) -> pd.DataFrame:
    rows = []
    for mcs in min_cluster_sizes:
        for ms in min_samples_values:
            t0 = time.time()
            labels = hdbscan.HDBSCAN(min_cluster_size=int(mcs), min_samples=int(ms)).fit_predict(X)
            rows.append({
                "dataset": dataset,
                "method": method,
                "run": run,
                "min_cluster_size": mcs,
                "min_samples": ms,
                "runtime_cluster": time.time() - t0,
                **safe_metrics(X, y, labels),
            })
    return pd.DataFrame(rows)


def summarize_grid_average(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby(["dataset", "method"], as_index=False).agg(
        ari_mean=("ari", "mean"), ari_std=("ari", "std"),
        nmi_mean=("nmi", "mean"), nmi_std=("nmi", "std"),
        acc_mean=("acc", "mean"), acc_std=("acc", "std"),
        purity_mean=("purity", "mean"), purity_std=("purity", "std"),
        silhouette_mean=("silhouette", "mean"), silhouette_std=("silhouette", "std"),
        noise_mean=("noise", "mean"), noise_std=("noise", "std"),
        coverage_mean=("coverage", "mean"), coverage_std=("coverage", "std"),
        n_clusters_mean=("n_clusters", "mean"), n_clusters_std=("n_clusters", "std"),
    )


def summarize_at_best_dggc_grid(df: pd.DataFrame, score_col: str = "nmi") -> pd.DataFrame:
    """
    Select the HDBSCAN grid that maximizes DGGC average score, then report all methods
    on that same grid, averaged across runs.
    """
    dggc = df[df["method"] == "DGGC"].copy()
    grid_score = (
        dggc.groupby(["dataset", "min_cluster_size", "min_samples"], as_index=False)[score_col]
        .mean()
        .sort_values(["dataset", score_col], ascending=[True, False])
    )
    best = grid_score.groupby("dataset", as_index=False).head(1)

    parts = []
    for _, row in best.iterrows():
        sub = df[
            (df["dataset"] == row["dataset"]) &
            (df["min_cluster_size"] == row["min_cluster_size"]) &
            (df["min_samples"] == row["min_samples"])
        ].copy()
        sub["selected_by"] = f"DGGC_best_{score_col}"
        parts.append(sub)

    selected = pd.concat(parts, ignore_index=True)
    summary = selected.groupby(["dataset", "method"], as_index=False).agg(
        ari_mean=("ari", "mean"), ari_std=("ari", "std"),
        nmi_mean=("nmi", "mean"), nmi_std=("nmi", "std"),
        acc_mean=("acc", "mean"), acc_std=("acc", "std"),
        purity_mean=("purity", "mean"), purity_std=("purity", "std"),
        silhouette_mean=("silhouette", "mean"), silhouette_std=("silhouette", "std"),
        noise_mean=("noise", "mean"), noise_std=("noise", "std"),
        coverage_mean=("coverage", "mean"), coverage_std=("coverage", "std"),
        n_clusters_mean=("n_clusters", "mean"), n_clusters_std=("n_clusters", "std"),
    )
    return summary, best
