
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler

from dggc_common import (
    seed_everything, ensure_dir, fit_gaussian_reference, sample_gaussian_reference,
    train_scalar_field, dggc_transform, standardize_transform, pca_transform,
    whitening_transform, cosine_transform, local_scaling_transform, run_hdbscan_grid,
    summarize_grid_average, summarize_at_best_dggc_grid
)


def embed_to_dim(X2: np.ndarray, dim: int, seed: int) -> np.ndarray:
    if dim == X2.shape[1]:
        return X2.astype(np.float32)
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(X2.shape[1], dim)).astype(np.float32)
    A /= np.linalg.norm(A, axis=0, keepdims=True) + 1e-8
    X = X2 @ A
    noise = 0.01 * rng.normal(size=X.shape)
    return (X + noise).astype(np.float32)


def make_gaussian_blobs(n: int, dim: int, seed: int):
    X2, y = make_blobs(
        n_samples=n,
        centers=[[-5, 0], [0, 5], [5, 0]],
        cluster_std=[0.75, 0.85, 0.75],
        random_state=seed,
    )
    return embed_to_dim(X2, dim, seed), y


def make_density_bridge(n: int, dim: int, seed: int):
    rng = np.random.default_rng(seed)
    n1 = n // 3
    n2 = n // 3
    nb = n - n1 - n2
    c1 = rng.normal(loc=[-4, 0], scale=[0.7, 0.7], size=(n1, 2))
    c2 = rng.normal(loc=[4, 0], scale=[0.7, 0.7], size=(n2, 2))
    t = rng.uniform(-3.2, 3.2, size=(nb, 1))
    bridge = np.hstack([t, rng.normal(0, 0.22, size=(nb, 1))])
    X2 = np.vstack([c1, c2, bridge])
    y = np.array([0] * n1 + [1] * n2 + [2] * nb)
    return embed_to_dim(X2, dim, seed), y


def make_overlapping_density_blobs(n: int, dim: int, seed: int):
    X2, y = make_blobs(
        n_samples=n,
        centers=[[-2, 0], [0, 0.8], [2, 0]],
        cluster_std=[1.2, 1.3, 1.2],
        random_state=seed,
    )
    return embed_to_dim(X2, dim, seed), y


def make_imbalanced_anisotropic(n: int, dim: int, seed: int):
    rng = np.random.default_rng(seed)
    sizes = [int(0.60*n), int(0.25*n)]
    sizes.append(n - sum(sizes))
    means = np.array([[-4, 0], [1, 2], [4, -1]])
    covs = [
        np.array([[3.0, 1.2], [1.2, 0.5]]),
        np.array([[0.3, 0.0], [0.0, 2.0]]),
        np.array([[1.0, -0.8], [-0.8, 1.2]]),
    ]
    Xs, ys = [], []
    for i, (s, m, c) in enumerate(zip(sizes, means, covs)):
        Xs.append(rng.multivariate_normal(m, c, size=s))
        ys.extend([i] * s)
    X2 = np.vstack(Xs)
    return embed_to_dim(X2, dim, seed), np.array(ys)


def make_hubness_stress(n: int, dim: int, seed: int):
    X, y = make_gaussian_blobs(n, dim, seed)
    rng = np.random.default_rng(seed)
    hub = rng.normal(0, 0.15, size=(max(20, n // 100), dim)).astype(np.float32)
    labels = rng.integers(0, 3, size=len(hub))
    X = np.vstack([X, hub])
    y = np.concatenate([y, labels])
    return X.astype(np.float32), y


GENERATORS = {
    "gaussian_blobs": make_gaussian_blobs,
    "density_bridge": make_density_bridge,
    "overlapping_density_blobs": make_overlapping_density_blobs,
    "imbalanced_anisotropic": make_imbalanced_anisotropic,
    "hubness_stress": make_hubness_stress,
}


def evaluate_one(dataset: str, dim: int, run: int, args) -> pd.DataFrame:
    seed = args.seed + 1000 * run + dim
    seed_everything(seed)
    X, y = GENERATORS[dataset](args.n_samples, dim, seed)
    X = StandardScaler().fit_transform(X).astype(np.float32)

    mu, cov = fit_gaussian_reference(X)
    X_ref = sample_gaussian_reference(mu, cov, len(X), seed + 123)

    print(f"Training DGGC | dataset={dataset} dim={dim} run={run}")
    model = train_scalar_field(
        X, X_ref,
        hidden=(128, 128),
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=args.device,
        dropout=0.0,
    )
    X_dggc = dggc_transform(X, model, args.flow_steps, args.flow_step_size, args.device)

    methods = {
        "RAW": X,
        "Standardize": standardize_transform(X),
        "PCA": pca_transform(X),
        "Whitening": whitening_transform(X),
        "Cosine": cosine_transform(X),
        "LocalScaling": local_scaling_transform(X, k=10),
        "DGGC": X_dggc,
    }

    out = []
    for name, Xm in methods.items():
        print(f"Evaluating {dataset} dim={dim} run={run} method={name}")
        df = run_hdbscan_grid(
            Xm, y, name, dataset,
            args.min_cluster_sizes,
            args.min_samples_values,
            run=run,
        )
        df["dim"] = dim
        out.append(df)
    return pd.concat(out, ignore_index=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="synthetic_results")
    parser.add_argument("--datasets", nargs="+", default=list(GENERATORS.keys()))
    parser.add_argument("--dims", nargs="+", type=int, default=[2, 5, 10, 20, 32, 64, 128])
    parser.add_argument("--n_samples", type=int, default=10000)
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--flow_steps", type=int, default=100)
    parser.add_argument("--flow_step_size", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--min_cluster_sizes", nargs="+", type=int, default=[10, 20, 30, 50, 80])
    parser.add_argument("--min_samples_values", nargs="+", type=int, default=[3, 5, 10, 15, 20])
    args = parser.parse_args()

    out_dir = Path(args.out)
    ensure_dir(out_dir)

    dfs = []
    for dataset in args.datasets:
        for dim in args.dims:
            for run in range(args.runs):
                df = evaluate_one(dataset, dim, run, args)
                df.to_csv(out_dir / f"{dataset}_dim{dim}_run{run}_grid.csv", index=False)
                dfs.append(df)

    full = pd.concat(dfs, ignore_index=True)
    full.to_csv(out_dir / "synthetic_grid_results.csv", index=False)

    summary = summarize_grid_average(full)
    summary.to_csv(out_dir / "synthetic_summary_grid_average.csv", index=False)

    best_summary, best_grid = summarize_at_best_dggc_grid(full, score_col="nmi")
    best_summary.to_csv(out_dir / "synthetic_summary_at_best_dggc_grid.csv", index=False)
    best_grid.to_csv(out_dir / "synthetic_best_dggc_grid.csv", index=False)

    print(summary)


if __name__ == "__main__":
    main()
