
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_20newsgroups
from sklearn.preprocessing import normalize

from dggc_common import (
    seed_everything, ensure_dir, fit_gaussian_reference, sample_gaussian_reference,
    train_scalar_field, dggc_transform, standardize_transform, pca_transform,
    whitening_transform, cosine_transform, local_scaling_transform, run_hdbscan_grid,
    summarize_grid_average, summarize_at_best_dggc_grid
)


def load_text_dataset(name: str, max_samples: int, seed: int):
    rng = np.random.default_rng(seed)

    if name == "20NG":
        data = fetch_20newsgroups(
            subset="all",
            remove=("headers", "footers", "quotes"),
        )
        texts = np.array(data.data, dtype=object)
        y = np.array(data.target)
    elif name == "AGNews":
        from datasets import load_dataset
        ds = load_dataset("ag_news", split="test")
        texts = np.array(ds["text"], dtype=object)
        y = np.array(ds["label"])
    elif name == "DBPedia":
        from datasets import load_dataset
        ds = load_dataset("dbpedia_14", split="test")
        texts = np.array(ds["content"], dtype=object)
        y = np.array(ds["label"])
    else:
        raise ValueError(f"Unknown text dataset: {name}")

    if max_samples and len(texts) > max_samples:
        idx = rng.choice(len(texts), size=max_samples, replace=False)
        texts = texts[idx]
        y = y[idx]

    return texts.tolist(), y.astype(int)


def embed_texts(texts, model_name: str, batch_size: int, device: str) -> np.ndarray:
    try:
        from sentence_transformers import SentenceTransformer
    except Exception as e:
        raise RuntimeError("Install sentence-transformers: pip install sentence-transformers") from e

    print(f"Loading text encoder: {model_name}")
    model = SentenceTransformer(model_name, device=device)
    X = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return X.astype(np.float32)


def maybe_umap(X: np.ndarray, seed: int):
    try:
        import umap
    except Exception:
        print("UMAP is not installed. Skipping.")
        return None
    from sklearn.preprocessing import StandardScaler
    Xs = StandardScaler().fit_transform(X)
    return umap.UMAP(
        n_components=min(10, X.shape[1]),
        n_neighbors=15,
        min_dist=0.05,
        random_state=seed,
    ).fit_transform(Xs).astype(np.float32)


def maybe_tsne(X: np.ndarray, seed: int):
    from sklearn.manifold import TSNE
    from sklearn.preprocessing import StandardScaler
    n = len(X)
    perplexity = min(30, max(5, (n - 1) // 5))
    Xs = StandardScaler().fit_transform(X)
    kwargs = dict(
        n_components=2,
        perplexity=perplexity,
        init="pca",
        learning_rate="auto",
        random_state=seed,
    )
    try:
        return TSNE(max_iter=1000, **kwargs).fit_transform(Xs).astype(np.float32)
    except TypeError:
        return TSNE(n_iter=1000, **kwargs).fit_transform(Xs).astype(np.float32)


def evaluate_dataset(dataset: str, run: int, args) -> pd.DataFrame:
    seed = args.seed + run
    seed_everything(seed)

    texts, y = load_text_dataset(dataset, args.max_samples, seed)
    X = embed_texts(texts, args.encoder, args.batch_size, args.device)
    X = normalize(X).astype(np.float32)
    print(f"{dataset}: embeddings={X.shape}")

    mu, cov = fit_gaussian_reference(X)
    X_ref = sample_gaussian_reference(mu, cov, len(X), seed + 123)

    hidden = tuple(args.hidden)
    print(f"Training DGGC | dataset={dataset} run={run}")
    model = train_scalar_field(
        X, X_ref,
        hidden=hidden,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=args.device,
        dropout=args.dropout,
    )

    X_dggc = dggc_transform(
        X, model,
        flow_steps=args.flow_steps,
        flow_step_size=args.flow_step_size,
        device=args.device,
        renormalize=True,
    )

    methods = {
        "RAW": X,
        "Standardize": standardize_transform(X),
        "PCA": pca_transform(X),
        "Whitening": whitening_transform(X),
        "Cosine": cosine_transform(X),
        "LocalScaling": local_scaling_transform(X, k=10),
        "DGGC": X_dggc,
    }

    if not args.skip_umap:
        U = maybe_umap(X, seed)
        if U is not None:
            methods["UMAP"] = U

    if not args.skip_tsne:
        methods["t-SNE"] = maybe_tsne(X, seed)

    out = []
    for name, Xm in methods.items():
        print(f"Evaluating {dataset} run={run} method={name}")
        df = run_hdbscan_grid(
            Xm, y, name, dataset,
            args.min_cluster_sizes,
            args.min_samples_values,
            run=run,
        )
        out.append(df)
    return pd.concat(out, ignore_index=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="text_results")
    parser.add_argument("--datasets", nargs="+", default=["20NG", "AGNews", "DBPedia"])
    parser.add_argument("--max_samples", type=int, default=5000)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--encoder", default="BAAI/bge-base-en-v1.5")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden", nargs="+", type=int, default=[128, 128])
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--flow_steps", type=int, default=100)
    parser.add_argument("--flow_step_size", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--skip_umap", action="store_true")
    parser.add_argument("--skip_tsne", action="store_true")
    parser.add_argument("--min_cluster_sizes", nargs="+", type=int, default=[10, 20, 30, 50, 80])
    parser.add_argument("--min_samples_values", nargs="+", type=int, default=[3, 5, 10, 15, 20])
    args = parser.parse_args()

    out_dir = Path(args.out)
    ensure_dir(out_dir)

    dfs = []
    for dataset in args.datasets:
        for run in range(args.runs):
            df = evaluate_dataset(dataset, run, args)
            df.to_csv(out_dir / f"{dataset}_run{run}_grid_results.csv", index=False)
            dfs.append(df)

    full = pd.concat(dfs, ignore_index=True)
    full.to_csv(out_dir / "text_embeddings_results.csv", index=False)

    summary = summarize_grid_average(full)
    summary.to_csv(out_dir / "text_embeddings_summary_grid_average.csv", index=False)

    best_summary, best_grid = summarize_at_best_dggc_grid(full, score_col="nmi")
    best_summary.to_csv(out_dir / "text_embeddings_summary_at_best_dggc_grid.csv", index=False)
    best_grid.to_csv(out_dir / "text_best_dggc_grid.csv", index=False)

    print(summary)


if __name__ == "__main__":
    main()
