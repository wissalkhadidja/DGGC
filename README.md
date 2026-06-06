
# DGGC: Density-Guided Geometric Conditioning

This repository contains the experimental code for DGGC, a post-hoc geometric conditioning method for density-based clustering in frozen embedding spaces.

## Files

- `dggc_common.py`: shared DGGC model, preprocessing baselines, HDBSCAN evaluation, summaries.
- `run_synthetic.py`: synthetic geometric stress-test experiments.
- `run_text.py`: frozen text embedding experiments.
- `run_vision.py`: frozen visual embedding experiments with ResNet-50.

## Installation

```bash
pip install numpy pandas scipy scikit-learn torch hdbscan umap-learn tqdm
pip install sentence-transformers datasets
pip install torchvision
```

## HDBSCAN grid

All scripts use the same default HDBSCAN grid:

```text
min_cluster_size = {10, 20, 30, 50, 80}
min_samples      = {3, 5, 10, 15, 20}
```

This gives 25 clustering configurations per representation.

## Synthetic experiments

Quick test:

```bash
python run_synthetic.py --out synthetic_test --datasets gaussian_blobs --dims 2 10 --n_samples 2000 --runs 2 --epochs 20 --flow_steps 50 --device cpu
```

Full run:

```bash
python run_synthetic.py \
  --out synthetic_results \
  --datasets gaussian_blobs density_bridge overlapping_density_blobs imbalanced_anisotropic hubness_stress \
  --dims 2 5 10 20 32 64 128 \
  --n_samples 10000 \
  --runs 30 \
  --epochs 100 \
  --flow_steps 100
```

## Text experiments

Quick test:

```bash
python run_text.py --out text_test --datasets 20NG --max_samples 1000 --runs 1 --epochs 10 --flow_steps 50 --skip_tsne
```

Recommended:

```bash
python run_text.py \
  --out text_results \
  --datasets 20NG AGNews DBPedia \
  --max_samples 5000 \
  --runs 3 \
  --encoder BAAI/bge-base-en-v1.5 \
  --epochs 100 \
  --flow_steps 100
```

## Vision experiments

Quick test:

```bash
python run_vision.py --out vision_test --datasets CIFAR10 --max_samples 1000 --runs 1 --epochs 10 --flow_steps 30 --device cpu --skip_tsne
```

Recommended:

```bash
python run_vision.py \
  --out vision_results \
  --datasets CIFAR10 CIFAR100 STL10 \
  --max_samples 5000 \
  --stl_samples 1000 \
  --runs 3 \
  --epochs 100 \
  --flow_steps 50
```

## Outputs

Each script writes:

- `*_grid_results.csv`: full HDBSCAN grid results.
- `*_summary_grid_average.csv`: mean and std averaged across the complete grid.
- `*_summary_at_best_dggc_grid.csv`: all methods evaluated at the HDBSCAN configuration that maximizes DGGC performance.
- `*_best_dggc_grid.csv`: selected DGGC grid.

## Notes

- DGGC is trained using a contrastive scalar field between empirical embeddings and a Gaussian reference distribution.
- PCA and UMAP output dimension is `min(10, d)`.
- Local Scaling uses `k=10`.
- t-SNE uses PCA initialization, automatic learning rate, and adaptive perplexity capped at 30.
