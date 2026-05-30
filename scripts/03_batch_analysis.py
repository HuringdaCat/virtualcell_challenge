"""Batch effect detection via PCA colored by job_id.

Outputs figures/batch_pca.png
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.decomposition import PCA

DATA = Path(__file__).parent.parent / "data"
FIGURES = Path(__file__).parent.parent / "figures"
FIGURES.mkdir(exist_ok=True)


def r_squared_categorical(labels: np.ndarray, values: np.ndarray) -> float:
    """R² of a categorical variable explaining a continuous one (one-way ANOVA R²)."""
    grand_mean = values.mean()
    ss_total = ((values - grand_mean) ** 2).sum()
    if ss_total == 0:
        return 0.0
    ss_between = sum(
        ((values[labels == g] - grand_mean) ** 2).sum()
        - ((values[labels == g] - values[labels == g].mean()) ** 2).sum()
        for g in np.unique(labels)
    )
    return max(0.0, ss_between / ss_total)


def main():
    print("Loading normalized expression...")
    normed = pd.read_parquet(DATA / "normed_logcpm.parquet")  # genes × samples
    print(f"  Shape: {normed.shape}")

    print("Loading metadata for job labels...")
    meta = pd.read_parquet(DATA / "train_metadata.parquet")
    meta = meta[meta["sequenced_id"].isin(normed.columns)]
    meta = meta.set_index("sequenced_id")

    # Align sample order
    common = [s for s in normed.columns if s in meta.index]
    X = normed[common].values.T.astype(np.float32)  # (n_samples, n_genes)
    job_labels = meta.loc[common, "job_id"].values
    print(f"  Samples with metadata: {len(common):,}")

    print("Running PCA (50 components)...")
    pca = PCA(n_components=50, svd_solver="randomized", random_state=42)
    coords = pca.fit_transform(X)  # (n_samples, 50)
    print(f"  Variance explained by PC1: {pca.explained_variance_ratio_[0]:.3f}")
    print(f"  Variance explained by PC2: {pca.explained_variance_ratio_[1]:.3f}")

    # R² of job_id on PC1 and PC2
    r2_pc1 = r_squared_categorical(job_labels, coords[:, 0])
    r2_pc2 = r_squared_categorical(job_labels, coords[:, 1])
    print(f"\n  R²(job_id ~ PC1): {r2_pc1:.3f}")
    print(f"  R²(job_id ~ PC2): {r2_pc2:.3f}")
    if r2_pc1 > 0.1:
        print("  *** Batch effects detected (R² > 0.1 on PC1) — per-job DMSO subtraction is important ***")
    else:
        print("  Batch effects modest on PC1.")

    # Plot
    jobs = sorted(set(job_labels))
    colors = plt.cm.tab10(np.linspace(0, 1, len(jobs)))
    fig, ax = plt.subplots(figsize=(8, 6))
    for job, color in zip(jobs, colors):
        mask = job_labels == job
        ax.scatter(coords[mask, 0], coords[mask, 1], s=1, alpha=0.3,
                   color=color, label=job, rasterized=True)
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
    ax.set_title(f"PCA by job  |  R²(PC1)={r2_pc1:.2f}  R²(PC2)={r2_pc2:.2f}")
    ax.legend(markerscale=5, loc="best")
    plt.tight_layout()
    out_path = FIGURES / "batch_pca.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
