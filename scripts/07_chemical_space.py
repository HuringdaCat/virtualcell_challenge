"""Chemical space analysis: UMAP, coverage, and nearest-neighbor distance.

Outputs:
  figures/chemical_umap.png
  figures/coverage_analysis.png
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import pairwise_distances

DATA = Path(__file__).parent.parent / "data"
FIGURES = Path(__file__).parent.parent / "figures"
FIGURES.mkdir(exist_ok=True)


def main():
    print("Loading chemical features and targets...")
    features = pd.read_parquet(DATA / "chemical_features.parquet")
    chem = pd.read_parquet(DATA / "train_chemistry.parquet")

    # Determine seen vs unseen compounds
    targets = pd.read_parquet(DATA / "compound_delta_targets.parquet")
    seen_ids = set(targets.index.tolist())
    compound_ids = features.index.tolist()
    seen_mask = np.array([c in seen_ids for c in compound_ids])
    print(f"  Seen: {seen_mask.sum():,}  |  Unseen: {(~seen_mask).sum():,}")

    # Morgan bits only for Jaccard-based UMAP
    morgan_cols = [c for c in features.columns if c.startswith("morgan_")]
    X_morgan = features[morgan_cols].values.astype(np.float32)

    # Physchem for coloring
    chem_indexed = chem.set_index("compound").reindex(compound_ids)
    logp_vals = chem_indexed["log_p"].fillna(0).values

    # --- UMAP ---
    print("Running UMAP (Jaccard metric on Morgan bits)...")
    try:
        import umap
        reducer = umap.UMAP(
            n_components=2, n_neighbors=15, min_dist=0.1,
            metric="jaccard", random_state=42, low_memory=True,
            verbose=False,
        )
        coords = reducer.fit_transform(X_morgan)
        print("  UMAP done.")

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        # Panel 1: seen vs unseen
        ax = axes[0]
        ax.scatter(coords[~seen_mask, 0], coords[~seen_mask, 1],
                   s=1, alpha=0.2, color="steelblue", label="Unseen", rasterized=True)
        ax.scatter(coords[seen_mask, 0], coords[seen_mask, 1],
                   s=2, alpha=0.5, color="crimson", label="Seen (training)", rasterized=True)
        ax.set_title("Chemical space: seen vs unseen")
        ax.set_xlabel("UMAP 1"); ax.set_ylabel("UMAP 2")
        ax.legend(markerscale=5)

        # Panel 2: colored by log_p
        ax = axes[1]
        sc = ax.scatter(coords[:, 0], coords[:, 1], c=logp_vals,
                        s=1, alpha=0.3, cmap="RdYlBu_r", vmin=-5, vmax=10, rasterized=True)
        plt.colorbar(sc, ax=ax, label="log P")
        ax.set_title("Chemical space: lipophilicity (log P)")
        ax.set_xlabel("UMAP 1"); ax.set_ylabel("UMAP 2")

        plt.tight_layout()
        out_path = FIGURES / "chemical_umap.png"
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        print(f"Saved: {out_path}")
    except Exception as e:
        print(f"  UMAP failed: {e} — skipping UMAP plot")

    # --- Coverage analysis: nearest-neighbor Tanimoto distance ---
    print("\nComputing nearest-neighbor distances (unseen → seen)...")
    X_seen = X_morgan[seen_mask]
    X_unseen = X_morgan[~seen_mask]

    if len(X_unseen) == 0:
        print("  All compounds are seen — no coverage analysis needed.")
        return

    # Compute pairwise Jaccard distances in batches to manage memory
    batch = 500
    nn_dists = []
    for i in range(0, len(X_unseen), batch):
        chunk = X_unseen[i:i + batch]
        dists = pairwise_distances(chunk, X_seen, metric="jaccard")
        nn_dists.append(dists.min(axis=1))
        if i % (batch * 10) == 0:
            print(f"  [{i}/{len(X_unseen)}]")
    nn_dists = np.concatenate(nn_dists)

    # Tanimoto similarity = 1 - Jaccard distance
    nn_sim = 1.0 - nn_dists

    print(f"\nNearest-neighbor Tanimoto similarity (unseen → seen):")
    for threshold in [0.2, 0.3, 0.4, 0.5, 0.6]:
        frac = (nn_sim >= threshold).mean()
        print(f"  Tanimoto >= {threshold:.1f}: {100*frac:.1f}% of unseen compounds")

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hist(nn_sim, bins=50, color="steelblue", edgecolor="white", linewidth=0.3)
    ax.axvline(0.4, color="red", linestyle="--", label="Tanimoto = 0.4 (analog threshold)")
    ax.set_xlabel("Nearest-neighbor Tanimoto similarity (unseen → seen)")
    ax.set_ylabel("Number of unseen compounds")
    ax.set_title("Chemical space coverage")
    ax.legend()
    plt.tight_layout()
    out_path = FIGURES / "coverage_analysis.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
