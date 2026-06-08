"""Generate README-ready figures:

  figures/readme_training_curve.png  — model comparison + ensemble alpha sweep
  figures/readme_chemical_space.png  — UMAP (seen/unseen) + log P coloring
"""

import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
from sklearn.linear_model import RidgeCV
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import train_test_split

DATA = Path(__file__).parent.parent / "data"
FIGURES = Path(__file__).parent.parent / "figures"
FIGURES.mkdir(exist_ok=True)

RIDGE_ALPHAS = np.array([0.01, 0.1, 1.0, 10.0, 100.0], dtype=np.float64)
ENSEMBLE_GRID = np.linspace(0.0, 1.0, 21)


# ── helpers ──────────────────────────────────────────────────────────────────

def wmse_per_compound(y_true, y_pred, w):
    return (w * (y_pred - y_true) ** 2).sum(axis=1)


# ── plot 1: training curve ────────────────────────────────────────────────────

def make_training_curve():
    print("Loading data for training curve...")
    features = pd.read_parquet(DATA / "chemical_features.parquet")
    targets  = pd.read_parquet(DATA / "compound_delta_targets.parquet")
    chem     = pd.read_parquet(DATA / "train_chemistry.parquet")
    weights  = pd.read_parquet(DATA / "weights.parquet")

    features.index  = features.index.astype(str)
    targets.index   = targets.index.astype(str)
    targets.columns = targets.columns.astype(str)
    chem["compound"]          = chem["compound"].astype(str)
    chem["user_compound_id"]  = chem["user_compound_id"].astype(str)
    weights.index   = weights.index.astype(str)
    weights.columns = weights.columns.astype(str)

    seen_ids = targets.index.intersection(features.index)
    compound_to_user = chem.drop_duplicates("compound").set_index("compound")["user_compound_id"]
    mapped = compound_to_user.reindex(seen_ids)
    valid  = mapped.notna() & mapped.isin(weights.columns)
    seen_ids  = seen_ids[valid].tolist()
    user_ids  = mapped[valid].tolist()

    X_full  = features.loc[seen_ids].values.astype(np.float32)
    target_df = targets.loc[seen_ids].reindex(columns=weights.index)
    Y  = target_df.values.astype(np.float32)
    W  = weights.reindex(index=target_df.columns, columns=user_ids).T.values.astype(np.float32)
    X_morgan = X_full[:, :2048]

    # 20% held-out validation split (fast, no full CV)
    idx = np.arange(len(seen_ids))
    tr, va = train_test_split(idx, test_size=0.20, random_state=42)

    print(f"  Train: {len(tr):,}  Val: {len(va):,}")
    print("  Fitting Ridge...")
    ridge = RidgeCV(alphas=RIDGE_ALPHAS, cv=5)
    ridge.fit(X_full[tr], Y[tr])

    print("  Fitting KNN...")
    knn = KNeighborsRegressor(n_neighbors=5, metric="jaccard", weights="distance",
                               algorithm="brute", n_jobs=-1)
    knn.fit(X_morgan[tr], Y[tr])

    pred_r = ridge.predict(X_full[va]).astype(np.float32)
    pred_k = knn.predict(X_morgan[va]).astype(np.float32)
    y_va   = Y[va];  w_va = W[va]

    # Ensemble alpha sweep
    alphas, wmse_all = [], []
    for a in ENSEMBLE_GRID:
        pred_e = a * pred_r + (1.0 - a) * pred_k
        wmse_e = wmse_per_compound(y_va, pred_e, w_va).mean()
        alphas.append(float(a))
        wmse_all.append(float(wmse_e))

    wmse_r = wmse_per_compound(y_va, pred_r, w_va).mean()
    wmse_k = wmse_per_compound(y_va, pred_k, w_va).mean()
    best_a = alphas[int(np.argmin(wmse_all))]

    # ── figure ──
    fig = plt.figure(figsize=(12, 5))
    fig.patch.set_facecolor("#0d1117")
    gs = gridspec.GridSpec(1, 2, figure=fig, wspace=0.35)

    dark_ax_kw = dict(facecolor="#161b22")
    GOLD  = "#f0c040"
    BLUE  = "#4f9cf9"
    RED   = "#ff6b6b"
    GREY  = "#8b949e"
    WHITE = "#e6edf3"

    # Left: bar chart
    ax1 = fig.add_subplot(gs[0], **dark_ax_kw)
    models = ["Ridge", "KNN", "Ensemble\n(α=%.1f)" % best_a]
    scores = [wmse_r, wmse_k, min(wmse_all)]
    colors = [BLUE, RED, GOLD]
    bars = ax1.bar(models, scores, color=colors, width=0.5, zorder=3)
    ax1.set_ylim(min(scores) * 0.98, max(scores) * 1.005)
    for bar, val in zip(bars, scores):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.00015,
                 f"{val:.4f}", ha="center", va="bottom", color=WHITE, fontsize=9,
                 fontweight="bold")
    ax1.set_ylabel("Weighted MSE (lower is better)", color=WHITE, fontsize=10)
    ax1.set_title("Model Comparison (held-out 20%)", color=WHITE, fontsize=11, pad=10)
    ax1.tick_params(colors=WHITE, labelsize=9)
    for spine in ax1.spines.values():
        spine.set_edgecolor("#30363d")
    ax1.yaxis.grid(True, color="#30363d", zorder=0)
    ax1.set_axisbelow(True)

    # Right: alpha sweep
    ax2 = fig.add_subplot(gs[1], **dark_ax_kw)
    ax2.plot(alphas, wmse_all, color=GOLD, linewidth=2.5, zorder=3)
    ax2.axhline(wmse_r, color=BLUE, linestyle="--", linewidth=1.2, label=f"Ridge  {wmse_r:.4f}", zorder=2)
    ax2.axhline(wmse_k, color=RED,  linestyle="--", linewidth=1.2, label=f"KNN    {wmse_k:.4f}", zorder=2)
    best_wmse = min(wmse_all)
    ax2.scatter([best_a], [best_wmse], color=GOLD, s=80, zorder=5)
    ax2.annotate(f"best α={best_a:.2f}\nwMSE={best_wmse:.4f}",
                 xy=(best_a, best_wmse), xytext=(best_a + 0.08, best_wmse + 0.0005),
                 color=GOLD, fontsize=8, arrowprops=dict(arrowstyle="->", color=GOLD))
    ax2.set_xlabel("Ridge blend weight α  (ensemble = α·Ridge + (1−α)·KNN)", color=WHITE, fontsize=9)
    ax2.set_ylabel("Weighted MSE", color=WHITE, fontsize=10)
    ax2.set_title("Ensemble Blend Sweep", color=WHITE, fontsize=11, pad=10)
    ax2.tick_params(colors=WHITE, labelsize=9)
    for spine in ax2.spines.values():
        spine.set_edgecolor("#30363d")
    ax2.yaxis.grid(True, color="#30363d", zorder=0)
    ax2.set_axisbelow(True)
    legend = ax2.legend(fontsize=8, loc="upper right")
    legend.get_frame().set_facecolor("#161b22")
    legend.get_frame().set_edgecolor("#30363d")
    for text in legend.get_texts():
        text.set_color(WHITE)

    out = FIGURES / "readme_training_curve.png"
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved: {out}")


# ── plot 2: chemical space ────────────────────────────────────────────────────

def make_chemical_space():
    print("\nLoading chemical features for space plot...")
    features = pd.read_parquet(DATA / "chemical_features.parquet")
    chem     = pd.read_parquet(DATA / "train_chemistry.parquet")
    targets  = pd.read_parquet(DATA / "compound_delta_targets.parquet")

    seen_ids     = set(targets.index.tolist())
    compound_ids = features.index.tolist()
    seen_mask    = np.array([c in seen_ids for c in compound_ids])

    morgan_cols = [c for c in features.columns if c.startswith("morgan_")]
    X_morgan    = features[morgan_cols].values.astype(np.float32)

    chem_indexed = chem.set_index("compound").reindex(compound_ids)
    logp_vals    = chem_indexed["log_p"].fillna(0).values

    print("Running UMAP...")
    import umap
    reducer = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1,
                        metric="jaccard", random_state=42, low_memory=True, verbose=False)
    coords = reducer.fit_transform(X_morgan)
    print("  UMAP done.")

    n_seen   = seen_mask.sum()
    n_unseen = (~seen_mask).sum()

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.patch.set_facecolor("#0d1117")
    WHITE = "#e6edf3"; GREY = "#8b949e"

    for ax in axes:
        ax.set_facecolor("#161b22")
        ax.tick_params(colors=WHITE, labelsize=8)
        for spine in ax.spines.values():
            spine.set_edgecolor("#30363d")

    # Panel 1: seen vs unseen
    ax = axes[0]
    ax.scatter(coords[~seen_mask, 0], coords[~seen_mask, 1],
               s=1.2, alpha=0.25, color="#4f9cf9", label=f"Unseen ({n_unseen:,})", rasterized=True)
    ax.scatter(coords[seen_mask, 0], coords[seen_mask, 1],
               s=2, alpha=0.6, color="#ff6b6b", label=f"Seen / training ({n_seen:,})", rasterized=True)
    ax.set_title("Chemical space: training coverage", color=WHITE, fontsize=12, pad=10)
    ax.set_xlabel("UMAP 1", color=WHITE); ax.set_ylabel("UMAP 2", color=WHITE)
    legend = ax.legend(markerscale=5, fontsize=9, loc="upper right")
    legend.get_frame().set_facecolor("#161b22"); legend.get_frame().set_edgecolor("#30363d")
    for t in legend.get_texts(): t.set_color(WHITE)

    # Panel 2: log P
    ax = axes[1]
    sc = ax.scatter(coords[:, 0], coords[:, 1], c=logp_vals,
                    s=1.2, alpha=0.35, cmap="RdYlBu_r", vmin=-5, vmax=10, rasterized=True)
    cbar = plt.colorbar(sc, ax=ax)
    cbar.set_label("log P", color=WHITE, fontsize=9)
    cbar.ax.yaxis.set_tick_params(color=WHITE, labelcolor=WHITE)
    ax.set_title("Chemical space: lipophilicity (log P)", color=WHITE, fontsize=12, pad=10)
    ax.set_xlabel("UMAP 1", color=WHITE); ax.set_ylabel("UMAP 2", color=WHITE)

    fig.suptitle("14,031 Compounds — Morgan Fingerprint UMAP (Jaccard metric)",
                 color=WHITE, fontsize=13, y=1.02)
    plt.tight_layout()

    out = FIGURES / "readme_chemical_space.png"
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved: {out}")


if __name__ == "__main__":
    make_training_curve()
    make_chemical_space()
    print("\nDone. Both figures saved to figures/")
