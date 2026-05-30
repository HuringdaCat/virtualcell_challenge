"""Batch effect detection via PCA colored by job_id.

Outputs figures/batch_pca.png and figures/batch_effect_report.html
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime, timezone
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


def weighted_r2(r2_values: np.ndarray, variances: np.ndarray, k: int) -> float:
    """Variance-weighted mean R^2 across the first k principal components."""
    k_eff = min(k, len(r2_values), len(variances))
    if k_eff == 0:
        return 0.0
    w = variances[:k_eff]
    w_sum = float(w.sum())
    if w_sum == 0.0:
        return 0.0
    return float(np.dot(r2_values[:k_eff], w) / w_sum)


def classify_batch_burden(weighted_r2_top20: float) -> str:
    """Simple qualitative label for batch burden severity."""
    if weighted_r2_top20 >= 0.10:
        return "High"
    if weighted_r2_top20 >= 0.05:
        return "Moderate"
    return "Low"


def main():
    print("Loading normalized expression...")
    normed = pd.read_parquet(DATA / "normed_logcpm.parquet")  # genes × samples
    # Normalize sample ID type to avoid string/int mismatches after parquet round-trips.
    normed.columns = normed.columns.astype(str)
    print(f"  Shape: {normed.shape}")

    print("Loading metadata for job labels...")
    meta = pd.read_parquet(DATA / "train_metadata.parquet")
    meta["sequenced_id"] = meta["sequenced_id"].astype(str)
    meta = meta[meta["sequenced_id"].isin(normed.columns)]
    meta = meta.set_index("sequenced_id")

    # Align sample order
    common = [s for s in normed.columns if s in meta.index]
    if not common:
        raise ValueError(
            "No overlapping samples between normed_logcpm columns and metadata sequenced_id. "
            "Check data generation steps and ID formatting."
        )
    X = normed[common].values.T.astype(np.float32)  # (n_samples, n_genes)
    # Ensure a plain ndarray for stable typing and boolean masking operations.
    job_labels = np.asarray(meta.loc[common, "job_id"], dtype=str)
    print(f"  Samples with metadata: {len(common):,}")

    n_components = min(50, X.shape[0], X.shape[1])
    if n_components < 2:
        raise ValueError(
            f"Need at least 2 samples/features for PC1/PC2 plotting, got X.shape={X.shape}."
        )
    print(f"Running PCA ({n_components} components)...")
    pca = PCA(n_components=n_components, svd_solver="randomized", random_state=42)
    coords = pca.fit_transform(X)  # (n_samples, 50)
    var_ratio = pca.explained_variance_ratio_
    print(f"  Variance explained by PC1: {var_ratio[0]:.3f}")
    print(f"  Variance explained by PC2: {var_ratio[1]:.3f}")

    # R² of job_id on PC1 and PC2
    r2_pc1 = r_squared_categorical(job_labels, coords[:, 0])
    r2_pc2 = r_squared_categorical(job_labels, coords[:, 1])
    r2_per_pc = np.array([r_squared_categorical(job_labels, coords[:, i]) for i in range(coords.shape[1])])
    weighted_r2_top10 = weighted_r2(r2_per_pc, var_ratio, 10)
    weighted_r2_top20 = weighted_r2(r2_per_pc, var_ratio, 20)
    weighted_r2_all = weighted_r2(r2_per_pc, var_ratio, len(r2_per_pc))
    burden = classify_batch_burden(weighted_r2_top20)

    print(f"\n  R²(job_id ~ PC1): {r2_pc1:.3f}")
    print(f"  R²(job_id ~ PC2): {r2_pc2:.3f}")
    print(f"  Weighted R²(top 10 PCs): {weighted_r2_top10:.3f}")
    print(f"  Weighted R²(top 20 PCs): {weighted_r2_top20:.3f}")
    print(f"  Weighted R²(all PCs used): {weighted_r2_all:.3f}")
    print(f"  Batch burden: {burden}")

    if r2_pc1 > 0.1 or weighted_r2_top20 >= 0.05:
        print("  *** Batch effects detected (PC1 and/or multi-PC weighted R² criteria met) — per-job DMSO subtraction is important ***")
    else:
        print("  Batch effects modest on PC1.")

    # Plot
    jobs = sorted(set(job_labels.tolist()))
    # tab20 provides more visually distinct categorical colors when many jobs are present.
    colors = plt.get_cmap("tab20")(np.linspace(0, 1, len(jobs)))
    fig, ax = plt.subplots(figsize=(8, 6))
    for job, color in zip(jobs, colors):
        mask = job_labels == job
        ax.scatter(coords[mask, 0], coords[mask, 1], s=1, alpha=0.3,
                   color=color, label=job, rasterized=True)
    ax.set_xlabel(f"PC1 ({var_ratio[0]*100:.1f}%)")
    ax.set_ylabel(f"PC2 ({var_ratio[1]*100:.1f}%)")
    ax.set_title(f"PCA by job  |  R²(PC1)={r2_pc1:.2f}  R²(PC2)={r2_pc2:.2f}")
    ax.legend(markerscale=5, loc="best")
    plt.tight_layout()
    pca_plot_path = FIGURES / "batch_pca.png"
    fig.savefig(pca_plot_path, dpi=150)
    plt.close(fig)

    # Build a compact ranking of the PCs with strongest job association.
    top_n = min(10, len(r2_per_pc))
    top_idx = np.argsort(r2_per_pc)[::-1][:top_n]
    rows = []
    for idx in top_idx:
        rows.append(
            f"<tr><td>PC{idx + 1}</td><td>{r2_per_pc[idx]:.4f}</td><td>{var_ratio[idx] * 100:.2f}%</td></tr>"
        )
    top_rows_html = "\n".join(rows)

    generated_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    report_html = f"""<!doctype html>
<html lang=\"en\">
<head>
    <meta charset=\"utf-8\" />
    <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\" />
    <title>Batch Effect Report</title>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif; margin: 24px; color: #1f2937; }}
        h1, h2 {{ margin-bottom: 8px; }}
        .meta {{ color: #4b5563; margin-bottom: 16px; }}
        .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 10px; margin: 16px 0; }}
        .card {{ border: 1px solid #e5e7eb; border-radius: 8px; padding: 10px 12px; background: #f9fafb; }}
        .label {{ font-size: 12px; color: #6b7280; }}
        .value {{ font-size: 18px; font-weight: 600; margin-top: 2px; }}
        table {{ border-collapse: collapse; width: 100%; margin-top: 12px; }}
        th, td {{ border: 1px solid #e5e7eb; padding: 8px; text-align: left; }}
        th {{ background: #f3f4f6; }}
        img {{ max-width: 100%; height: auto; border: 1px solid #e5e7eb; border-radius: 8px; }}
        .note {{ margin-top: 14px; color: #374151; }}
    </style>
</head>
<body>
    <h1>Batch Effect Report</h1>
    <div class=\"meta\">Generated: {generated_utc}</div>

    <div class=\"grid\">
        <div class=\"card\"><div class=\"label\">Samples</div><div class=\"value\">{X.shape[0]:,}</div></div>
        <div class=\"card\"><div class=\"label\">Genes</div><div class=\"value\">{X.shape[1]:,}</div></div>
        <div class=\"card\"><div class=\"label\">Jobs</div><div class=\"value\">{len(jobs)}</div></div>
        <div class=\"card\"><div class=\"label\">Batch Burden</div><div class=\"value\">{burden}</div></div>
    </div>

    <div class=\"grid\">
        <div class=\"card\"><div class=\"label\">PC1 Variance</div><div class=\"value\">{var_ratio[0] * 100:.2f}%</div></div>
        <div class=\"card\"><div class=\"label\">R²(job ~ PC1)</div><div class=\"value\">{r2_pc1:.4f}</div></div>
        <div class=\"card\"><div class=\"label\">R²(job ~ PC2)</div><div class=\"value\">{r2_pc2:.4f}</div></div>
        <div class=\"card\"><div class=\"label\">Weighted R²(top 20 PCs)</div><div class=\"value\">{weighted_r2_top20:.4f}</div></div>
    </div>

    <h2>PCA Plot by Job</h2>
    <img src=\"batch_pca.png\" alt=\"PCA plot colored by job\" />

    <h2>Top PCs by Job Association</h2>
    <table>
        <thead>
            <tr><th>PC</th><th>R²(job ~ PC)</th><th>Variance Explained</th></tr>
        </thead>
        <tbody>
            {top_rows_html}
        </tbody>
    </table>

    <p class=\"note\">
        Recommendation: keep per-job DMSO subtraction enabled. Consider explicit batch covariates for analyses where job labels are available.
    </p>
</body>
</html>
"""

    report_path = FIGURES / "batch_effect_report.html"
    report_path.write_text(report_html, encoding="utf-8")

    print(f"\nSaved: {pca_plot_path}")
    print(f"Saved: {report_path}")


if __name__ == "__main__":
    main()
