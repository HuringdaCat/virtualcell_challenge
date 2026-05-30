"""Differential expression analysis: treatment vs. within-job DMSO controls.

For each of the top 100 compounds (by replicate count):
  - Welch's t-test per gene (treatment samples vs. job-matched DMSO)
  - BH FDR correction
  - Volcano plot saved to figures/

Outputs:
  data/de_results.parquet  (compound_id, gene_id, log2fc, pval, padj)
  figures/volcano_<compound_id>.png  (top compounds)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from scipy import stats
from statsmodels.stats.multitest import multipletests

DATA = Path(__file__).parent.parent / "data"
FIGURES = Path(__file__).parent.parent / "figures"
FIGURES.mkdir(exist_ok=True)

TOP_N = 100
SIG_LFC = 0.5      # |log2 fold-change| threshold for significance
SIG_PADJ = 0.05    # FDR threshold


def main():
    print("Loading data...")
    normed = pd.read_parquet(DATA / "normed_logcpm.parquet")  # genes × samples
    meta = pd.read_parquet(DATA / "train_metadata.parquet")

    # Normalize sample IDs to string to match normalized matrix column labels.
    meta = meta.copy()
    meta["sequenced_id"] = meta["sequenced_id"].astype(str)

    present_ids = set(normed.columns)
    treat_meta = meta[
        (meta["is_control"] == False) &
        (meta["compound_concentration"] == 10_000) &
        (meta["sequenced_id"].isin(present_ids))
    ]
    dmso_meta = meta[
        (meta["is_control"] == True) &
        (meta["sequenced_id"].isin(present_ids))
    ]

    # Select top compounds by replicate count
    rep_counts = treat_meta.groupby("compound")["sequenced_id"].count().sort_values(ascending=False)
    top_compounds = rep_counts.head(TOP_N).index.tolist()
    print(f"  Running DE for top {len(top_compounds)} compounds by replicate count")
    print(f"  Replicate count range: {rep_counts.head(TOP_N).min()} – {rep_counts.head(TOP_N).max()}")

    if not top_compounds:
        print("No compounds matched filter criteria; no DE results written.")
        return

    all_de_results = []

    for rank, compound_id in enumerate(top_compounds):
        cgroup = treat_meta[treat_meta["compound"] == compound_id]
        dominant_job = cgroup["job_id"].value_counts().index[0]

        treat_ids = cgroup["sequenced_id"].tolist()
        dmso_ids = dmso_meta[dmso_meta["job_id"] == dominant_job]["sequenced_id"].tolist()

        if len(treat_ids) < 2 or len(dmso_ids) < 2:
            continue

        treat_expr = normed[treat_ids].values.T   # (n_treat, n_genes)
        dmso_expr = normed[dmso_ids].values.T     # (n_dmso, n_genes)

        # Welch's t-test
        t_stats, p_vals = stats.ttest_ind(treat_expr, dmso_expr, axis=0, equal_var=False)
        log2fc = treat_expr.mean(0) - dmso_expr.mean(0)  # already log1p space, delta ~ log2fc

        # BH FDR correction
        _, p_adj, _, _ = multipletests(p_vals, method="fdr_bh")

        gene_ids = normed.index.tolist()
        df = pd.DataFrame({
            "compound_id": compound_id,
            "gene_id": gene_ids,
            "log2fc": log2fc.astype(np.float32),
            "pval": p_vals.astype(np.float32),
            "padj": p_adj.astype(np.float32),
        })
        all_de_results.append(df)

        # Volcano plot (save for first 20 compounds)
        if rank < 20:
            neg_log10_padj = -np.log10(np.clip(p_adj, 1e-300, 1))
            sig = (np.abs(log2fc) >= SIG_LFC) & (p_adj < SIG_PADJ)
            n_sig = sig.sum()

            fig, ax = plt.subplots(figsize=(6, 5))
            ax.scatter(log2fc[~sig], neg_log10_padj[~sig],
                       s=1, alpha=0.3, color="grey", rasterized=True)
            ax.scatter(log2fc[sig], neg_log10_padj[sig],
                       s=2, alpha=0.6, color="crimson", rasterized=True,
                       label=f"Sig. (n={n_sig})")
            ax.axhline(-np.log10(SIG_PADJ), color="navy", linestyle="--", linewidth=0.8)
            ax.axvline(SIG_LFC, color="black", linestyle="--", linewidth=0.5)
            ax.axvline(-SIG_LFC, color="black", linestyle="--", linewidth=0.5)
            ax.set_xlabel("Log2 fold change (treatment vs DMSO)")
            ax.set_ylabel("-log10(adjusted p-value)")
            ax.set_title(f"{compound_id[:16]}...  |  job={dominant_job}  |  n={len(treat_ids)}")
            ax.legend(markerscale=5, fontsize=8)
            plt.tight_layout()
            fig.savefig(FIGURES / f"volcano_{compound_id}.png", dpi=120)
            plt.close(fig)

        if (rank + 1) % 10 == 0:
            print(f"  [{rank+1}/{len(top_compounds)}] done")

    print("\nConcatenating DE results...")
    de_df = pd.concat(all_de_results, ignore_index=True)
    out_path = DATA / "de_results.parquet"
    de_df.to_parquet(out_path, index=False)
    print(f"Saved: {out_path}  ({len(de_df):,} rows)")

    # Summary stats
    sig_df = de_df[(np.abs(de_df["log2fc"]) >= SIG_LFC) & (de_df["padj"] < SIG_PADJ)]
    print(f"\nSignificant gene-compound pairs (|lfc|>={SIG_LFC}, padj<{SIG_PADJ}): "
          f"{len(sig_df):,} / {len(de_df):,}")
    per_compound = sig_df.groupby("compound_id")["gene_id"].count()
    print(f"Sig. genes per compound: median={per_compound.median():.0f}, "
          f"max={per_compound.max()}")


if __name__ == "__main__":
    main()
