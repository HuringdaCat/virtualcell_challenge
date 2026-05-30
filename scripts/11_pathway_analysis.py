"""Pathway analysis and MoA compound clustering.

Two analyses:
  1. GSEA (pre-ranked) per compound using gseapy against MSigDB Hallmarks
  2. Hierarchical clustering of compounds by expression profile (MoA clustering)
     -> seaborn clustermap on top 500 most-variable genes

Outputs:
  data/gsea_summary.parquet      (compound_id, gene_set, NES, padj)
  figures/moa_clustermap.png
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

DATA = Path(__file__).parent.parent / "data"
FIGURES = Path(__file__).parent.parent / "figures"
FIGURES.mkdir(exist_ok=True)

TOP_COMPOUNDS_FOR_GSEA = 20  # GSEA is slow; run on top compounds only
MAX_COMPOUNDS_FOR_CLUSTER = 1000


def run_gsea(de_df: pd.DataFrame, top_n: int = TOP_COMPOUNDS_FOR_GSEA):
    """Pre-ranked GSEA for top compounds. Returns summary DataFrame."""
    try:
        import gseapy as gp
    except ImportError:
        print("  gseapy not installed — skipping GSEA. Install with: uv add gseapy")
        return pd.DataFrame()

    sample_gene_ids = de_df["gene_id"].astype(str).head(200)
    ensg_fraction = sample_gene_ids.str.startswith("ENSG").mean()
    if ensg_fraction > 0.8:
        print("  Gene IDs appear to be Ensembl IDs; MSigDB_Hallmark_2020 expects gene symbols.")
        print("  Skipping GSEA (provide an Ensembl->symbol mapping to enable this step).")
        return pd.DataFrame()

    compounds = de_df["compound_id"].value_counts().head(top_n).index.tolist()
    gsea_records = []

    for compound_id in compounds:
        cde = de_df[de_df["compound_id"] == compound_id].copy()
        # de_results stores p-values as float32; use a representable floor to avoid inf values.
        safe_padj = np.clip(cde["padj"].to_numpy(dtype=np.float64), 1e-16, 1.0)
        cde["rank_metric"] = (
            np.sign(cde["log2fc"].to_numpy(dtype=np.float64)) * (-np.log10(safe_padj))
        )
        rnk = cde.set_index("gene_id")["rank_metric"].replace([np.inf, -np.inf], np.nan).dropna()
        rnk = rnk.sort_values(ascending=False)

        if rnk.empty:
            continue

        try:
            res = gp.prerank(
                rnk=rnk,
                gene_sets="MSigDB_Hallmark_2020",
                outdir=None,
                no_plot=True,
                seed=42,
                verbose=False,
                min_size=10,
                max_size=500,
            )
            result_df = res.res2d
            result_df["compound_id"] = compound_id
            gsea_records.append(result_df[["compound_id", "Term", "NES", "FDR q-val"]]
                                .rename(columns={"Term": "gene_set", "FDR q-val": "padj"}))
        except Exception as e:
            print(f"  GSEA failed for {compound_id[:12]}: {e}")

    if not gsea_records:
        return pd.DataFrame()

    return pd.concat(gsea_records, ignore_index=True)


def run_moa_clustering(delta_df: pd.DataFrame, n_genes: int = 500):
    """Hierarchical clustermap of compounds × top-variable genes."""
    import seaborn as sns

    # Select top N most-variable genes
    gene_var = delta_df.var(axis=0)
    top_genes = gene_var.nlargest(n_genes).index.tolist()
    mat = delta_df[top_genes].astype(np.float32)

    # Clip extreme values for visualization
    clip_val = np.percentile(np.abs(mat.values), 99)
    mat_clipped = mat.clip(-clip_val, clip_val)

    n_compounds = len(mat_clipped)
    if n_compounds > MAX_COMPOUNDS_FOR_CLUSTER:
        # Keep the most perturbed compounds to preserve signal and bound clustering cost.
        row_strength = mat_clipped.abs().mean(axis=1)
        keep_rows = row_strength.nlargest(MAX_COMPOUNDS_FOR_CLUSTER).index
        mat_clipped = mat_clipped.loc[keep_rows]
        n_compounds = len(mat_clipped)
        print(f"  Using top {n_compounds} compounds by mean |delta| for clustermap")

    figsize = (14, max(8, n_compounds * 0.15))

    print(f"  Clustering {n_compounds} compounds × {n_genes} genes...")
    g = sns.clustermap(
        mat_clipped,
        method="average",
        metric="correlation",
        cmap="RdBu_r",
        center=0,
        figsize=figsize,
        xticklabels=False,
        yticklabels=(n_compounds <= 100),
        rasterized=True,
    )
    g.fig.suptitle(f"MoA clustering: {n_compounds} compounds × top {n_genes} variable genes",
                   y=1.01)
    out_path = FIGURES / "moa_clustermap.png"
    g.fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(g.fig)
    print(f"  Saved: {out_path}")


def main():
    print("Loading DE results and delta targets...")
    de_df = pd.read_parquet(DATA / "de_results.parquet")
    delta_df = pd.read_parquet(DATA / "compound_delta_targets.parquet")
    print(f"  DE compounds: {de_df['compound_id'].nunique()}")
    print(f"  Delta targets: {delta_df.shape}")

    # --- GSEA ---
    print(f"\nRunning pre-ranked GSEA for top {TOP_COMPOUNDS_FOR_GSEA} compounds...")
    gsea_df = run_gsea(de_df)
    if not gsea_df.empty:
        out_path = DATA / "gsea_summary.parquet"
        gsea_df.to_parquet(out_path, index=False)
        print(f"  Saved GSEA summary: {out_path}  ({len(gsea_df):,} rows)")

        sig_gsea = gsea_df[gsea_df["padj"] < 0.25]  # standard GSEA FDR threshold
        print(f"  Significant gene sets (FDR < 0.25): {len(sig_gsea):,}")
        if not sig_gsea.empty:
            top_sets = sig_gsea.groupby("gene_set").size().sort_values(ascending=False).head(10)
            print("  Top enriched gene sets (across compounds):")
            for gs, cnt in top_sets.items():
                print(f"    {gs}: {cnt} compounds")
    else:
        print("  GSEA skipped or failed.")

    # --- MoA clustering ---
    print("\nBuilding MoA compound clustermap...")
    try:
        run_moa_clustering(delta_df, n_genes=500)
    except ImportError:
        print("  seaborn not available — skipping clustermap")
    except Exception as e:
        print(f"  Clustermap failed: {e}")

    print("\nDone.")


if __name__ == "__main__":
    main()
