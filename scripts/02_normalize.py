"""CPM + log1p normalization of training counts.

Filters immediately to:
  - QC-passing samples (from 01_qc_filter.py)
  - Scored genes (weights.parquet index, 12,995 genes)

Reduces in-memory footprint ~6x before normalizing.

Outputs data/normed_logcpm.parquet  (genes × samples, float32)
"""

import numpy as np
import pandas as pd
from pathlib import Path

DATA = Path(__file__).parent.parent / "data"


def main():
    print("Loading weights to get scored gene list...")
    weights = pd.read_parquet(DATA / "weights.parquet")
    scored_genes = set(weights.index.tolist())
    print(f"  Scored genes: {len(scored_genes):,}")

    print("Loading QC-passing sample IDs...")
    qc_ids = set(
        pd.read_parquet(DATA / "qc_pass_ids.parquet")["sequenced_id"].astype(str).tolist()
    )
    print(f"  QC-passing samples: {len(qc_ids):,}")

    print("Loading counts matrix (this may take a minute)...")
    counts = pd.read_parquet(DATA / "train_counts.parquet")

    # gene_id is a regular column (not index) — set it
    if "gene_id" in counts.columns:
        counts = counts.set_index("gene_id")

    # Keep sample IDs in a common representation for reliable set membership.
    counts.columns = counts.columns.astype(str)

    print(f"  Raw shape: {counts.shape}")

    # Filter rows to scored genes
    gene_mask = counts.index.isin(scored_genes)
    counts = counts.loc[gene_mask]
    print(f"  After gene filter: {counts.shape}")

    # Filter columns to QC-passing samples
    col_mask = counts.columns.isin(qc_ids)
    counts = counts.loc[:, col_mask]
    print(f"  After sample filter: {counts.shape}")

    if counts.shape[1] == 0:
        raise ValueError(
            "No samples remain after QC filter. Check sequenced_id type/format in "
            "qc_pass_ids.parquet vs train_counts.parquet columns."
        )

    print("Normalizing: CPM + log1p...")
    counts_f32 = counts.astype(np.float32)
    del counts  # free memory

    lib_sizes = counts_f32.sum(axis=0)
    print(f"  Library size stats: median={lib_sizes.median():.0f}, "
          f"min={lib_sizes.min():.0f}, max={lib_sizes.max():.0f}")

    # Avoid division by zero for empty libraries
    lib_sizes = lib_sizes.replace(0, 1)
    cpm = counts_f32.divide(lib_sizes, axis=1) * 1_000_000
    log_cpm = pd.DataFrame(
        np.log1p(cpm.to_numpy(dtype=np.float32)),
        index=cpm.index,
        columns=cpm.columns,
    )

    print(f"  Output shape: {log_cpm.shape}")
    print(f"  Value range: [{log_cpm.min().min():.3f}, {log_cpm.max().max():.3f}]")

    out_path = DATA / "normed_logcpm.parquet"
    log_cpm.to_parquet(out_path)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
