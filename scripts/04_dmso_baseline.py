"""Compute per-job and global DMSO pseudobulk mean expression profiles.

Outputs data/dmso_baselines.parquet  (genes × {job1, job2, job3, global})
"""

import pandas as pd
from pathlib import Path

DATA = Path(__file__).parent.parent / "data"


def main():
    print("Loading normalized expression...")
    normed = pd.read_parquet(DATA / "normed_logcpm.parquet")  # genes × samples
    normed.columns = normed.columns.astype(str)
    print(f"  Shape: {normed.shape}")

    print("Loading metadata...")
    meta = pd.read_parquet(DATA / "train_metadata.parquet")
    meta["sequenced_id"] = meta["sequenced_id"].astype(str)

    dmso_meta = meta[meta["is_control"] == True]
    print(f"  DMSO samples in metadata: {len(dmso_meta):,}")

    # Restrict to samples present in normed matrix
    present_ids = set(normed.columns)
    dmso_meta = dmso_meta[dmso_meta["sequenced_id"].isin(present_ids)]
    print(f"  DMSO samples present in normed matrix: {len(dmso_meta):,}")

    if dmso_meta.empty:
        raise ValueError(
            "No DMSO samples matched normalized matrix columns. "
            "Check sequenced_id formatting between metadata and normed_logcpm.parquet."
        )

    baselines = {}

    # Per-job DMSO mean
    for job_id, group in dmso_meta.groupby("job_id"):
        ids = group["sequenced_id"].tolist()
        baseline = normed[ids].mean(axis=1)
        baselines[job_id] = baseline
        print(f"  Job {job_id}: {len(ids):,} DMSO samples, "
              f"mean expression range [{baseline.min():.2f}, {baseline.max():.2f}]")

    # Global DMSO mean
    all_dmso_ids = dmso_meta["sequenced_id"].tolist()
    baselines["global"] = normed[all_dmso_ids].mean(axis=1)
    print(f"  Global DMSO: {len(all_dmso_ids):,} samples")

    result = pd.DataFrame(baselines)
    result.index.name = "gene_id"
    print(f"\nBaselines shape: {result.shape}")
    print(f"Columns: {result.columns.tolist()}")

    out_path = DATA / "dmso_baselines.parquet"
    result.to_parquet(out_path)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
