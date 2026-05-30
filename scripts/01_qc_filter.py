"""QC filtering of training samples.

Outputs data/qc_pass_ids.parquet with passing sequenced_id values.
"""

import pandas as pd

from pathlib import Path

DATA = Path(__file__).parent.parent / "data"


def main():
    meta = pd.read_parquet(DATA / "train_metadata.parquet")
    print(f"Starting samples: {len(meta):,}")

    n_start = len(meta)
    kept = meta.copy()

    # 1. Edge wells
    if "is_edge" in kept.columns:
        before = len(kept)
        kept = kept[~kept["is_edge"].fillna(False)]
        print(f"  Dropped {before - len(kept):,} edge-well samples (is_edge)")

    # 2. UMI count floor
    if "total_umi_count" in kept.columns:
        before = len(kept)
        kept = kept[kept["total_umi_count"] >= 500]
        print(f"  Dropped {before - len(kept):,} samples (total_umi_count < 500)")

    # 3. Gene count floor (ngenes3 = genes with >= 3 counts)
    if "ngenes3" in kept.columns:
        before = len(kept)
        kept = kept[kept["ngenes3"] >= 200]
        print(f"  Dropped {before - len(kept):,} samples (ngenes3 < 200)")

    # 4. Mitochondrial fraction
    if "percent_mitochondrial" in kept.columns:
        before = len(kept)
        kept = kept[kept["percent_mitochondrial"] <= 20]
        print(f"  Dropped {before - len(kept):,} samples (percent_mitochondrial > 20)")

    print(f"\nPassing samples: {len(kept):,} / {n_start:,} ({100*len(kept)/n_start:.1f}%)")

    # Per-job breakdown
    print("\nPassing samples per job:")
    print(kept["job_id"].value_counts().to_string())

    out = kept[["sequenced_id"]].copy()
    out.to_parquet(DATA / "qc_pass_ids.parquet", index=False)
    print(f"\nSaved: {DATA / 'qc_pass_ids.parquet'}")


if __name__ == "__main__":
    main()
