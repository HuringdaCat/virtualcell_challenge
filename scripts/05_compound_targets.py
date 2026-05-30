"""Compute per-compound expression targets (absolute mean and delta from DMSO).

Uses batch-aware delta computation:
  For each (compound, job) pair: delta_ij = mean_expr(compound i in job j) - dmso_mean(job j)
  Per-compound delta = mean across jobs of delta_ij

This removes batch offsets before aggregating across jobs.

Outputs:
  data/compound_abs_targets.parquet   (N_seen × 12,995 genes)
  data/compound_delta_targets.parquet (N_seen × 12,995 genes)
"""

import pandas as pd
from pathlib import Path
from collections import defaultdict

DATA = Path(__file__).parent.parent / "data"


def main():
    print("Loading data...")
    normed = pd.read_parquet(DATA / "normed_logcpm.parquet")  # genes × samples
    normed.columns = normed.columns.astype(str)
    meta = pd.read_parquet(DATA / "train_metadata.parquet")
    meta["sequenced_id"] = meta["sequenced_id"].astype(str)
    dmso_baselines = pd.read_parquet(DATA / "dmso_baselines.parquet")  # genes × jobs+global
    weights = pd.read_parquet(DATA / "weights.parquet")

    scored_genes = weights.index.tolist()
    present_ids = set(normed.columns)

    # Filter to treatment samples at 10 µM (10,000 nM)
    treat_meta = meta[
        (meta["is_control"] == False) &
        (meta["compound_concentration"] == 10_000) &
        (meta["sequenced_id"].isin(present_ids))
    ].copy()
    if treat_meta.empty:
        raise ValueError(
            "No treatment samples matched filter (is_control=False, concentration=10_000, "
            "sequenced_id in normed columns). Check sequenced_id formatting and concentration units."
        )
    print(f"Treatment samples at 10 µM (in normed matrix): {len(treat_meta):,}")
    print(f"Unique compounds: {treat_meta['compound'].nunique():,}")

    total_in_weights = len(weights.columns)
    print(f"Total compounds in weights.parquet: {total_in_weights:,}")

    # Compute per (compound, job) mean and per-job delta
    per_job_deltas: dict[str, list[pd.Series]] = defaultdict(list)
    per_job_abs: dict[str, list[pd.Series]] = defaultdict(list)

    grouped = treat_meta.groupby(["compound", "job_id"])
    n_groups = len(grouped)
    print(f"\nComputing deltas for {n_groups:,} (compound, job) groups...")

    for i, ((compound_id, job_id), group) in enumerate(grouped):
        compound_id = str(compound_id)
        job_id = str(job_id)
        if i % 500 == 0:
            print(f"  [{i}/{n_groups}] {compound_id[:8]}... job={job_id}")

        sample_ids = group["sequenced_id"].tolist()
        if not sample_ids:
            continue

        # Absolute mean for this compound × job
        expr = normed[sample_ids].mean(axis=1)  # shape: (n_genes,)
        per_job_abs[compound_id].append(expr)

        # Delta vs per-job DMSO
        if job_id in dmso_baselines.columns:
            dmso_ref = dmso_baselines[job_id]
        else:
            dmso_ref = dmso_baselines["global"]
        delta = expr - dmso_ref
        per_job_deltas[compound_id].append(delta)

    # Average across jobs per compound
    print("\nAggregating across jobs per compound...")
    n_seen = len(per_job_abs)
    n_unseen = total_in_weights - n_seen
    print(f"\nSeen compounds (have training data): {n_seen:,}")
    print(f"Unseen compounds (prediction only):  {n_unseen:,}")
    print(f"Coverage: {100*n_seen/total_in_weights:.1f}%")

    # Replication stats
    replicate_counts = treat_meta.groupby("compound")["sequenced_id"].count()
    print(f"\nReplicate counts per compound: "
          f"median={replicate_counts.median():.0f}, "
          f"min={replicate_counts.min()}, "
          f"max={replicate_counts.max()}")

    # Build and write outputs sequentially to reduce peak memory.
    print("\nBuilding absolute target DataFrame...")
    compound_abs = {}
    for compound_id, abs_list in per_job_abs.items():
        compound_abs[compound_id] = pd.concat(abs_list, axis=1).mean(axis=1)
    abs_df = pd.DataFrame.from_dict(compound_abs, orient="index").reindex(columns=scored_genes)
    abs_df.index.name = "compound"
    abs_df.to_parquet(DATA / "compound_abs_targets.parquet")
    print(f"Saved compound_abs_targets.parquet:   {abs_df.shape}")

    # Free memory before building delta targets.
    del compound_abs
    del abs_df

    print("Building delta target DataFrame...")
    compound_delta = {}
    for compound_id, delta_list in per_job_deltas.items():
        compound_delta[compound_id] = pd.concat(delta_list, axis=1).mean(axis=1)
    delta_df = pd.DataFrame.from_dict(compound_delta, orient="index").reindex(columns=scored_genes)
    delta_df.index.name = "compound"
    delta_df.to_parquet(DATA / "compound_delta_targets.parquet")
    print(f"Saved compound_delta_targets.parquet: {delta_df.shape}")


if __name__ == "__main__":
    main()
