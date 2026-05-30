"""Assemble full prediction matrix for all 14,031 compounds × 12,995 genes.

Strategy:
  - Seen compounds: use measured absolute mean directly (no model error)
  - Unseen compounds: predict delta via ensemble (Ridge + KNN), then add global DMSO

Output: data/predictions.parquet  (14031 × 12995, float32)
"""

import pickle
import numpy as np
import pandas as pd
from pathlib import Path

DATA = Path(__file__).parent.parent / "data"


def main():
    print("Loading models and data...")
    with open(DATA / "ridge_model.pkl", "rb") as f:
        ridge = pickle.load(f)
    with open(DATA / "knn_model.pkl", "rb") as f:
        knn = pickle.load(f)
    with open(DATA / "ensemble_info.pkl", "rb") as f:
        ensemble = pickle.load(f)

    ridge_w = ensemble["ridge_weight"]
    knn_w = ensemble["knn_weight"]
    print(f"  Ensemble weights: Ridge={ridge_w}, KNN={knn_w}")

    features = pd.read_parquet(DATA / "chemical_features.parquet")
    abs_targets = pd.read_parquet(DATA / "compound_abs_targets.parquet")
    dmso_baselines = pd.read_parquet(DATA / "dmso_baselines.parquet")
    weights = pd.read_parquet(DATA / "weights.parquet")

    all_compounds = weights.columns.tolist()    # 14,031 compound UUIDs (ordered)
    scored_genes = weights.index.tolist()       # 12,995 gene IDs (ordered)
    global_dmso = dmso_baselines["global"].loc[scored_genes].values  # (12995,)

    seen_ids = set(abs_targets.index.tolist())
    n_seen = sum(1 for c in all_compounds if c in seen_ids)
    n_unseen = len(all_compounds) - n_seen
    print(f"\n  Seen (use measured mean):   {n_seen:,}")
    print(f"  Unseen (model prediction):  {n_unseen:,}")

    # Feature column slices
    morgan_cols = [c for c in features.columns if c.startswith("morgan_")]
    X_all = features.loc[all_compounds].values.astype(np.float32)       # (14031, 2994)
    X_morgan_all = features.loc[all_compounds, morgan_cols].values.astype(np.float32)  # (14031, 2048)

    # Batch predict with both models for all compounds (efficient; filter after)
    print("\nRunning Ridge predictions (all compounds)...")
    ridge_deltas = ridge.predict(X_all).astype(np.float32)          # (14031, 12995)

    print("Running KNN predictions (all compounds)...")
    knn_deltas = knn.predict(X_morgan_all).astype(np.float32)        # (14031, 12995)

    ensemble_deltas = ridge_w * ridge_deltas + knn_w * knn_deltas    # (14031, 12995)

    print("\nAssembling prediction matrix...")
    predictions = np.empty((len(all_compounds), len(scored_genes)), dtype=np.float32)

    abs_targets_aligned = abs_targets.loc[
        abs_targets.index.isin(set(all_compounds)), scored_genes
    ]

    for i, compound_id in enumerate(all_compounds):
        if compound_id in seen_ids:
            predictions[i] = abs_targets_aligned.loc[compound_id].values
        else:
            predictions[i] = global_dmso + ensemble_deltas[i]

    pred_df = pd.DataFrame(
        predictions,
        index=all_compounds,
        columns=scored_genes,
        dtype=np.float32,
    )
    pred_df.index.name = "compound"

    print(f"\nPrediction matrix shape: {pred_df.shape}")
    print(f"Value range: [{pred_df.values.min():.3f}, {pred_df.values.max():.3f}]")
    print(f"NaN count: {pred_df.isna().sum().sum()}")

    out_path = DATA / "predictions.parquet"
    pred_df.to_parquet(out_path)
    print(f"\nSaved: {out_path}")

    # Verify alignment with weights matrix
    assert list(pred_df.index) == list(weights.columns), "Compound order mismatch!"
    assert list(pred_df.columns) == list(weights.index), "Gene order mismatch!"
    print("Shape and ordering verified against weights.parquet.")


if __name__ == "__main__":
    main()
