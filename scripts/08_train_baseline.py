"""Train baseline models: RidgeCV (full features + ChemBERTa-only) and KNN (Morgan only).

Models:
  1. RidgeCV on all features (Morgan + MACCS + ChemBERTa + physchem)
  2. RidgeCV on ChemBERTa + physchem only (ablation)
  3. KNeighborsRegressor on Morgan bits (Jaccard/Tanimoto similarity)
  4. Variant: RidgeCV with job one-hot covariates (validates batch correction)

Evaluation: 5-fold CV, per-compound Pearson-r on delta targets.

Outputs:
  data/ridge_model.pkl
  data/knn_model.pkl
  data/ridge_chemberta_only.pkl
"""

import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import pearsonr
from sklearn.linear_model import RidgeCV
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import KFold

DATA = Path(__file__).parent.parent / "data"


def cv_pearson(model, X, Y, n_splits=5, random_state=42):
    """5-fold CV returning per-compound Pearson-r values."""
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    all_r = []
    for fold, (train_idx, val_idx) in enumerate(kf.split(X)):
        m = type(model)(**model.get_params())
        m.fit(X[train_idx], Y[train_idx])
        pred = m.predict(X[val_idx])
        for i in range(len(val_idx)):
            r, _ = pearsonr(pred[i], Y[val_idx[i]])
            all_r.append(r)
        print(f"    Fold {fold+1}/{n_splits} done")
    return np.array(all_r)


def main():
    print("Loading data...")
    features = pd.read_parquet(DATA / "chemical_features.parquet")
    targets = pd.read_parquet(DATA / "compound_delta_targets.parquet")
    meta = pd.read_parquet(DATA / "train_metadata.parquet")

    # Align: seen compounds with both features and targets
    seen_ids = targets.index.intersection(features.index).tolist()
    print(f"  Seen compounds for training: {len(seen_ids):,}")

    X_full = features.loc[seen_ids].values.astype(np.float32)   # (N, 2994)
    Y = targets.loc[seen_ids].values.astype(np.float32)          # (N, 12995)

    # Feature index slices
    morgan_end = 2048
    maccs_end = 2048 + 167
    chemberta_end = maccs_end + 768

    X_morgan = X_full[:, :morgan_end]                            # (N, 2048)
    X_chemberta_physchem = X_full[:, maccs_end:]                 # (N, 779)

    # --- Model 1: Full RidgeCV ---
    print("\n[1/4] RidgeCV (full features, 2994 dims)...")
    ridge = RidgeCV(alphas=[0.01, 0.1, 1.0, 10.0, 100.0], cv=5)
    ridge.fit(X_full, Y)
    print(f"  Best alpha: {ridge.alpha_:.4f}")
    print("  Running 5-fold CV evaluation...")
    r_vals = cv_pearson(ridge, X_full, Y)
    print(f"  CV Pearson-r: mean={np.mean(r_vals):.4f}, median={np.median(r_vals):.4f}, "
          f"std={np.std(r_vals):.4f}")
    with open(DATA / "ridge_model.pkl", "wb") as f:
        pickle.dump(ridge, f)

    # --- Model 2: ChemBERTa + physchem only (ablation) ---
    print("\n[2/4] RidgeCV (ChemBERTa + physchem, 779 dims)...")
    ridge_cb = RidgeCV(alphas=[0.01, 0.1, 1.0, 10.0, 100.0], cv=5)
    ridge_cb.fit(X_chemberta_physchem, Y)
    print(f"  Best alpha: {ridge_cb.alpha_:.4f}")
    print("  Running 5-fold CV evaluation...")
    r_vals_cb = cv_pearson(ridge_cb, X_chemberta_physchem, Y)
    print(f"  CV Pearson-r: mean={np.mean(r_vals_cb):.4f}, median={np.median(r_vals_cb):.4f}")
    with open(DATA / "ridge_chemberta_only.pkl", "wb") as f:
        pickle.dump(ridge_cb, f)

    # --- Model 3: KNN (Morgan bits, Jaccard metric) ---
    print("\n[3/4] KNeighborsRegressor (Morgan bits, Jaccard, k=5)...")
    knn = KNeighborsRegressor(
        n_neighbors=5, metric="jaccard", weights="distance",
        algorithm="brute", n_jobs=-1,
    )
    knn.fit(X_morgan, Y)
    print("  Running 5-fold CV evaluation...")
    r_vals_knn = cv_pearson(knn, X_morgan, Y)
    print(f"  CV Pearson-r: mean={np.mean(r_vals_knn):.4f}, median={np.median(r_vals_knn):.4f}")
    with open(DATA / "knn_model.pkl", "wb") as f:
        pickle.dump(knn, f)

    # --- Model 4: Ridge + job one-hot (batch covariate validation) ---
    print("\n[4/4] RidgeCV + job one-hot (batch covariate validation)...")
    treat_meta = meta[
        (meta["is_control"] == False) &
        (meta["compound_concentration"] == 10_000) &
        (meta["compound"].isin(seen_ids))
    ]
    dominant_job = (
        treat_meta.groupby("compound")["job_id"]
        .agg(lambda x: x.value_counts().index[0])
    )
    dominant_job = dominant_job.reindex(seen_ids)
    job_onehot = pd.get_dummies(dominant_job, prefix="job").astype(np.float32)
    # Align rows
    job_onehot = job_onehot.loc[seen_ids].fillna(0)
    X_batch = np.hstack([X_full, job_onehot.values])
    ridge_batch = RidgeCV(alphas=[0.01, 0.1, 1.0, 10.0, 100.0], cv=5)
    ridge_batch.fit(X_batch, Y)
    print(f"  Best alpha: {ridge_batch.alpha_:.4f}")
    print("  Running 5-fold CV evaluation...")
    r_vals_batch = cv_pearson(ridge_batch, X_batch, Y)
    print(f"  CV Pearson-r: mean={np.mean(r_vals_batch):.4f}, median={np.median(r_vals_batch):.4f}")

    # Summary
    print("\n=== Model Comparison (CV Pearson-r, mean ± std) ===")
    print(f"  Ridge (full):              {np.mean(r_vals):.4f} ± {np.std(r_vals):.4f}")
    print(f"  Ridge (ChemBERTa+physchem): {np.mean(r_vals_cb):.4f} ± {np.std(r_vals_cb):.4f}")
    print(f"  KNN (Morgan, Jaccard):      {np.mean(r_vals_knn):.4f} ± {np.std(r_vals_knn):.4f}")
    print(f"  Ridge + job one-hot:        {np.mean(r_vals_batch):.4f} ± {np.std(r_vals_batch):.4f}")

    delta_batch = np.mean(r_vals_batch) - np.mean(r_vals)
    if delta_batch > 0.01:
        print("\n  *** Batch covariate improved CV score — per-job DMSO subtraction may be insufficient ***")
        print("  Consider running ComBat correction before step 05.")
    else:
        print("\n  Batch covariate did not improve CV score — per-job DMSO subtraction is sufficient.")

    # Save ensemble weights for use in 09_predict_all.py
    ensemble_info = {
        "ridge_weight": 0.5,
        "knn_weight": 0.5,
        "ridge_cv_pearson": float(np.mean(r_vals)),
        "knn_cv_pearson": float(np.mean(r_vals_knn)),
    }
    with open(DATA / "ensemble_info.pkl", "wb") as f:
        pickle.dump(ensemble_info, f)
    print("\nSaved models to data/")


if __name__ == "__main__":
    main()
