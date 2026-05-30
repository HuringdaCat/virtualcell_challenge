"""Train baseline models for contest-style weighted MSE (wMSE).

Models:
    1. RidgeCV on all features (Morgan + MACCS + ChemBERTa + physchem)
    2. KNeighborsRegressor on Morgan bits (Jaccard/Tanimoto similarity)

Evaluation: 5-fold CV with per-compound canonical wMSE using weights.parquet.

Because leaderboard scoring emphasizes active compounds, this script also reports
an active-compound proxy split where activity is approximated from strong
compound deltas (|z| >= ACTIVE_ZSCORE) across genes.

Outputs:
    data/ridge_model.pkl
    data/knn_model.pkl
    data/ensemble_info.pkl
"""

import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import RidgeCV
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import KFold

DATA = Path(__file__).parent.parent / "data"
RIDGE_ALPHAS = np.array([0.01, 0.1, 1.0, 10.0, 100.0], dtype=np.float64)
ACTIVE_ZSCORE = 2.5
ACTIVE_MIN_DEGS = 5
ENSEMBLE_GRID = np.linspace(0.0, 1.0, 11, dtype=np.float32)


def infer_active_compounds_from_delta(
    delta_df: pd.DataFrame,
    *,
    zscore_thresh: float = ACTIVE_ZSCORE,
    min_genes: int = ACTIVE_MIN_DEGS,
) -> pd.Series:
    """Approximate active compounds via strong per-gene delta z-scores.

    This is a local proxy for leaderboard active-set logic when true DE p-values
    are unavailable at training time.
    """
    vals = delta_df.values.astype(np.float32)
    gene_mean = vals.mean(axis=0)
    gene_std = vals.std(axis=0)
    gene_std = np.where(gene_std < 1e-6, 1.0, gene_std)
    z = np.abs((vals - gene_mean) / gene_std)
    deg_counts = (z >= zscore_thresh).sum(axis=1)
    return pd.Series(deg_counts >= min_genes, index=delta_df.index, name="is_active_proxy")


def wmse_per_compound(y_true: np.ndarray, y_pred: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Compute per-compound weighted MSE.

    Shapes: y_true/y_pred/w are (n_compounds, n_genes).
    """
    return (w * (y_pred - y_true) ** 2).sum(axis=1)


def cv_wmse(
    X_full: np.ndarray,
    X_morgan: np.ndarray,
    Y: np.ndarray,
    W: np.ndarray,
    active_mask: np.ndarray,
    n_splits: int = 5,
    random_state: int = 42,
):
    """5-fold CV for Ridge/KNN and ensemble weights using canonical wMSE."""
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    ridge_all, ridge_active = [], []
    knn_all, knn_active = [], []
    ensemble_all = {float(a): [] for a in ENSEMBLE_GRID}
    ensemble_active = {float(a): [] for a in ENSEMBLE_GRID}

    for fold, (train_idx, val_idx) in enumerate(kf.split(X_full), start=1):
        ridge = RidgeCV(alphas=RIDGE_ALPHAS, cv=5)
        ridge.fit(X_full[train_idx], Y[train_idx])
        pred_r = ridge.predict(X_full[val_idx]).astype(np.float32)

        knn = KNeighborsRegressor(
            n_neighbors=5,
            metric="jaccard",
            weights="distance",
            algorithm="brute",
            n_jobs=-1,
        )
        knn.fit(X_morgan[train_idx], Y[train_idx])
        pred_k = knn.predict(X_morgan[val_idx]).astype(np.float32)

        y_val = Y[val_idx]
        w_val = W[val_idx]
        active_val = active_mask[val_idx]

        wmse_r = wmse_per_compound(y_val, pred_r, w_val)
        wmse_k = wmse_per_compound(y_val, pred_k, w_val)
        ridge_all.extend(wmse_r.tolist())
        knn_all.extend(wmse_k.tolist())
        if active_val.any():
            ridge_active.extend(wmse_r[active_val].tolist())
            knn_active.extend(wmse_k[active_val].tolist())

        for a in ENSEMBLE_GRID:
            alpha = float(a)
            pred_e = alpha * pred_r + (1.0 - alpha) * pred_k
            wmse_e = wmse_per_compound(y_val, pred_e, w_val)
            ensemble_all[alpha].extend(wmse_e.tolist())
            if active_val.any():
                ensemble_active[alpha].extend(wmse_e[active_val].tolist())

        print(f"    Fold {fold}/{n_splits} done")

    return {
        "ridge_all": np.array(ridge_all, dtype=np.float32),
        "ridge_active": np.array(ridge_active, dtype=np.float32),
        "knn_all": np.array(knn_all, dtype=np.float32),
        "knn_active": np.array(knn_active, dtype=np.float32),
        "ensemble_all": {k: np.array(v, dtype=np.float32) for k, v in ensemble_all.items()},
        "ensemble_active": {k: np.array(v, dtype=np.float32) for k, v in ensemble_active.items()},
    }


def main():
    print("Loading data...")
    features = pd.read_parquet(DATA / "chemical_features.parquet")
    targets = pd.read_parquet(DATA / "compound_delta_targets.parquet")
    chemistry = pd.read_parquet(DATA / "train_chemistry.parquet")
    weights = pd.read_parquet(DATA / "weights.parquet")

    features.index = features.index.astype(str)
    targets.index = targets.index.astype(str)
    targets.columns = targets.columns.astype(str)
    chemistry["compound"] = chemistry["compound"].astype(str)
    chemistry["user_compound_id"] = chemistry["user_compound_id"].astype(str)
    weights.index = weights.index.astype(str)
    weights.columns = weights.columns.astype(str)

    # Align: seen compounds with both features and targets
    seen_ids = targets.index.intersection(features.index)
    compound_to_user = chemistry.drop_duplicates("compound").set_index("compound")["user_compound_id"]
    mapped_user_ids = compound_to_user.reindex(seen_ids)
    valid_mask = mapped_user_ids.notna() & mapped_user_ids.isin(weights.columns)
    dropped = int((~valid_mask).sum())
    seen_ids = seen_ids[valid_mask].tolist()
    user_ids = mapped_user_ids[valid_mask].tolist()

    if dropped > 0:
        print(f"  Dropped compounds without scoring-weight columns: {dropped:,}")
    print(f"  Seen compounds for training: {len(seen_ids):,}")

    X_full = features.loc[seen_ids].values.astype(np.float32)   # (N, 2994)
    target_df = targets.loc[seen_ids].reindex(columns=weights.index)
    if target_df.isna().any().any():
        raise ValueError("compound_delta_targets contains genes missing from weights index")
    Y = target_df.values.astype(np.float32)                      # (N, 12995)
    W = weights.reindex(index=target_df.columns, columns=user_ids).T.values.astype(np.float32)  # (N, 12995)

    active_proxy = infer_active_compounds_from_delta(target_df)
    active_mask = active_proxy.to_numpy(dtype=bool)
    print(
        f"  Active proxy compounds (|z|>={ACTIVE_ZSCORE}, >= {ACTIVE_MIN_DEGS} genes): "
        f"{int(active_mask.sum()):,}/{len(active_mask):,}"
    )

    # Feature index slices
    morgan_end = 2048

    X_morgan = X_full[:, :morgan_end]                            # (N, 2048)
    print("\nRunning 5-fold CV evaluation (contest wMSE)...")
    cv = cv_wmse(X_full, X_morgan, Y, W, active_mask)

    ridge_all_mean = float(np.mean(cv["ridge_all"]))
    knn_all_mean = float(np.mean(cv["knn_all"]))
    ridge_active_mean = float(np.mean(cv["ridge_active"])) if len(cv["ridge_active"]) else float("nan")
    knn_active_mean = float(np.mean(cv["knn_active"])) if len(cv["knn_active"]) else float("nan")

    # Choose ensemble weight by active-compound wMSE when available.
    ensemble_scores_active = {
        a: float(np.mean(v)) if len(v) else float("nan")
        for a, v in cv["ensemble_active"].items()
    }
    ensemble_scores_all = {
        a: float(np.mean(v))
        for a, v in cv["ensemble_all"].items()
    }
    if np.isfinite(list(ensemble_scores_active.values())).any():
        best_alpha = min(
            (a for a in ensemble_scores_active if np.isfinite(ensemble_scores_active[a])),
            key=lambda a: ensemble_scores_active[a],
        )
        selection_basis = "active_proxy"
    else:
        best_alpha = min(ensemble_scores_all.keys(), key=lambda a: ensemble_scores_all[a])
        selection_basis = "all_compounds"

    ridge_w = float(best_alpha)
    knn_w = float(1.0 - best_alpha)

    print("\n=== Model Comparison (CV wMSE, lower is better) ===")
    print(f"  Ridge (all compounds):       {ridge_all_mean:.6f}")
    print(f"  KNN (all compounds):         {knn_all_mean:.6f}")
    if np.isfinite(ridge_active_mean):
        print(f"  Ridge (active proxy):        {ridge_active_mean:.6f}")
    if np.isfinite(knn_active_mean):
        print(f"  KNN (active proxy):          {knn_active_mean:.6f}")
    print(f"  Ensemble best alpha(Ridge):  {ridge_w:.2f}  (basis={selection_basis})")
    print(
        f"  Ensemble CV wMSE (all):      {ensemble_scores_all[ridge_w]:.6f}"
    )
    if np.isfinite(ensemble_scores_active.get(ridge_w, np.nan)):
        print(
            "  Ensemble CV wMSE (active):   "
            f"{ensemble_scores_active[ridge_w]:.6f}"
        )

    # Fit final models on all training compounds.
    print("\nFitting final models on all seen compounds...")
    ridge = RidgeCV(alphas=RIDGE_ALPHAS, cv=5)
    ridge.fit(X_full, Y)
    with open(DATA / "ridge_model.pkl", "wb") as f:
        pickle.dump(ridge, f)

    knn = KNeighborsRegressor(
        n_neighbors=5,
        metric="jaccard",
        weights="distance",
        algorithm="brute",
        n_jobs=-1,
    )
    knn.fit(X_morgan, Y)
    with open(DATA / "knn_model.pkl", "wb") as f:
        pickle.dump(knn, f)

    # Save ensemble weights for use in 09_predict_all.py.
    ensemble_info = {
        "ridge_weight": ridge_w,
        "knn_weight": knn_w,
        "ridge_cv_wmse_all": ridge_all_mean,
        "knn_cv_wmse_all": knn_all_mean,
        "ridge_cv_wmse_active_proxy": ridge_active_mean,
        "knn_cv_wmse_active_proxy": knn_active_mean,
        "active_proxy_zscore": ACTIVE_ZSCORE,
        "active_proxy_min_degs": ACTIVE_MIN_DEGS,
        "ensemble_selection_basis": selection_basis,
    }
    with open(DATA / "ensemble_info.pkl", "wb") as f:
        pickle.dump(ensemble_info, f)
    print("\nSaved models to data/")


if __name__ == "__main__":
    main()
