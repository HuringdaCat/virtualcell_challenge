"""Assemble full prediction matrix for official test compounds × scored genes.

Strategy:
  - Seen compounds: use measured absolute mean directly (no model error)
  - Unseen compounds: predict delta via ensemble (Ridge + KNN), then add global DMSO

Output: data/predictions.parquet  (1064 × 12995, float32)
"""

import pickle
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import AllChem, Crippen, Descriptors, Lipinski, rdMolDescriptors
from sklearn.exceptions import DataConversionWarning
from vcpi_prediction_contest import load_test_compounds

DATA = Path(__file__).parent.parent / "data"
BATCH_SIZE = 256


def smiles_to_morgan(smiles: str, n_bits: int = 2048) -> np.ndarray | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=n_bits)
    return np.array(fp, dtype=np.float32)


def smiles_to_maccs(smiles: str) -> np.ndarray | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    fp = AllChem.GetMACCSKeysFingerprint(mol)
    return np.array(fp, dtype=np.float32)


def smiles_to_physchem(smiles: str) -> np.ndarray | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return np.array([
        float(Descriptors.MolWt(mol)),
        float(Crippen.MolLogP(mol)),
        float(rdMolDescriptors.CalcTPSA(mol)),
        float(Lipinski.NumRotatableBonds(mol)),
        float(Lipinski.NumHAcceptors(mol)),
        float(Lipinski.NumHDonors(mol)),
        float(mol.GetNumAtoms()),
        float(mol.GetNumBonds()),
        float(Descriptors.NumAromaticRings(mol)),
        float(Descriptors.FractionCSP3(mol)),
        float(Descriptors.RingCount(mol)),
    ], dtype=np.float32)


def compute_chemberta_embeddings(
    smiles_list: list[str],
    row_ids: list[str],
    *,
    batch_size: int = 64,
) -> pd.DataFrame:
    import torch
    from transformers import AutoModel, AutoTokenizer

    model_name = "seyonec/ChemBERTa-zinc-base-v1"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.eval()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)

    all_embeddings = []
    for i in range(0, len(smiles_list), batch_size):
        batch_smiles = smiles_list[i:i + batch_size]
        enc = tokenizer(
            batch_smiles,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            out = model(**enc)
        all_embeddings.append(out.last_hidden_state[:, 0, :].cpu().numpy())

    embeddings = np.vstack(all_embeddings)
    cols = [f"chemberta_{i}" for i in range(embeddings.shape[1])]
    return pd.DataFrame(embeddings, index=row_ids, columns=cols)


def build_test_features(test_compounds: pd.DataFrame, train_feature_columns: list[str]) -> pd.DataFrame:
    """Build feature matrix for official test compounds and cache artifacts to disk."""
    feat_cache = DATA / "test_chemical_features.parquet"
    emb_cache = DATA / "test_chemberta_embeddings.parquet"

    if feat_cache.exists():
        feat_df = pd.read_parquet(feat_cache)
        feat_df.index = feat_df.index.astype(str)
        return feat_df.reindex(columns=train_feature_columns)

    scaler_path = DATA / "physchem_scaler.pkl"
    with open(scaler_path, "rb") as f:
        physchem_scaler = pickle.load(f)

    test_ids = test_compounds["compound"].astype(str).tolist()
    smiles_list = test_compounds["smiles"].tolist()

    morgan_rows, maccs_rows, physchem_rows = [], [], []
    n_invalid = 0
    for smiles in smiles_list:
        morgan = smiles_to_morgan(smiles)
        maccs = smiles_to_maccs(smiles)
        physchem = smiles_to_physchem(smiles)
        if morgan is None or maccs is None or physchem is None:
            n_invalid += 1
            morgan_rows.append(np.zeros(2048, dtype=np.float32))
            maccs_rows.append(np.zeros(167, dtype=np.float32))
            physchem_rows.append(np.zeros(11, dtype=np.float32))
        else:
            morgan_rows.append(morgan)
            maccs_rows.append(maccs)
            physchem_rows.append(physchem)

    if n_invalid > 0:
        print(f"  WARNING: {n_invalid} test compounds had invalid SMILES; imputed with zeros")

    X_morgan = np.stack(morgan_rows)
    X_maccs = np.stack(maccs_rows)
    X_physchem = np.stack(physchem_rows)
    X_physchem_scaled = physchem_scaler.transform(X_physchem).astype(np.float32)

    if emb_cache.exists():
        emb_df = pd.read_parquet(emb_cache).loc[test_ids]
    else:
        print("  Computing ChemBERTa embeddings for test compounds...")
        emb_df = compute_chemberta_embeddings(smiles_list, test_ids)
        emb_df.to_parquet(emb_cache)
    X_chemberta = emb_df.values.astype(np.float32)

    X_combined = np.hstack([X_morgan, X_maccs, X_chemberta, X_physchem_scaled])
    feat_df = pd.DataFrame(X_combined, index=test_ids, columns=train_feature_columns)
    feat_df.index.name = "compound"
    feat_df.to_parquet(feat_cache)
    return feat_df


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
    dmso_baselines = pd.read_parquet(DATA / "dmso_baselines.parquet")
    weights = pd.read_parquet(DATA / "weights.parquet")
    test_compounds = load_test_compounds()

    # Normalize all identifier indexes to string for reliable alignment.
    features.index = features.index.astype(str)
    dmso_baselines.index = dmso_baselines.index.astype(str)
    weights.columns = weights.columns.astype(str)
    weights.index = weights.index.astype(str)
    test_compounds["compound"] = test_compounds["compound"].astype(str)

    all_compounds = test_compounds["compound"].tolist()   # official test compound IDs (ordered)
    scored_genes = weights.index.tolist()       # 12,995 gene IDs (ordered)

    # Build or load canonical test-compound features keyed by user_compound_id.
    test_features = build_test_features(test_compounds, features.columns.tolist())
    if test_features.isna().any().any():
        raise ValueError("test_chemical_features contains NaNs; cannot run prediction")

    global_dmso = dmso_baselines["global"].reindex(scored_genes)
    if global_dmso.isna().any():
        raise ValueError("Global DMSO baseline is missing scored genes required by weights.parquet")
    global_dmso = global_dmso.values.astype(np.float32)  # (12995,)

    # Official test compounds are holdout and should be predicted entirely by model.
    seen_mask = np.zeros(len(all_compounds), dtype=bool)
    print(f"\n  Seen (use measured mean):   0")
    print(f"  Unseen (model prediction):  {len(all_compounds):,}")

    # Feature column slices
    morgan_cols = [c for c in features.columns if c.startswith("morgan_")]
    feat_aligned = test_features.reindex(all_compounds)
    X_all = feat_aligned.values.astype(np.float32)       # (N_test, 2994)
    X_morgan_all = feat_aligned[morgan_cols].values.astype(np.bool_)  # (N_test, 2048)

    print("\nAssembling prediction matrix...")
    predictions = np.empty((len(all_compounds), len(scored_genes)), dtype=np.float32)

    print(f"Running batched model predictions (batch size={BATCH_SIZE})...")
    for start in range(0, len(all_compounds), BATCH_SIZE):
        end = min(start + BATCH_SIZE, len(all_compounds))
        seen_local = seen_mask[start:end]
        block = np.empty((end - start, len(scored_genes)), dtype=np.float32)

        if seen_local.any():
            raise RuntimeError("Official test compounds should not contain seen compounds")

        unseen_local = ~seen_local
        if unseen_local.any():
            ridge_deltas = ridge.predict(X_all[start:end][unseen_local]).astype(np.float32)
            # sklearn emits repeated conversion warnings for jaccard; conversion is expected.
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    category=DataConversionWarning,
                    message=r"Data was converted to boolean for metric jaccard",
                )
                knn_deltas = knn.predict(X_morgan_all[start:end][unseen_local]).astype(np.float32)
            block[unseen_local] = global_dmso + ridge_w * ridge_deltas + knn_w * knn_deltas

        # Submission spec requires non-negative expression values.
        np.maximum(block, 0.0, out=block)

        predictions[start:end] = block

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

    # Verify alignment with official scoring compounds and genes.
    assert list(pred_df.index) == all_compounds, "Compound order mismatch!"
    assert list(pred_df.columns) == list(weights.index), "Gene order mismatch!"
    print("Shape and ordering verified against test_compounds and weights.parquet.")


if __name__ == "__main__":
    main()
