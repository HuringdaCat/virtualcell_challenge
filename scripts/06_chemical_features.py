"""Extract chemical features for all compounds.

Features:
  - Morgan ECFP4 fingerprints (radius=2, 2048 bits)
  - MACCS keys (167 bits)
  - ChemBERTa-zinc embeddings (768 dims) -- cached to data/chemberta_embeddings.parquet
  - Physicochemical descriptors (11 features, StandardScaler normalized)

Combined: 2,994 features per compound.

Outputs:
  data/chemberta_embeddings.parquet  (14031 × 768, cached)
  data/chemical_features.parquet     (14031 × 2994)
  data/physchem_scaler.pkl
"""

import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors
from sklearn.preprocessing import StandardScaler

DATA = Path(__file__).parent.parent / "data"

MORGAN_RADIUS = 2
MORGAN_BITS = 2048


def smiles_to_morgan(smiles: str) -> np.ndarray | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, MORGAN_RADIUS, nBits=MORGAN_BITS)
    return np.array(fp, dtype=np.float32)


def smiles_to_maccs(smiles: str) -> np.ndarray | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    fp = AllChem.GetMACCSKeysFingerprint(mol)
    return np.array(fp, dtype=np.float32)


def smiles_to_physchem(row: pd.Series) -> np.ndarray | None:
    mol = Chem.MolFromSmiles(row["smiles"])
    if mol is None:
        return None
    return np.array([
        row.get("molecular_weight", 0.0),
        row.get("log_p", 0.0),
        row.get("tpsa", 0.0),
        row.get("num_rotatable_bonds", 0),
        row.get("num_h_acceptors", 0),
        row.get("num_h_donors", 0),
        row.get("num_atoms", 0),
        row.get("num_bonds", 0),
        float(Descriptors.NumAromaticRings(mol)),
        float(Descriptors.FractionCSP3(mol)),
        float(Descriptors.RingCount(mol)),
    ], dtype=np.float32)


def compute_chemberta_embeddings(smiles_list: list[str], compound_ids: list[str],
                                  batch_size: int = 64) -> pd.DataFrame:
    """Run ChemBERTa inference and return DataFrame indexed by compound_id."""
    import torch
    from transformers import AutoTokenizer, AutoModel

    model_name = "seyonec/ChemBERTa-zinc-base-v1"
    print(f"  Loading ChemBERTa model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.eval()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    print(f"  Running inference on {device} ({len(smiles_list):,} compounds)...")

    all_embeddings = []
    n_truncated = 0

    for i in range(0, len(smiles_list), batch_size):
        batch_smiles = smiles_list[i:i + batch_size]
        if i % (batch_size * 20) == 0:
            print(f"    [{i}/{len(smiles_list)}]")

        enc = tokenizer(
            batch_smiles,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        )
        # Track truncated SMILES
        orig_lengths = [len(tokenizer.encode(s)) for s in batch_smiles]
        n_truncated += sum(1 for l in orig_lengths if l > 512)

        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            out = model(**enc)
        # CLS token embedding as compound representation
        emb = out.last_hidden_state[:, 0, :].cpu().numpy()  # (batch, 768)
        all_embeddings.append(emb)

    if n_truncated > 0:
        print(f"  WARNING: {n_truncated} SMILES were truncated at 512 tokens")

    embeddings = np.vstack(all_embeddings)  # (N, 768)
    cols = [f"chemberta_{i}" for i in range(embeddings.shape[1])]
    return pd.DataFrame(embeddings, index=compound_ids, columns=cols)


def main():
    print("Loading chemistry data...")
    chem = pd.read_parquet(DATA / "train_chemistry.parquet")
    print(f"  Compounds: {len(chem):,}")

    compound_ids = chem["compound"].tolist()
    smiles_list = chem["smiles"].tolist()

    # --- Fingerprints and physchem ---
    print("\nComputing fingerprints and physchem descriptors...")
    morgan_rows, maccs_rows, physchem_rows = [], [], []
    valid_mask = []
    n_invalid = 0

    for idx, row in chem.iterrows():
        morgan = smiles_to_morgan(row["smiles"])
        maccs = smiles_to_maccs(row["smiles"])
        physchem = smiles_to_physchem(row)

        if morgan is None or maccs is None or physchem is None:
            n_invalid += 1
            valid_mask.append(False)
            morgan_rows.append(np.zeros(MORGAN_BITS, dtype=np.float32))
            maccs_rows.append(np.zeros(167, dtype=np.float32))
            physchem_rows.append(np.zeros(11, dtype=np.float32))
        else:
            valid_mask.append(True)
            morgan_rows.append(morgan)
            maccs_rows.append(maccs)
            physchem_rows.append(physchem)

    if n_invalid > 0:
        print(f"  WARNING: {n_invalid} compounds had unparseable SMILES — imputed with zeros")

    X_morgan = np.stack(morgan_rows)    # (N, 2048)
    X_maccs = np.stack(maccs_rows)      # (N, 167)
    X_physchem = np.stack(physchem_rows)  # (N, 11)

    # Impute invalid physchem with column mean of valid compounds
    valid_arr = np.array(valid_mask)
    if not valid_arr.all():
        col_means = X_physchem[valid_arr].mean(axis=0)
        X_physchem[~valid_arr] = col_means

    # StandardScaler on physchem only
    scaler = StandardScaler()
    X_physchem_scaled = scaler.fit_transform(X_physchem)

    with open(DATA / "physchem_scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)

    # --- ChemBERTa embeddings (with caching) ---
    emb_cache = DATA / "chemberta_embeddings.parquet"
    if emb_cache.exists():
        print(f"\nLoading cached ChemBERTa embeddings from {emb_cache}")
        emb_df = pd.read_parquet(emb_cache)
        # Re-align in case order differs
        emb_df = emb_df.loc[compound_ids]
        X_chemberta = emb_df.values.astype(np.float32)
    else:
        print("\nGenerating ChemBERTa embeddings (this may take 5-15 min on CPU)...")
        emb_df = compute_chemberta_embeddings(smiles_list, compound_ids)
        emb_df.to_parquet(emb_cache)
        print(f"  Cached to {emb_cache}")
        X_chemberta = emb_df.values.astype(np.float32)

    print(f"\nFeature shapes:")
    print(f"  Morgan ECFP4:  {X_morgan.shape}")
    print(f"  MACCS keys:    {X_maccs.shape}")
    print(f"  ChemBERTa:     {X_chemberta.shape}")
    print(f"  Physchem:      {X_physchem_scaled.shape}")

    # --- Combine ---
    X_combined = np.hstack([X_morgan, X_maccs, X_chemberta, X_physchem_scaled])
    print(f"\nCombined feature matrix: {X_combined.shape}")

    col_names = (
        [f"morgan_{i}" for i in range(MORGAN_BITS)] +
        [f"maccs_{i}" for i in range(167)] +
        [f"chemberta_{i}" for i in range(768)] +
        ["mw", "logp", "tpsa", "n_rot", "n_ha", "n_hd", "n_atoms", "n_bonds",
         "n_arom_rings", "frac_csp3", "n_rings"]
    )

    feat_df = pd.DataFrame(X_combined, index=compound_ids, columns=col_names)
    feat_df.index.name = "compound"
    feat_df.to_parquet(DATA / "chemical_features.parquet")
    print(f"Saved: {DATA / 'chemical_features.parquet'}")


if __name__ == "__main__":
    main()
