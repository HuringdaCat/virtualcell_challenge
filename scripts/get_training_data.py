import pandas as pd
import polars as pl
import vcpi
from pathlib import Path
import os
from typing import cast
from vcpi_prediction_contest import load_weights_matrix


def _load_token_from_dotenv() -> None:
    if os.getenv("TVC_TOKEN"):
        return

    env_path = Path(__file__).resolve().parents[1] / ".env"
    if not env_path.exists():
        return

    for line in env_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue

        key, value = stripped.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key == "TVC_TOKEN" and value:
            os.environ["TVC_TOKEN"] = value
            return

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

_load_token_from_dotenv()

load_weights_matrix().to_parquet(DATA_DIR / "weights.parquet")  # 375 MB, (12,995 genes x 14,031 compounds)

JOBS = ["tvc-bhr-009", "tvc-kdl-010", "tvc-qnu-012"]
counts_pieces, metadata_pieces, chemistry_pieces = [], [], []
for job in JOBS:
    exp = vcpi.load_experiment(job)
    exp_metadata = cast(pl.DataFrame, exp["metadata"])
    exp_data = cast(pl.DataFrame, exp["data"])
    exp_chemistry = cast(pl.DataFrame, exp["chemistry"])

    meta = exp_metadata.filter(
        (pl.col("cell_line") == "THP-1")
        & (pl.col("timepoint") == "24h")
        & (
            # vcpi stores 10 µM as 10000 nM
            ((pl.col("compound_concentration") == 10_000)
             & (pl.col("compound_concentration_unit") == "nM"))
            | (pl.col("user_compound_id") == "DMSO")
        )
    )
    keep = set(meta["sequenced_id"].cast(pl.Utf8).to_list())
    data = exp_data.select(
        ["gene_id", *[c for c in exp_data.columns if c != "gene_id" and c in keep]]
    )
    counts_pieces.append(data.to_pandas().set_index("gene_id"))
    metadata_pieces.append(meta.to_pandas())
    chemistry_pieces.append(exp_chemistry.to_pandas())
    del exp, meta, data

counts = (
    pd.concat(counts_pieces, axis=1, join="outer")
    .fillna(0)
    .astype("int32")
    .reset_index()
)
metadata = pd.concat(metadata_pieces, ignore_index=True)
chemistry = (
    pd.concat(chemistry_pieces, ignore_index=True)
    .drop_duplicates(subset=["compound"])
    .reset_index(drop=True)
)

counts.to_parquet(DATA_DIR / "train_counts.parquet")        # 1.5 GB, 78,778 genes x 32,500 samples
metadata.to_parquet(DATA_DIR / "train_metadata.parquet")    #   3 MB, 32,500 samples x 26 columns
chemistry.to_parquet(DATA_DIR / "train_chemistry.parquet")  # 1.5 MB, 14,031 unique compounds x 13 columns