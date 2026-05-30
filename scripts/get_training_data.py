import pandas as pd
import polars as pl
import vcpi
from vcpi_prediction_contest import load_weights_matrix

load_weights_matrix().to_parquet("weights.parquet")  # 375 MB, (12,995 genes x 14,031 compounds)

JOBS = ["tvc-bhr-009", "tvc-kdl-010", "tvc-qnu-012"]
counts_pieces, metadata_pieces, chemistry_pieces = [], [], []
for job in JOBS:
    exp = vcpi.load_experiment(job)
    meta = exp["metadata"].filter(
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
    data = exp["data"].select(
        ["gene_id", *[c for c in exp["data"].columns if c != "gene_id" and c in keep]]
    )
    counts_pieces.append(data.to_pandas().set_index("gene_id"))
    metadata_pieces.append(meta.to_pandas())
    chemistry_pieces.append(exp["chemistry"].to_pandas())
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

counts.to_parquet("train_counts.parquet")        # 1.5 GB, 78,778 genes x 32,500 samples
metadata.to_parquet("train_metadata.parquet")    #   3 MB, 32,500 samples x 26 columns
chemistry.to_parquet("train_chemistry.parquet")  # 1.5 MB, 14,031 unique compounds x 13 columns