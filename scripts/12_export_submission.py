"""Export wide prediction matrix to contest submission format.

Input (default):
  data/predictions.parquet  with shape (n_test_compounds, n_scored_genes)
  index = compound (user_compound_id), columns = gene_id

Output (default):
  data/submission.parquet with columns:
    - compound (string)
    - gene_id (string)
    - predicted_expression (float)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from vcpi_prediction_contest import load_gene_filter, load_test_compounds

DATA = Path(__file__).parent.parent / "data"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export contest submission file")
    parser.add_argument(
        "--input",
        type=Path,
        default=DATA / "predictions.parquet",
        help="Path to wide prediction matrix parquet",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DATA / "submission.parquet",
        help="Path to output submission file (.parquet or .csv)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    print(f"Loading predictions from {args.input} ...")
    pred = pd.read_parquet(args.input)

    # Accept either explicit "compound" column or index-based compounds.
    if "compound" in pred.columns:
        pred = pred.set_index("compound")

    pred.index = pred.index.astype(str)
    pred.columns = pred.columns.astype(str)

    test_compounds = load_test_compounds()["compound"].astype(str).tolist()
    gene_filter = [str(g) for g in load_gene_filter()]

    missing_compounds = sorted(set(test_compounds) - set(pred.index))
    extra_compounds = sorted(set(pred.index) - set(test_compounds))
    if missing_compounds:
        raise ValueError(
            f"Missing {len(missing_compounds)} test compounds in predictions. "
            f"Examples: {missing_compounds[:5]}"
        )
    if extra_compounds:
        print(
            f"Warning: predictions contain {len(extra_compounds)} extra compounds; "
            "they will be dropped."
        )

    missing_genes = sorted(set(gene_filter) - set(pred.columns))
    extra_genes = sorted(set(pred.columns) - set(gene_filter))
    if missing_genes:
        raise ValueError(
            f"Missing {len(missing_genes)} scored genes in predictions. "
            f"Examples: {missing_genes[:5]}"
        )
    if extra_genes:
        print(
            f"Warning: predictions contain {len(extra_genes)} extra genes; "
            "they will be dropped."
        )

    # Enforce canonical order and non-negativity required by submission spec.
    pred = pred.reindex(index=test_compounds, columns=gene_filter)
    pred = pred.clip(lower=0.0)

    print("Converting wide matrix to long format...")
    out = pred.stack().rename("predicted_expression").reset_index()
    out.columns = ["compound", "gene_id", "predicted_expression"]

    if out["predicted_expression"].isna().any():
        n_nan = int(out["predicted_expression"].isna().sum())
        raise ValueError(f"Submission contains {n_nan} NaN predicted_expression values")

    expected_rows = len(test_compounds) * len(gene_filter)
    if len(out) != expected_rows:
        raise ValueError(f"Row count mismatch: got {len(out)}, expected {expected_rows}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    suffix = args.output.suffix.lower()
    if suffix == ".parquet":
        out.to_parquet(args.output, index=False)
    elif suffix == ".csv":
        out.to_csv(args.output, index=False)
    else:
        raise ValueError("Output must end with .parquet or .csv")

    print(f"Saved submission: {args.output}")
    print(f"Rows: {len(out):,}  Compounds: {len(test_compounds):,}  Genes: {len(gene_filter):,}")


if __name__ == "__main__":
    main()
