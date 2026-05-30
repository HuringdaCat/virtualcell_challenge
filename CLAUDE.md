# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

VCPI Prediction Contest 2026: predict per-gene mean expression in THP-1 cells at 24h, 10 µM given compound chemistry (SMILES). Output is a compound × gene prediction matrix scored against `weights.parquet`.

## Commands

```powershell
uv sync                                    # install/update dependencies
uv run python scripts/smoke_test.py        # verify environment and TVC_TOKEN
uv run python scripts/get_training_data.py # re-download training data (slow, ~2 GB)
uv run python <your_script.py>             # run any script in the venv
```

### Baseline Pipeline (run in order)

```powershell
uv run python scripts/01_qc_filter.py           # QC: drop edge/low-quality samples
uv run python scripts/02_normalize.py           # CPM + log1p normalization
uv run python scripts/03_batch_analysis.py      # PCA by job, batch effect check
uv run python scripts/04_dmso_baseline.py       # per-job DMSO pseudobulk means
uv run python scripts/05_compound_targets.py    # per-compound delta targets (batch-aware)
uv run python scripts/06_chemical_features.py   # Morgan + MACCS + ChemBERTa + physchem
uv run python scripts/07_chemical_space.py      # UMAP + coverage analysis (optional)
uv run python scripts/08_train_baseline.py      # train Ridge + KNN models
uv run python scripts/09_predict_all.py         # assemble final predictions.parquet
# Optional bioinfo analyses:
uv run python scripts/10_differential_expression.py
uv run python scripts/11_pathway_analysis.py
```

## Environment Setup

`TVC_TOKEN` must be set for any `vcpi` API calls. It is loaded automatically from `.env` at repo root by `scripts/data_access.py`. Set it once:

```powershell
# Add to .env file at repo root:
TVC_TOKEN=your-token-here
```

## Data

Training data is already downloaded to `data/`:

| File | Size | Shape | Description |
|---|---|---|---|
| `train_counts.parquet` | 1.5 GB | 78,778 genes × 32,500 samples | Raw integer count matrix |
| `train_metadata.parquet` | 3 MB | 32,500 samples × 26 cols | Sample metadata (cell line, timepoint, compound, concentration) |
| `train_chemistry.parquet` | 1.5 MB | 14,031 compounds × 13 cols | Compound info including SMILES |
| `weights.parquet` | 375 MB | 12,995 genes × 14,031 compounds | Scoring weights matrix for the contest |

These parquet files are at the repo root level in the git status (untracked). The filtered training set covers THP-1 / 24h / 10 µM samples plus DMSO controls across jobs `tvc-bhr-009`, `tvc-kdl-010`, `tvc-qnu-012`.

## Architecture

- **`scripts/data_access.py`** — reference for all `vcpi` API patterns: listing datasets, SQL-filtered queries, loading single or multiple experiments (returns polars DataFrames for `data`, `metadata`, `chemistry`).
- **`scripts/get_training_data.py`** — how training data was assembled: filters metadata in polars, joins across three jobs, converts to pandas, saves parquet.
- **`scripts/smoke_test.py`** — checks package versions and token presence.

### Key packages

- `vcpi` (from GitHub) — data access client; returns polars DataFrames
- `vcpi-prediction-contest` (from GitHub) — provides `load_weights_matrix()` for the scoring weights
- `polars` — used for experiment data manipulation
- `pandas` / `pyarrow` — used for final parquet output
- `scikit-learn`, `scipy`, `statsmodels` — modeling and statistics
- `rdkit` — molecular fingerprints (Morgan ECFP4, MACCS keys)
- `transformers`, `torch` — ChemBERTa SMILES embeddings (`seyonec/ChemBERTa-zinc-base-v1`)
- `umap-learn`, `matplotlib`, `seaborn` — visualization
- `gseapy` — pathway enrichment (GSEA)

### Modeling task

Input: compound SMILES (from `train_chemistry.parquet`, column `smiles`).  
Target: per-gene mean expression across replicates, limited to the 12,995 scored genes in `weights.parquet`.  
Prediction schema: compound × gene matrix matching the columns/rows of the weights matrix.

### Modeling strategy

- **Seen compounds** (appear in `train_metadata.parquet`): use measured absolute mean expression directly — no model.
- **Unseen compounds**: predict perturbation delta via ensemble of RidgeCV (Morgan + MACCS + ChemBERTa + physchem) and KNN (Morgan Jaccard similarity), then add global DMSO baseline.
- **Batch**: handled during target computation (per-job DMSO subtraction, then average deltas across jobs). Batch is NOT a model feature because it is unknown for unseen test compounds.
- **ChemBERTa embeddings** are cached to `data/chemberta_embeddings.parquet` after first run (~5–15 min on CPU).
- **Final output**: `data/predictions.parquet` (14,031 compounds × 12,995 genes).

### Important data notes

- `train_counts.parquet` stores `gene_id` as a regular column — call `set_index("gene_id")` after loading.
- `sequenced_id` is the join key between metadata and counts columns.
- `weights.parquet` is genes × compounds (index = gene IDs, columns = compound UUIDs); predictions must match this orientation.
