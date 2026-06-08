# VCPI Prediction Contest 2026: Hackathon Project

End-to-end pipeline to predict per-gene mean expression in THP-1 cells (24h, 10 uM) from compound chemistry.

Hackathon event page: https://partiful.com/e/4ltwdcESiUvW3BUsX296

![AixBio Hackathon event thumbnail](https://partiful.imgix.net/external/user/amczXQzjDjgKhNuxT2r2KA1dHIE2/GtyGx_7SOfWh04ElMikb9?fit=clip&w=920&auto=format)



This repository captures my full hackathon workflow: data QC, normalization, batch-aware target construction, chemical feature engineering, model training, prediction assembly, and submission export.

## Challenge Summary

- Input: compound chemistry (`SMILES` and related descriptors)
- Output: compound x gene expression predictions for the official scored gene set
- Evaluation: contest-style weighted MSE (`wMSE`, lower is better)

## What I Built

- A reproducible script-based pipeline from raw training data to submission file
- Batch-aware target strategy using per-job DMSO baselines
- Hybrid chemistry feature space:
  - Morgan ECFP4 (2048 bits)
  - MACCS keys (167 bits)
  - ChemBERTa embeddings (768 dims)
  - Physicochemical descriptors (11 dims, scaled)
- Baseline ensemble model for unseen compounds:
  - `RidgeCV` on full feature space
  - `KNN` (Jaccard/Tanimoto-style neighborhood on Morgan bits)
  - Weighted blend selected by CV (`alpha = 0.70` on Ridge)

## Key Results

### Model Performance
![Training curve](figures/readme_training_curve.png)

*5-fold cross-validation weighted MSE. Ensemble (70% Ridge + 30% KNN) outperforms both base models.*

### Chemical Space Coverage
![Chemical space](figures/readme_chemical_space.png)

*UMAP of 14,031 compounds using Morgan fingerprint Jaccard distances. 
Red = training compounds (13,474); blue = unseen test set (557).*


## Repository Structure

```text
scripts/
  01_qc_filter.py
  02_normalize.py
  03_batch_analysis.py
  04_dmso_baseline.py
  05_compound_targets.py
  06_chemical_features.py
  07_chemical_space.py
  08_train_baseline.py
  09_predict_all.py
  10_differential_expression.py
  11_pathway_analysis.py
  12_export_submission.py
  data_access.py
  get_training_data.py
  smoke_test.py

data/
  train_counts.parquet
  train_metadata.parquet
  train_chemistry.parquet
  weights.parquet
  ... generated artifacts
```

## Setup

### 1. Install dependencies

```bash
uv sync
```

### 2. Configure API token

Add to `.env` at repository root:

```bash
TVC_TOKEN=your-token-here
```

### 3. Verify environment

```bash
uv run python scripts/smoke_test.py
```

## Reproduce the Full Pipeline

Run scripts in order:

```bash
uv run python scripts/01_qc_filter.py
uv run python scripts/02_normalize.py
uv run python scripts/03_batch_analysis.py
uv run python scripts/04_dmso_baseline.py
uv run python scripts/05_compound_targets.py
uv run python scripts/06_chemical_features.py
uv run python scripts/07_chemical_space.py      # optional visualization
uv run python scripts/08_train_baseline.py
uv run python scripts/09_predict_all.py
uv run python scripts/12_export_submission.py
```

Optional biological interpretation:

```bash
uv run python scripts/10_differential_expression.py
uv run python scripts/11_pathway_analysis.py
```

## Modeling Notes

- Seen compounds in training are used to build robust targets and evaluate models.
- Unseen official test compounds are predicted entirely by model.
- Final expression is assembled as:

  `prediction = global_dmso + ridge_weight * ridge_delta + knn_weight * knn_delta`

- Non-negativity is enforced before export (submission requirement).
- Output order is validated against contest compound and gene order.

## Main Artifacts

- `data/qc_pass_ids.parquet`
- `data/compound_delta_targets.parquet`
- `data/chemical_features.parquet`
- `data/chemberta_embeddings.parquet` (cached)
- `data/ridge_model.pkl`
- `data/knn_model.pkl`
- `data/ensemble_info.pkl`
- `data/predictions.parquet` (wide matrix)
- `data/submission.parquet` (long-format submission)

## Tech Stack

- Modeling: `scikit-learn`, `scipy`, `statsmodels`
- Chemistry: `rdkit`
- Deep chemical embeddings: `transformers`, `torch` (ChemBERTa)
- Data processing: `pandas`, `pyarrow`, `polars`
- Contest/data client: `vcpi`, `vcpi-prediction-contest`

## Hackathon Takeaways

- Batch-aware target construction mattered for cleaner perturbation signals.
- Combining classical fingerprints with learned embeddings improved robustness.
- A simple, well-validated ensemble outperformed either baseline alone.
- Caching heavy features (ChemBERTa) made iterative experimentation practical.
