# VirtualCell Hackathon Starter Repo

This workspace is set up for the VCPI Prediction Contest 2026 task:
- Input: compound chemistry (including SMILES)
- Target: per-gene mean expression in THP-1 cells at 24h, 10 uM

## What is already configured

- `uv` project initialized
- Dependencies installed from GitHub:
  - `vcpi-prediction-contest`
  - `vcpi`
- Local virtual environment created at `.venv/`

## Quick start

1. Sync environment (if needed):

```powershell
uv sync
```

2. Set your API token for `vcpi`:

```powershell
# PowerShell (current session)
$env:TVC_TOKEN = "your-token-here"
```

For persistent setup, add `TVC_TOKEN` to your OS/user environment variables.

3. Run a local setup smoke test:

```powershell
uv run python scripts/smoke_test.py
```

## Installed package sources

Dependencies are pinned in `pyproject.toml` and `uv.lock`.

- Contest package: `https://github.com/virtualcell-vcpi/vcpi-prediction-contest-2026.git`
- Client package: `https://github.com/virtualcell-vcpi/vcpi-client.git`

## Suggested next steps for modeling

1. Explore accessible datasets via `vcpi.list_datasets()`.
2. Pull metadata + chemistry for feature engineering.
3. Build a compound-level model that predicts vector outputs over the scored gene set.
4. Validate output schema early (compound x gene predictions).
