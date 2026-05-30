from pathlib import Path
import os

import vcpi


def _load_token_from_dotenv() -> None:
    """Load TVC_TOKEN from project .env if it is not already set."""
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


def main() -> None:
    _load_token_from_dotenv()

    if not os.getenv("TVC_TOKEN"):
        raise PermissionError(
            "TVC_TOKEN is not set for this process. "
            "Set it in your current shell or create a .env file at repo root with TVC_TOKEN=..."
        )

    # See what datasets you have access to
    datasets = vcpi.list_datasets()
    print(datasets)

    # Query metadata and chemistry without downloading anything
    df = vcpi.query(
        job="vcpi-0001",
        sql="SELECT * FROM metadata WHERE percent_mitochondrial < 20 LIMIT 5",
    )
    print(df)

    # Download a single experiment
    exp = vcpi.load_experiment("vcpi-0001")
    print(exp["data"])      # gene expression matrix (genes x samples)
    print(exp["metadata"])  # sample metadata
    print(exp["chemistry"]) # compound chemistry

    # Download and merge multiple experiments, expressed genes only
    combined = vcpi.load_experiments(["vcpi-0001", "vcpi-0002"])
    print(combined)

    # Filter to specific samples before merging
    combined = vcpi.load_experiments(
        ["vcpi-0001", "vcpi-0002"],
        sql="SELECT * FROM metadata WHERE user_compound_id = 'DMSO'",
    )
    print(combined)


if __name__ == "__main__":
    main()