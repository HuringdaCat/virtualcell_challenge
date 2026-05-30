from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import os


def pkg_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "NOT INSTALLED"


def load_token_from_dotenv() -> None:
    """Load TVC_TOKEN from repo root .env if not already in the process env."""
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
    load_token_from_dotenv()

    print("Environment smoke test")
    print(f"vcpi: {pkg_version('vcpi')}")
    print(f"vcpi-prediction-contest: {pkg_version('vcpi-prediction-contest')}")

    has_token = bool(os.getenv("TVC_TOKEN"))
    print(f"TVC_TOKEN set: {has_token}")

    if not has_token:
        print("Tip: set TVC_TOKEN before calling authenticated vcpi APIs.")


if __name__ == "__main__":
    main()
