from importlib.metadata import PackageNotFoundError, version
import os


def pkg_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "NOT INSTALLED"


def main() -> None:
    print("Environment smoke test")
    print(f"vcpi: {pkg_version('vcpi')}")
    print(f"vcpi-prediction-contest: {pkg_version('vcpi-prediction-contest')}")

    has_token = bool(os.getenv("TVC_TOKEN"))
    print(f"TVC_TOKEN set: {has_token}")

    if not has_token:
        print("Tip: set TVC_TOKEN before calling authenticated vcpi APIs.")


if __name__ == "__main__":
    main()
