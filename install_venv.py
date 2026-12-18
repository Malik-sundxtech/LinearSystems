from pathlib import Path
import platform
import subprocess
import sys


PROJECT_ROOT = Path(__file__).resolve().parent
VENV_DIR = PROJECT_ROOT / ".venv"
PYPROJECT_FILE = PROJECT_ROOT / "pyproject.toml"


def run(command: list[str]) -> None:
    """Run a command and stop with a readable error if it fails."""
    print("$", " ".join(command))
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def get_venv_python() -> Path:
    if platform.system().lower() == "windows":
        return VENV_DIR / "Scripts" / "python.exe"
    return VENV_DIR / "bin" / "python"


def main() -> None:
    if not PYPROJECT_FILE.is_file():
        raise FileNotFoundError(f"Missing pyproject.toml: {PYPROJECT_FILE}")

    system = platform.system()
    if system not in {"Windows", "Darwin", "Linux"}:
        raise RuntimeError(f"Unsupported operating system: {system}")

    print(f"Detected operating system: {system}")

    if not VENV_DIR.is_dir():
        print(f"Creating virtual environment at: {VENV_DIR}")
        run([sys.executable, "-m", "venv", str(VENV_DIR)])
    else:
        print(f"Using existing virtual environment at: {VENV_DIR}")

    venv_python = get_venv_python()
    if not venv_python.is_file():
        raise RuntimeError(f"Virtual environment Python not found: {venv_python}")

    run([str(venv_python), "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel"])
    run([str(venv_python), "-m", "pip", "install", "--editable", str(PROJECT_ROOT)])

    print("\nVirtual environment setup complete.")
    if system == "Windows":
        print("Activate it with:")
        print(r"  .venv\Scripts\activate")
    else:
        print("Activate it with:")
        print("  source .venv/bin/activate")


if __name__ == "__main__":
    main()
