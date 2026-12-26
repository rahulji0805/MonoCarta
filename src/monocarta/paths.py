"""Where files are kept, and how to name commands: in a clone, or in an installed package."""

import sys
from pathlib import Path

_CLONE = Path(__file__).resolve().parents[2]
IN_CLONE = (_CLONE / "pyproject.toml").is_file() and (_CLONE / "configs").is_dir()
# Holds configs/cameras and runs/app. An installed package must not write next to its own code:
# that folder may be read-only, and is deleted with the environment.
WORKSPACE = _CLONE if IN_CLONE else Path.home() / "monocarta-files"

RUN_COMMAND = "uv run python apps/run_slam.py" if IN_CLONE else "monocarta-run"
CALIBRATE_COMMAND = "uv run python apps/calibrate.py" if IN_CLONE else "monocarta-calibrate"
_PACKAGES = {"viewer": "rerun-sdk", "learned": "torch", "mesh": "scikit-image"}


def install_hint(extra: str) -> str:
    """The command that adds the main package of an optional part."""
    if IN_CLONE:
        return f"uv sync --inexact --extra {extra}"
    return f"pip install {_PACKAGES[extra]}"


def allow_any_file_name() -> None:
    """Print characters that the terminal does not know as escapes, instead of failing.

    On Windows, output that goes to a file or another program often uses an old 8-bit encoding.
    A path in Hindi would otherwise end the run before its results are saved.
    """
    if hasattr(sys.stdout, "reconfigure"):  # tests may replace the stream
        sys.stdout.reconfigure(errors="backslashreplace")
