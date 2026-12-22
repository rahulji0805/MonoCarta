"""Kept apart from test_app.py, which is skipped where tkinter is missing."""

import subprocess
import sys

START_WITHOUT_TK = """
import sys
sys.modules["tkinter"] = None  # makes "import tkinter" fail
from monocarta.app import main
main()
"""


def test_missing_tk_is_explained():
    run = subprocess.run([sys.executable, "-c", START_WITHOUT_TK], capture_output=True, text=True)
    assert run.returncode == 1
    assert "Traceback" not in run.stderr
    for part in ("python3-tk", "python3-tkinter", "pacman -S tk", "brew install python-tk@"):
        assert part in run.stderr
    assert "apps/run_slam.py" in run.stderr
