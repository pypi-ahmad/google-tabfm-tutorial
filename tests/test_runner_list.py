from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def test_runner_can_list_notebooks() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [sys.executable, str(repo_root / "scripts" / "run_notebooks.py"), "--list"],
        cwd=repo_root,
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    out = proc.stdout.strip()
    assert "google_tabfm_classification_tutorial.ipynb" in out

