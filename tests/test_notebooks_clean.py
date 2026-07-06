from __future__ import annotations

import json
from pathlib import Path

NOTEBOOKS = [
    "google_tabfm_classification_tutorial.ipynb",
    "google_tabfm_regression_tutorial.ipynb",
    "xgboost_classification_tutorial.ipynb",
    "tabpfn_v3_classification_tutorial.ipynb",
    "mitra_classification_tutorial.ipynb",
    "tabiclv2_regression_tutorial.ipynb",
    "lightgbm_regression_tutorial.ipynb",
    "catboost_regression_tutorial.ipynb",
]


def test_notebooks_are_stripped_and_do_not_self_install() -> None:
    repo_root = Path(__file__).resolve().parents[1]

    for nb_name in NOTEBOOKS:
        p = repo_root / nb_name
        assert p.exists(), f"Missing notebook: {nb_name}"

        nb = json.loads(p.read_text())
        for cell in nb.get("cells", []):
            if cell.get("cell_type") != "code":
                continue

            src = "".join(cell.get("source", []))
            assert "!uv pip install" not in src, f"Inline installer remains in {nb_name}"

            outputs = cell.get("outputs", [])
            assert outputs == [], f"Outputs not stripped in {nb_name}"

            assert cell.get("execution_count") is None, f"Execution count not cleared in {nb_name}"

