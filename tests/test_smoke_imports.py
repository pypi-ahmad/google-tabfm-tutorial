from __future__ import annotations


def test_imports_smoke() -> None:
    import autogluon.tabular  # noqa: F401
    import catboost  # noqa: F401
    import lightgbm  # noqa: F401
    import tabfm  # noqa: F401
    import tabicl  # noqa: F401
    import tabpfn  # noqa: F401
    import torch  # noqa: F401
    import xgboost  # noqa: F401

