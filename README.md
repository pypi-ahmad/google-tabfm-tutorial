# Google TabFM Tutorial (Reproducible, `uv`-managed)

Notebook-first, reproducible tutorials for Google TabFM plus strong tabular baselines.

## Contents

- `google_tabfm_classification_tutorial.ipynb`
- `google_tabfm_regression_tutorial.ipynb`
- `xgboost_classification_tutorial.ipynb`
- `tabpfn_v3_classification_tutorial.ipynb`
- `mitra_classification_tutorial.ipynb`
- `tabiclv2_regression_tutorial.ipynb`
- `lightgbm_regression_tutorial.ipynb`
- `catboost_regression_tutorial.ipynb`

## Setup

Prereqs: `uv`

```bash
uv python install 3.12
uv sync
```

## Run Notebooks

After `uv sync`, open and run notebooks in your editor of choice.

Note: notebooks do not self-install dependencies; the environment is managed centrally via `uv`.

## Real E2E Run (All Notebooks)

This executes notebooks and writes executed copies to `artifacts/executed/` (gitignored):

```bash
uv run python scripts/run_notebooks.py --all
```

Run a single notebook:

```bash
uv run python scripts/run_notebooks.py --notebook google_tabfm_regression_tutorial.ipynb
```

List notebooks:

```bash
uv run python scripts/run_notebooks.py --list
```

## Tests (Smoke)

```bash
uv run pytest -q
```

## Caches / Downloads

- sklearn/OpenML datasets are cached under `.cache_data/` (gitignored).
- TabFM weights are downloaded via Hugging Face caching (location depends on your environment).

## License / Third-Party

This repository is MIT-licensed (see `LICENSE`).

TabFM itself (code and weights) is distributed under its own license/terms by the upstream authors.
Review upstream licensing before any commercial use.

<p align="center">Made with ❤️ by Ahmad Mujtaba</p>
