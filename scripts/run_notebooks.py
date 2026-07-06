from __future__ import annotations

import argparse
import contextlib
import io
import os
import sys
import time
import traceback
from pathlib import Path

import nbformat
from nbclient import NotebookClient

NOTEBOOKS: list[str] = [
    "google_tabfm_classification_tutorial.ipynb",
    "google_tabfm_regression_tutorial.ipynb",
    "xgboost_classification_tutorial.ipynb",
    "tabpfn_v3_classification_tutorial.ipynb",
    "mitra_classification_tutorial.ipynb",
    "tabiclv2_regression_tutorial.ipynb",
    "lightgbm_regression_tutorial.ipynb",
    "catboost_regression_tutorial.ipynb",
]


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Execute tutorial notebooks reproducibly.")
    p.add_argument("--list", action="store_true", help="List notebooks and exit.")
    p.add_argument("--all", action="store_true", help="Run all notebooks.")
    p.add_argument("--notebook", type=str, help="Run a single notebook by path or name.")
    p.add_argument(
        "--mode",
        choices=["auto", "kernel", "python"],
        default="auto",
        help=(
            "Execution mode. 'kernel' uses a Jupyter kernel (nbclient). "
            "'python' executes code cells in-process (no sockets). "
            "'auto' tries kernel then falls back to python."
        ),
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=_repo_root() / "artifacts" / "executed",
        help="Directory for executed notebook outputs.",
    )
    p.add_argument("--timeout-sec", type=int, default=60 * 60, help="Per-notebook timeout.")
    return p.parse_args(argv)


def _resolve_notebook(arg: str) -> Path:
    p = Path(arg)
    if p.exists():
        return p.resolve()
    candidate = _repo_root() / arg
    if candidate.exists():
        return candidate.resolve()
    raise FileNotFoundError(f"Notebook not found: {arg}")


def _execute_notebook(nb_path: Path, out_dir: Path, timeout_sec: int) -> Path:
    nb = nbformat.read(nb_path, as_version=4)
    return _execute_notebook_kernel(nb, nb_path=nb_path, out_dir=out_dir, timeout_sec=timeout_sec)


def _execute_notebook_kernel(nb: nbformat.NotebookNode, nb_path: Path, out_dir: Path, timeout_sec: int) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    client = NotebookClient(
        nb,
        timeout=timeout_sec,
        kernel_name="python3",
        resources={"metadata": {"path": str(nb_path.parent)}},
    )
    client.execute()

    out_path = out_dir / nb_path.name
    nbformat.write(nb, out_path)
    return out_path


@contextlib.contextmanager
def _chdir(path: Path):
    prev = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(prev)


def _execute_notebook_python(nb_path: Path, out_dir: Path) -> Path:
    """
    Execute a notebook without a Jupyter kernel by `exec`-ing code cells sequentially.

    This mode avoids opening sockets (useful in restricted environments) but does not
    produce rich notebook outputs. It writes a log file under `out_dir`.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    # Avoid interactive backends during headless runs.
    os.environ.setdefault("MPLBACKEND", "Agg")

    nb = nbformat.read(nb_path, as_version=4)

    stdout = io.StringIO()
    stderr = io.StringIO()

    t0 = time.time()
    ok = False
    exc: BaseException | None = None

    glb: dict[str, object] = {"__name__": "__main__", "__file__": str(nb_path)}

    with _chdir(nb_path.parent), contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        try:
            for i, cell in enumerate(nb.get("cells", [])):
                if cell.get("cell_type") != "code":
                    continue
                code = cell.get("source", "")
                if isinstance(code, list):
                    code = "".join(code)
                exec(compile(code, f"{nb_path.name}#cell-{i}", "exec"), glb)
            ok = True
        except BaseException as e:  # noqa: BLE001
            exc = e
            traceback.print_exc()

    dt = time.time() - t0

    log_path = out_dir / f"{nb_path.stem}.log"
    parts = [
        f"notebook: {nb_path}\n",
        f"mode: python\n",
        f"ok: {ok}\n",
        f"elapsed_sec: {dt:.3f}\n",
        "\n=== STDOUT ===\n",
        stdout.getvalue(),
        "\n=== STDERR ===\n",
        stderr.getvalue(),
    ]
    log_path.write_text("".join(parts))

    if exc is not None:
        raise exc
    return log_path


def main(argv: list[str]) -> int:
    args = _parse_args(argv)

    if args.list:
        for n in NOTEBOOKS:
            print(n)
        return 0

    def run_one(nb_path: Path) -> Path:
        if args.mode == "python":
            return _execute_notebook_python(nb_path, out_dir=args.out_dir)
        if args.mode == "kernel":
            nb = nbformat.read(nb_path, as_version=4)
            return _execute_notebook_kernel(nb, nb_path=nb_path, out_dir=args.out_dir, timeout_sec=args.timeout_sec)

        # auto: try kernel first, fall back to python if kernel startup is blocked.
        try:
            nb = nbformat.read(nb_path, as_version=4)
            return _execute_notebook_kernel(nb, nb_path=nb_path, out_dir=args.out_dir, timeout_sec=args.timeout_sec)
        except PermissionError:
            print(
                f"[run_notebooks] kernel execution blocked for {nb_path.name}; falling back to python exec",
                file=sys.stderr,
            )
            return _execute_notebook_python(nb_path, out_dir=args.out_dir)

    if args.notebook:
        out_path = run_one(_resolve_notebook(args.notebook))
        print(str(out_path))
        return 0

    if args.all:
        for name in NOTEBOOKS:
            nb_path = _resolve_notebook(name)
            print(f"[run_notebooks] running {nb_path.name} ...", file=sys.stderr)
            out_path = run_one(nb_path)
            print(str(out_path))
        return 0

    raise SystemExit("Choose one: --list, --notebook <path>, or --all")


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
