"""Run-directory helpers shared by main.py and the convergence study.

Convention: before a new run, the current contents of results/ are copied into
results_{N}/ where N = max(existing N) + 1. Nothing is ever opened in a viewer.
"""
from pathlib import Path
import re
import shutil

_RUN_DIR_PATTERN = re.compile(r"^results_(\d+)$")


def next_run_number(root: Path) -> int:
    """Return max(N)+1 among existing results_{N}/ directories under root."""
    max_n = 0
    if not root.exists():
        return 1
    for entry in root.iterdir():
        if not entry.is_dir():
            continue
        match = _RUN_DIR_PATTERN.fullmatch(entry.name)
        if match:
            max_n = max(max_n, int(match.group(1)))
    return max_n + 1


def archive_results(src: Path, dst: Path) -> None:
    """Copy files from src into dst. No-op if src is missing or empty."""
    if not src.exists():
        return
    files = [p for p in src.iterdir() if p.is_file()]
    if not files:
        return
    dst.mkdir(parents=True, exist_ok=True)
    for file_path in files:
        shutil.copy2(file_path, dst / file_path.name)
    print(f"Archived {len(files)} file(s) from '{src.name}' -> '{dst.name}'")


def prepare_results(root: Path) -> Path:
    """Archive the previous run and return a freshly created results/ path."""
    results = root / "results"
    if results.exists() and any(results.iterdir()):
        archive_results(results, root / f"results_{next_run_number(root)}")
    if results.exists():
        shutil.rmtree(results)
    results.mkdir(parents=True)
    return results