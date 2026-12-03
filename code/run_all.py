"""Run data preparation, training, evaluation, figures and tables in order.

OpenAI Codex assisted with implementation. Each stage can also run separately.
"""

import argparse
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path
import os
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
STAGES = [
    "02_prepare_data.py",
    "03_explore_data.py",
    "04_run_baselines.py",
    "05_train_models.py",
    "06_supplementary.py",
    "07_evaluate.py",
    "08_context_ablation.py",
    "09_make_figures.py",
    "10_make_tables.py",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="A new directory for this run.")
    parser.add_argument(
        "--raw-file", type=Path, help="An existing official CSV; avoids downloading."
    )
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    target = (args.output_dir or ROOT / "data/runs" / stamp).resolve()
    if target.exists():
        raise FileExistsError(f"Output directory already exists: {target}")
    for name in [
        "code",
        "figures",
        "data/raw",
        "data/processed",
        "data/local",
        "data/reproduction",
    ]:
        if target.is_relative_to(ROOT / name):
            raise ValueError(f"Output must be outside {name}: {target}")
    data_stage = import_module("01_get_data")
    if args.raw_file is None:
        raw = ROOT / "data/raw" / data_stage.FILENAME
        data_stage.obtain(raw)
    else:
        raw = args.raw_file.resolve()
        data_stage.verify(raw)
    target.mkdir(parents=True)
    shutil.copytree(
        ROOT / "code",
        target / "code",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    for name in ["results", "data/raw", "data/processed", "figures"]:
        (target / name).mkdir(parents=True)
    for name in [".gitignore", "data/license.txt", "data/README.md"]:
        shutil.copy2(ROOT / name, target / name)
    shutil.copy2(raw, target / "data/raw" / data_stage.FILENAME)
    environment = dict(os.environ, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    print(f"Output: {target}", flush=True)
    for index, name in enumerate(STAGES, 1):
        log_path = target / "results" / f"{Path(name).stem}.log"
        print(f"[{index}/{len(STAGES)}] {name}", flush=True)
        with log_path.open("w", encoding="utf-8") as log:
            try:
                subprocess.run(
                    [sys.executable, str(target / "code" / name)],
                    cwd=target,
                    env=environment,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
            except subprocess.CalledProcessError:
                print(f"Stage failed; see {log_path}", file=sys.stderr, flush=True)
                raise
    print(f'Complete. Metrics: {target / "results/test"}', flush=True)
    print(
        f'Figures: {target / "figures"}; tables: {target / "figures/tables"}',
        flush=True,
    )


if __name__ == "__main__":
    main()
