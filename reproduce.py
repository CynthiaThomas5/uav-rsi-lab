"""One command for a full rerun from public annotations. Run from the repo root."""

import os

for key in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import csv
import subprocess
import sys
from pathlib import Path

from audit import audit
from dataset import prepare
from evaluate import evaluate
from probe import probe
from train import run


def reproduce(out):
    if out.resolve() in [Path("reference").resolve(), Path("data").resolve()]:
        raise ValueError("Use a separate output directory")
    subprocess.run([sys.executable, "-m", "unittest", "-v"], check=True)
    prepare()
    run(out)
    evaluate(out)
    probe(out)
    audit(out)

    def read(root):
        with (root / "summary.csv").open(encoding="utf-8") as f:
            return {(r["condition"], r["method"]): float(r["accuracy"]) for r in csv.DictReader(f)}

    ref, actual = read(Path("reference")), read(out)
    assert ref.keys() == actual.keys()
    print(
        "Largest accuracy difference vs reference in percentage points:",
        max(abs(actual[k] - ref[k]) for k in ref),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("runs"))
    reproduce(parser.parse_args().out)
