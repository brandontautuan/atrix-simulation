"""Round 2 paths, deterministic streams and synthetic-only validation."""

import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PILOT = ROOT / "experiments/synthetic_generation"
sys.path.insert(0, str(PILOT))
from common import NAMES, sha, write

P = json.loads((HERE / "plan.json").read_text())
REPORT = ROOT / "reports/synthetic_generation_round2"
RUN = ROOT / "runs/synthetic_generation_round2" / P["version"]
OLD = ROOT / "reports/synthetic_generation"
CONFIG = sha(HERE / "plan.json")
LIMIT = P["metrics"]["tolerances"]
SEED = P["lineage"]["seed"]
HZ = 500
N = 2000
BANDS = [(0.5, 4), (4, 8), (8, 13), (13, 30), (30, 45)]


def rng(a, p, stream, slot=0):
    return np.random.default_rng([SEED, a, p, stream, slot])


def check():
    lock = json.loads((REPORT / "input_lock.json").read_text())
    for name, expected in lock["sha256"].items():
        if sha(ROOT / name) != expected:
            raise ValueError(f"Changed input {name}")
    assert tuple(P["contract"]["names"]) == NAMES


def dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    write(tmp, data)
    os.replace(tmp, path)


def table(path, rows):
    with path.open("w") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def note(stage, status, start, paths=(), **kwargs):
    path = REPORT / "run_index.jsonl"
    row = {
        "id": P["version"],
        "config": CONFIG,
        "stage": stage,
        "status": status,
        "seconds": round(time.perf_counter() - start, 3),
        "outputs": {str(p.relative_to(ROOT)): sha(p) for p in paths},
        **kwargs,
    }
    with path.open("a") as fp:
        fp.write(json.dumps(row, default=lambda x: x.tolist(), allow_nan=False) + "\n")


def partition(a):
    if not 0 <= a < 400:
        raise ValueError("Anatomy outside frozen split")
    return "development" if a < 300 else "validation" if a < 350 else "test"


def series(a, p):
    return f"V{a:03d}-P{p:02d}"
