"""Read only fixed simulator inputs and committed aggregates. Outputs are experiment-local."""

import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REPORT = ROOT / "reports/synthetic_generation"
RUN = ROOT / "runs/synthetic_generation/phase1-r2.1"
OLD = ROOT / "reports/round3_transfer"
PLAN = json.loads((HERE / "plan.json").read_text())
LOCK = json.loads((OLD / "gate_lock.json").read_text())
NAMES = (
    "Fp1",
    "Fp2",
    "F3",
    "F4",
    "C3",
    "C4",
    "P3",
    "P4",
    "O1",
    "O2",
    "F7",
    "F8",
    "T3",
    "T4",
    "T5",
    "T6",
    "Fz",
    "Cz",
    "Pz",
)
TOL = PLAN["pilot"]["tolerances"]


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def write(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(values, indent=2, allow_nan=False, default=lambda v: v.tolist()) + "\n"
    )


def check():
    for name, h in json.loads((REPORT / "inputs.json").read_text())["sha256"].items():
        if sha(ROOT / name) != h:
            raise ValueError(f"Input hash changed: {name}")


def bootstrap(v):
    x = np.asarray(v)
    draws = np.random.default_rng(42).integers(len(x), size=(10000, len(x)))
    return {
        "n": len(x),
        "mean": x.mean(),
        "ci95": np.quantile(x[draws].mean(1), [0.025, 0.975]),
        "values": x,
    }
