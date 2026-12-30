"""Round 3 read-only sources. Never import or call a human data reader."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REPORT = ROOT / "reports/synthetic_generation_round3"
RUN = ROOT / "runs/synthetic_generation_round3/sg3.1"
R2 = ROOT / "reports/synthetic_generation_round2"
PRIOR = ROOT / "reports/synthetic_generation"
PORT = ROOT.parent / "atrix-simulation-generation-r2/runs/synthetic_generation_round2/sg2.1/export"
sys.path.insert(1, str(ROOT / "experiments/synthetic_generation_round2"))
import base

sha = base.sha
dump = base.dump
table = base.table

PLAN = json.loads((HERE / "plan.json").read_text())
GATE = json.loads((ROOT / "reports/round3_transfer/gate_lock.json").read_text())
TOL = PLAN["thresholds"]["replay_atol"]
LIMIT = PLAN["thresholds"]["max_recombine_uv"]


def read(path):
    return json.loads(path.read_text())


def check():
    for name, h in read(REPORT / "input_lock.json")["hashes"].items():
        if sha(ROOT / name) != h:
            raise ValueError(name)
    assert sha(PORT / "manifest/manifest.json") == sha(R2 / "manifest.json")


def archive():
    legacy = read(PRIOR / "physiology.json")["arms"]
    bg = read(R2 / "paired.json")["BG2"]
    return {"R": legacy["regional"]["results"], "BG2": bg["metrics"]}


def stats(x, median=False):
    x = np.asarray(x, dtype=float)
    f = np.median if median else np.mean
    idx = np.random.default_rng(42).integers(len(x), size=(10000, len(x)))
    return {"n": len(x), "estimate": f(x), "ci95": np.percentile(f(x[idx], axis=1), [2.5, 97.5])}


def record(name, data):
    path = REPORT / "run_log.jsonl"
    with path.open("a") as fp:
        fp.write(
            json.dumps(
                {"stage": name, "config": sha(HERE / "plan.json"), **data},
                default=lambda x: x.tolist(),
                allow_nan=False,
            )
            + "\n"
        )


def fingerprint(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
