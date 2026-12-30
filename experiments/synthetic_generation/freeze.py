"""Prepare immutable anatomy ledger and input provenance without reading recordings."""

import ast
import importlib.metadata
import platform
import sys

from common import HERE, LOCK, NAMES, OLD, PLAN, REPORT, ROOT, sha, write


def main():
    assert not (REPORT / "inputs.json").exists()
    files = [
        *sorted((ROOT / "src/atrix").glob("*.py")),
        HERE / "plan.json",
        ROOT / "uv.lock",
        ROOT / "experiments/vepiset/records.py",
        ROOT / "experiments/vepiset/gate_plan.json",
        ROOT / "experiments/vepiset/prepare.py",
        ROOT / "reports/round2/bundles.json",
        ROOT / "reports/validation/nm000513.json",
        ROOT / "reports/round2/README.md",
        *[
            OLD / name
            for name in ("gate_lock.json", "gate_result.json", "physiology.md", "coupling.json")
        ],
        *[ROOT / file for file in LOCK["sha256"]],
    ]
    hashes = {str(p.relative_to(ROOT)): sha(p) for p in files}
    assert all(hashes[k] == v for k, v in LOCK["sha256"].items())
    assert hashes["reports/round3_transfer/coupling.json"] == LOCK["development_report_sha256"]
    tree = ast.parse((ROOT / "experiments/vepiset/records.py").read_text())
    names = next(
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == "SCALP"
    )
    assert tuple(names) == NAMES
    p = PLAN["pilot"]
    ledger = []
    for split, count in p["splits"].items():
        for _ in range(count):
            i = len(ledger)
            ledger.append({"id": f"P{i:03d}", "split": split, "seed": p["seed"] + i})
    write(REPORT / "splits.json", ledger)
    hashes["reports/synthetic_generation/splits.json"] = sha(REPORT / "splits.json")
    write(
        REPORT / "inputs.json",
        {
            "branch": "research/synthetic-generation",
            "base": PLAN["base"],
            "status": "Clean at checkout. Original research/vepiset-spike-feasibility at fff537c. Separate worktree. No existing visibility or spike_pretraining runs. Historic synthetic round2 baseline and experiments available.",
            "python": sys.version,
            "platform": platform.platform(),
            "packages": {
                name: importlib.metadata.version(name)
                for name in ["numpy", "scipy", "mne", "matplotlib", "pytest", "ruff"]
            },
            "channels": names,
            "sha256": hashes,
        },
    )
    assert len(PLAN["visibility"]["prior"]) + len(PLAN["visibility"]["new"]) == 12


if __name__ == "__main__":
    main()
