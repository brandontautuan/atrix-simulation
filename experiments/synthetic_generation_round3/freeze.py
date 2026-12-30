"""Freeze numerical inputs and anonymous montage definitions before scoring."""

import importlib.metadata
import platform
import sys
import time

from shared import GATE, HERE, PLAN, PORT, PRIOR, R2, REPORT, ROOT, archive, dump, read, record, sha


def main():
    start = time.perf_counter()
    assert not (REPORT / "input_lock.json").exists()
    hashes = read(R2 / "hashes.json")
    hashes.update(
        {
            k: v
            for k, v in read(R2 / "input_lock.json")["sha256"].items()
            if k.startswith(
                (
                    "src/atrix/",
                    "configs/",
                    "experiments/synthetic_generation/",
                    "experiments/synthetic_transfer/",
                )
            )
            or k == "uv.lock"
        }
    )
    for f in ["gate_lock.json", "gate_result.json"]:
        path = ROOT / "reports/round3_transfer" / f
        hashes[str(path.relative_to(ROOT))] = sha(path)
    for file in ["physiology.json", "inputs.json", "hashes.json"]:
        p = PRIOR / file
        hashes[str(p.relative_to(ROOT))] = sha(p)
    assert all(hashes[k] == h for k, h in GATE["sha256"].items())
    assert all(sha(ROOT / k) == h for k, h in hashes.items())
    hashes[str((HERE / "plan.json").relative_to(ROOT))] = sha(HERE / "plan.json")
    assert sha(PORT / "manifest/manifest.json") == sha(R2 / "manifest.json")
    example = {str(p.relative_to(PORT)): sha(p) for p in (PORT / "V000-P03").glob("*/*")}
    prev = archive()
    assert all(
        prev["R"]["full"][k]["human"] == prev["BG2"]["full"][k]["human"] for k in GATE["criteria"]
    )
    dump(
        REPORT / "input_lock.json",
        {
            "base": PLAN["base"],
            "hashes": hashes,
            "example": example,
            "python": sys.version,
            "platform": platform.platform(),
            "packages": {
                k: importlib.metadata.version(k) for k in ["numpy", "scipy", "mne", "matplotlib"]
            },
            "scope": "Historical gate digest recorded. No human per-patient summaries or arrays opened. Anonymous montage order from previously supplied benchmark channel definitions.",
        },
    )
    record(
        "freeze",
        {
            "seconds": time.perf_counter() - start,
            "inputs": len(hashes),
            "plan": sha(HERE / "plan.json"),
        },
    )
    print("Locked", len(hashes))


if __name__ == "__main__":
    main()
