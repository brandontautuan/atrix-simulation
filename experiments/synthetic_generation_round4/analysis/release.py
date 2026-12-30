"""Verify provenance and record the lightweight local release."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit4 import HERE, OUT, ROOT, RUN, dump, read, sha, validate


def main():
    validate()
    for k, filename in [
        ("correction", "permutations"),
        ("clock", "clock11"),
        ("cluster", "clusters"),
        ("projection", "projection"),
    ]:
        assert sha(HERE / "analysis" / (filename + ".py")) == read(OUT / (k + "_lock.json"))["code"]
    out = OUT / "run_manifest.json"
    files = [
        f
        for d in (HERE, OUT)
        for f in d.rglob("*")
        if f.is_file() and f != out and f.suffix in [".csv", ".md", ".json", ".py", ".png"]
    ]
    checkpoints = list(RUN.rglob("*.json"))
    assert len(checkpoints) == 88
    result = {
        "version": "sg4.1",
        "base": read(OUT / "lock.json")["base"],
        "branch": "research/synthetic-generation-round4",
        "plan_commit": "4f6d400",
        "replay_commit": "db1f87d",
        "cluster_commit": "db776f3",
        "clock_commit": "cf98a64",
        "projection_commit": "4ce85b6",
        "run": read(OUT / "execution.json"),
        "cluster": read(OUT / "cluster_run.json"),
        "corrections": [
            "Checkpoint seed 713 restarted per head. Independent correction restored continuous order.",
            "Clock11 supplemental draws were computed separately.",
            "Original cluster stratum had two windows per head. Extended this stratum only.",
        ],
        "data": "Numeric diagnostics and plots only. No EEG payloads.",
        "checkpoint_count": len(checkpoints),
        "checkpoint_bytes": sum(f.stat().st_size for f in checkpoints),
        "report_bytes": sum(f.stat().st_size for f in files if OUT in f.parents),
        "sha256": {str(f.relative_to(ROOT)): sha(f) for f in sorted(files)},
    }
    dump(out, result)
    print("Verified", len(files), "files,", len(checkpoints), "checkpoints")


if __name__ == "__main__":
    main()
