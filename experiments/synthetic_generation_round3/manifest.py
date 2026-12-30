"""Record and verify the local release without any signal payloads."""

import json

from shared import HERE, REPORT, ROOT, RUN, check, dump, read, sha


def main():
    check()
    path = REPORT / "run_manifest.json"
    files = sorted(
        f for folder in (HERE, REPORT) for f in folder.iterdir() if f.is_file() and f != path
    )
    hashes = {str(f.relative_to(ROOT)): sha(f) for f in files}
    candidate = read(REPORT / "candidate_lock.json")
    assert all(hashes[k] == h for k, h in candidate["sha256"].items())
    stages = [json.loads(line) for line in (REPORT / "run_log.jsonl").read_text().splitlines()]
    assert all(stage["config"] == sha(HERE / "plan.json") for stage in stages)
    checkpoints = list((RUN / "checkpoint").glob("V*.json"))
    assert len(checkpoints) == 24
    release = {
        "version": "sg3.1",
        "branch": "research/synthetic-generation-round3",
        "base": read(REPORT / "input_lock.json")["base"],
        "plan_commit": "826e8c693b62b13c8803eae00d48e01a61d78c1d",
        "development_commit": "62a4125f386a64dfa494be510b2bf3bd74a2d014",
        "candidate_commit": "4ec4ef608328da7ee73ebbbdcbf9ab3e9eff0629",
        "corpus_manifest_sha256": read(REPORT / "replay.json")["manifest"],
        "stage_seconds": {row["stage"]: row.get("seconds") for row in stages},
        "checkpoint_bytes": sum(f.stat().st_size for f in checkpoints),
        "report_bytes_excluding_manifest": sum(
            f.stat().st_size for f in files if f.parent == REPORT
        ),
        "sha256": hashes,
        "tests": "46 passed, scoped ruff clean",
        "corrections": [
            "Regression fixture V061-P41 had no cluster. Replaced with V061-P39 and reran tests.",
            "Resolved lint in the post-assay table script. No changes to scoring or frozen inputs.",
        ],
        "decision": "Retain controls. Reject packet replacement.",
        "signal_arrays_committed": 0,
    }
    dump(path, release)
    print("Verified", len(hashes), "files,", len(checkpoints), "checkpoints")


if __name__ == "__main__":
    main()
