"""Resume after a checkpoint. Completed stages are verified and skipped."""

import argparse
import json
import time

import plots
from audit_corpus import audit
from backgrounds import FAMILIES
from base import REPORT, ROOT, RUN, check, note, sha
from compare import stage
from confirmation import final, validation
from corpus import produce
from frequency_control import run as frequency
from lineage import run as lineage
from mass_grid import grid
from paired import main as paired
from storage import profile
from stress import main as stress


def completed():
    rows = [json.loads(line) for line in (REPORT / "run_index.jsonl").read_text().splitlines()]
    repaired = False
    for row in rows:
        if row["stage"] == "6-remediation":
            repaired = True
        if row["status"] != "complete":
            continue
        for path, expected in row["outputs"].items():
            file = ROOT / path
            if not repaired and row["stage"] == "6-shard" and (RUN / "failed-replay-v1").exists():
                file = RUN / "failed-replay-v1/corpus" / file.name
            if sha(file) != expected:
                raise ValueError(f"Changed checkpoint {path}")
    return {row["stage"] for row in rows if row["status"] == "complete"}


def resume():
    check()
    done = completed()
    jobs = [
        ("2-mass", grid),
        ("2-paired", paired),
        ("development", lambda: stage("development", range(24), 0, FAMILIES)),
        ("3-F", frequency),
        ("3", stress),
        ("4-freeze", validation),
        ("test", final),
        ("5", profile),
        ("6", produce),
        ("6-audit", lambda: audit(RUN / "manifest.json")),
        ("6-lineage", lineage),
    ]
    for name, action in jobs:
        if name in done:
            continue
        start = time.perf_counter()
        try:
            action()
        except Exception as e:
            note(name, "failed", start, reason=str(e))
            raise
    plots.coverage()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true", required=True)
    parser.parse_args()
    resume()
