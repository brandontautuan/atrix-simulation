"""One validation decision, then one untouched virtual test cohort."""

import json
import time

from base import CONFIG, REPORT, check, dump, note, sha
from compare import choose, stage


def validation():
    check()
    start = time.perf_counter()
    assert (REPORT / "stress.json").exists()
    dev = json.loads((REPORT / "development_metrics.json").read_text())
    provisional = choose(dev)
    val = stage("validation", range(300, 350), 1, ["BG0", "BG1", "BG2"])
    approved = "BG2" if provisional == choose(val) == "BG2" else "BG0"
    lock = {
        "selected": approved,
        "development": provisional,
        "validation": choose(val),
        "config": CONFIG,
        "development_hash": sha(REPORT / "development_metrics.json"),
        "validation_hash": sha(REPORT / "validation_metrics.json"),
        "scope": "engineering only",
        "test": "350–399, parent 0, fixed before scoring",
    }
    dump(REPORT / "selection.json", lock)
    note("4-freeze", "complete", start, [REPORT / "selection.json"], selected=approved)
    print("Selected", approved)


def final():
    check()
    lock = json.loads((REPORT / "selection.json").read_text())
    assert lock["config"] == CONFIG
    assert all(
        sha(REPORT / (k + "_metrics.json")) == lock[k + "_hash"]
        for k in ["validation", "development"]
    )
    candidate = lock["selected"]
    result = stage("test", range(350, 400), 0, [candidate])
    assert result[candidate]["flat"]["mean"] == result[candidate]["nonfinite"]["mean"] == 0
    assert result[candidate]["arms"]["C"]["maximum_r"] < 0.9999
    print("Confirmed", candidate)


if __name__ == "__main__":
    validation()
