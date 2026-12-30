"""Regression checks for frozen components, negative paths and paired summaries."""

import csv

import numpy as np
from shared import LIMIT, PORT, REPORT, ROOT, read, sha
from verify import replay


def test_repaired_and_early_cases():
    for a, p in [(2, 4), (19, 41), (61, 39)]:
        shard = read(PORT / "manifest/corpus" / f"V{a:03d}.json")
        result, _ = replay(a, p, shard)
        data = result["data"]["BG2"]["arrays"]
        assert (
            np.max(abs(data["background"] - data["noise"] - data["artifact"] - data["clean"]))
            < LIMIT
        )
        if a == 19:
            assert shard["parents"][p]["windows"][1]["peak"]["C"] == 39
        if a == 61:
            assert any(len(r["events"]) == 2 for r in shard["parents"][p]["windows"])


def test_matched_replay_and_decision():
    lock = read(REPORT / "candidate_lock.json")
    assert all(sha(ROOT / k) == v for k, v in lock["sha256"].items())
    c = read(REPORT / "cohort.json")
    assert c["n"] == 4032 and c["mismatches"] == 12 * c["n"]
    assert c["contrasts"]["C.event_power"]["delta"]["estimate"] == 0
    assert c["contrasts"]["depth.center_event"]["delta"]["estimate"] == 0
    with (REPORT / "confirmation_anatomies.csv").open() as f:
        rows = {(r["anatomy"], r["arm"]): r for r in csv.DictReader(f)}
    d = read(REPORT / "confirmation.json")
    assert len({r["geometry_hash"] for r in d["cases"]}) == 20
    for head in d["cases"]:
        a = head["id"]
        for k in ["eeg.center_event", "depth.center_event", "A.event_power"]:
            assert rows[a, "R"][k] == rows[a, "BG2"][k] == rows[a, "swap"][k]
    assert d["promote"] is False and not d["gates"]["swap"]["full"]["pass"]
    assert d["power_change"]["depth.center_background"] > 0.1
