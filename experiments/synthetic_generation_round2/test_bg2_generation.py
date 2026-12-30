"""Numerical contracts and isolation checks using only synthetic fixtures."""

import numpy as np
import pytest
from base import check, partition
from components import car, invariants, phase, process
from engine import anatomy, build, fingerprint, integrity, operator
from metrics import describe
from nuisance import schedule


def test_locks():
    check()
    assert [
        sum(partition(i) == k for i in range(400)) for k in ["development", "validation", "test"]
    ] == [300, 50, 50]
    with pytest.raises(ValueError):
        partition(401)


def test_paired_replay():
    a = build(25, 3, ["BG0", "BG2"])
    b = build(25, 3, ["BG2"])
    assert integrity(a)["max_error_uv"] < 1e-9
    assert fingerprint(a["data"]["BG2"]["arrays"]) == fingerprint(b["data"]["BG2"]["arrays"])
    assert len({x for row in a["meta"]["blocks"] for x in row["event_ids"]}) == 5
    assert np.array_equal(
        a["data"]["BG2"]["arrays"]["C_event"], a["data"]["BG0"]["arrays"]["C_event"]
    )


def test_orientation_replay():
    for p in [3, 4]:
        x = build(2, p, ["BG2"])
        y = build(2, p, ["BG2"])
        assert fingerprint(x["data"]["BG2"]["arrays"]) == fingerprint(y["data"]["BG2"]["arrays"])


def test_cache():
    head, lead, _, _ = anatomy(27)
    h, sites, _, depth, xyz, axes = head
    values = operator(sites, depth, xyz, axes, h["conductivity_s_m"])
    assert all(np.array_equal(x, y) for x, y in zip(lead, values, strict=True))
    assert not np.array_equal(operator(sites, depth, xyz, -axes, h["conductivity_s_m"])[0], lead[0])
    assert not np.array_equal(operator(sites, depth, xyz, axes, [0.33, 1, 0.008, 0.33])[0], lead[0])


def test_transform():
    rng = np.random.default_rng(22)
    x = car(rng.normal(size=(19, 2000)))
    for common in [True, False]:
        y = phase(x, rng, common)
        values = invariants(x, y)
        assert values["magnitude"] < 1e-11 and values["dc_nyquist"] < 1e-11
        assert (values["cross"] < 1e-11) == common
    assert np.array_equal(process(x), process(x + np.zeros_like(x)))


def test_block_schedule():
    for i in range(4):
        blocks = schedule(29, i)
        for slot in range(4):
            rows = [b for b in blocks if b["slot"] == slot]
            assert rows[0]["target"] != rows[1]["target"]
            assert rows[0]["center"] == rows[1]["center"]
            assert rows[0]["kind"] == rows[1]["kind"]


def test_metrics():
    data = build(31, 0, ["BG1"])
    metrics = describe(data["data"]["BG1"]["processed"], data["meta"]["sites"])
    assert 1 < metrics["rank"] <= 18.01 and 0 < metrics["occupancy"] < 1
    assert abs(metrics["bands"].sum() - 1) < 1e-12
    assert 0 < metrics["burst_ms"] and metrics["flat"] == metrics["nonfinite"] == 0
    assert metrics["reference"] < 1e-9
