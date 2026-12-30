"""Evidence integrity for the Round 4 release."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.permutations import draws
from audit4 import OUT, PRIOR, Y, read, rows, validate


def test_continuous_seed():
    rng = np.random.default_rng(713)
    for i in (0, 1, 2):
        for montage in draws(i):
            for epochs, channels in montage:
                assert np.array_equal(epochs, rng.choice(32, 32, replace=False))
                assert np.array_equal(channels, rng.choice(14, 14, replace=False))


def test_endpoint_scorecard():
    validate()
    old = read(PRIOR / "confirmation.json")["gates"]
    gates = read(OUT / "gates.json")
    for arm, baseline in [("native00", "BG2"), ("native11", "swap")]:
        for mode, g in gates[arm].items():
            assert g["pass"] == old[baseline][mode]["pass"]
            for k, m in g["metrics"].items():
                assert np.isclose(
                    m["estimate"], old[baseline][mode]["metrics"][k]["estimate"], atol=1e-7, rtol=0
                )
                assert m["pass"] == old[baseline][mode]["metrics"][k]["pass"]
    assert len(rows(OUT / "scorecard.csv")) == 3 * 4 * 3 * 17


def test_depth_control_and_energy():
    r = rows(OUT / "matched_anatomies.csv")
    groups = {(x["mode"], x["arm"], x["anatomy"]): x for x in r}
    assert len(groups) == 320
    for i in range(20):
        a = f"V{700 + i}"
        ref = groups["energy", "00", a]
        for arm in ["00", "10", "01", "11"]:
            for mode in ["energy", "clock"]:
                entry = groups[mode, arm, a]
                assert np.isclose(float(ref["energy"]), float(entry["energy"]), rtol=1e-12)
            sensor = groups["depth", arm, a]
            assert (
                abs(
                    float(sensor["depth.center_background"]) - float(ref["depth.center_background"])
                )
                < 1e-8
            )
            assert sensor["on.contrast"] == groups["energy", arm, a]["on.contrast"]
            assert (
                abs(float(sensor["off." + Y]) - float(groups["energy", arm, a]["off." + Y])) < 1e-12
            )


def test_projection_and_clustering():
    raw = rows(OUT / "matched_anatomies.csv")
    ref = {(r["mode"], r["arm"], r["anatomy"]): r for r in raw}
    for r in rows(OUT / "projection.csv"):
        target = ref[r["mode"], r["arm"], r["anatomy"]]["depth." + r["period"] + "_packet_selected"]
        assert np.isclose(float(target), float(r["total"]), rtol=1e-10, atol=1e-10)
        assert np.isclose(
            float(r["total"]),
            sum(float(r[k]) for k in ["independent", "alignment", "interference"]),
            atol=1e-9,
        )
    assert len(rows(OUT / "clusters.csv")) == 24 * 8
    data = rows(OUT / "clusters.csv")
    assert all(int(r["n"]) == 8 for r in data)
    common = {(r["parent"], r["mode"], r["arm"]): r for r in rows(OUT / "corpus_hashes.csv")}
    for r in rows(OUT / "cluster_hashes.csv"):
        key = r["parent"], r["mode"], r["arm"]
        if key in common:
            assert r == common[key]
