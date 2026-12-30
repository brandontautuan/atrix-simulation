"""Synthetic fixtures for packet isolation and source-energy control."""

import numpy as np
from audit4 import OUT, read, rows
from packets4 import Atom, assemble, quantiles, quartet, shift


def test_isolation():
    a = [Atom(i + 0.2, i, i * 10, np.arange(1, 5.0)) for i in range(3)]
    b = [Atom(i + 0.6, i + 4, i * 10 + 4, np.arange(1, 4.0)) for i in range(5)]
    x = assemble(a, [0, 1, 2], 10)[0]
    y = assemble(b, [4, 5, 6, 7, 8], 10)[0]
    output = {(m, k): (v, s) for m, k, v, s in quartet(a, b, x, y, 10)}
    for m in ["native", "energy", "clock"]:
        assert np.array_equal(output[m, "00"][0], x)
        assert output[m, "00"][1]["pulse_hash"] == output[m, "01"][1]["pulse_hash"]
        assert output[m, "10"][1]["timing_hash"] == output[m, "11"][1]["timing_hash"]
        if m != "native":
            for k in ["00", "01", "10", "11"]:
                assert np.isclose(np.linalg.norm(output[m, k][0]), np.linalg.norm(x))
    assert output["clock", "10"][1]["pulse_hash"] == output["clock", "00"][1]["pulse_hash"]
    assert (
        output["clock", "10"][1]["assignment_hash"] == output["clock", "00"][1]["assignment_hash"]
    )
    assert (
        output["clock", "11"][1]["assignment_hash"] == output["clock", "01"][1]["assignment_hash"]
    )
    assert np.array_equal(output["native", "11"][0], y * (np.linalg.norm(x) / np.linalg.norm(y)))
    assert np.array_equal(quantiles(3, 5), [0, 2, 4])


def test_clip_without_wrap():
    a = Atom(1.0, 0, 8, np.array([1.0, 2.0, 3.0, 4.0, 5.0]))
    b = Atom(31.99, 3, 319, np.array([1.0]))
    shifted, n = shift([a], [b], 10)
    assert n == 1 and shifted[0].start == 315
    z, _ = assemble(shifted, [0], 10)
    assert not z[:, :315].any() and np.array_equal(z[0, -5:], a.pulse)


def test_replay():
    old = read(OUT / "prior.json")
    assert old["scorecard_rows"] == 195 and len(old["parents"]) == 4
    assert np.isclose(old["medians"]["delta"], -1.7134988127275042)
    assert np.isclose(old["medians"]["difference_of_medians"], -1.2783778394540537)


def test_components():
    if not (OUT / "hashes.csv").exists():
        return
    data = rows(OUT / "hashes.csv")
    assert len(data) == 20 * 4 * 12
    assert all(r["scalp"] == r["diagnostic_scalp"] for r in data)
    assert len({(r["anatomy"], r["montage"], r["event_eeg"], r["event_depth"]) for r in data}) == 80
