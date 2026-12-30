"""No patient sources or learned tests. Exercise metadata, numerical and lineage contracts."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from common import NAMES, REPORT, TOL, check
from components import BLOCK, Component, car, compose, crop, invariants, phase, process, window
from generator import generate


def test_reject_external_input(monkeypatch, tmp_path):
    x = Component(np.zeros((19, BLOCK)), "mock")
    e = replace(x, origin="event")

    def deny(*args, **kwargs):
        pytest.fail("Attempted file access")

    monkeypatch.setattr(Path, "open", deny)
    monkeypatch.setattr(np, "load", deny)
    for external in (
        tmp_path / "donor.edf",
        replace(x, origin="human"),
        replace(x, origin="unknown"),
    ):
        with pytest.raises(PermissionError):
            compose(external, e)
    with pytest.raises(PermissionError):
        compose(x, x)
    for wrong in [
        replace(x, units="V"),
        replace(x, names=NAMES[::-1]),
        replace(x, hz=200),
        replace(x, time0=10),
        replace(x, reference="ear"),
        replace(x, values=x.values[:18]),
        replace(x, values=np.full((19, BLOCK), np.nan)),
    ]:
        with pytest.raises(ValueError):
            compose(wrong, e)
    assert np.array_equal(compose(x, e), x.values)


def test_spectral_controls():
    rng = np.random.default_rng(32)
    x = car(rng.normal(size=(19, BLOCK)))
    for shared in (False, True):
        y = phase(x, rng, shared)
        e = invariants(x, y)
        assert np.isrealobj(y) and e["magnitude"] < TOL["fft_relative"]
        assert e["dc_nyquist"] < TOL["fft_relative"]
        assert (e["cross"] < TOL["fft_relative"]) == shared
        assert not np.allclose(x, y)


def test_clock_and_zero():
    rng = np.random.default_rng(3)
    for center in [750, 1250]:
        start = crop(rng, center, center - 45, center + 255)
        assert start <= center - 45 and start + 1000 >= center + 255
        x = car(rng.normal(size=(19, BLOCK)))
        y = compose(Component(x, "mock"), Component(np.zeros_like(x), "event"))
        assert np.array_equal(window(process(y), start), window(process(x), start))
        assert window(process(x), start).shape == (19, 400)


def test_replay():
    check()
    rows = json.loads((REPORT / "splits.json").read_text())
    assert len({r["id"] for r in rows}) == len({r["seed"] for r in rows}) == 24
    a, x = generate(rows[0], "regional")
    b, y = generate(rows[0], "regional")
    assert a["geometry_hash"] == b["geometry_hash"] and a["min_contact_distance_mm"] >= 5
    assert all(np.array_equal(x[k], y[k]) for k in x)
    for block in a["blocks"]:
        i = block["block"]
        for arm in "AC":
            full = x[f"{arm}_{i}"]
            ev = x[f"{arm}_event_{i}"]
            assert np.isfinite(full).all()
            assert abs(full.sum(0)).max() < TOL["reference_uv"]
            assert np.max(abs(full - ev - x[f"background_{i}"])) < TOL["component_uv"]
            assert bool(ev.any()) == block["target"]
        assert bool(x[f"depth_event_{i}"].any()) == block["target"]
        assert bool(x[f"latent_{i}"].any()) == block["target"]
        assert bool(x[f"regional_{i}"].any())
        assert bool(x[f"artifact_{i}"].any()) == (block["kind"] != "none")
        assert bool(x[f"sharp_{i}"].any()) == block["sharp"]
        assert abs(block["A"]["peak_uv"] - block["C"]["peak_uv"]) < TOL["peak_uv"]


def test_held_out_geometry():
    rows = json.loads((REPORT / "splits.json").read_text())
    groups = {s: set() for s in ["development", "validation", "test"]}
    for row in rows:
        groups[row["split"]].add(row["seed"])
    assert len(set.union(*groups.values())) == sum(map(len, groups.values()))
    assert list(map(len, groups.values())) == [12, 6, 6]
