"""Crash recovery and deny-by-default manifest validation."""

import pytest
from base import CONFIG, P, partition, series
from corpus import accept, engine_hash, read_manifest, store


def test_incomplete_shards(tmp_path):
    a = 0
    path = tmp_path / "V000.json"
    path.with_suffix(".partial").write_text("{}")
    assert accept(path, a, "BG2") is None
    stub = {
        "anatomy": a,
        "split": partition(a),
        "config": CONFIG,
        "generator": engine_hash(),
        "background": "BG2",
        "parents": [
            {"id": series(a, p)} for p in range(P["lineage"]["parents_per_anatomy"]["development"])
        ],
    }
    val = store(path, stub)
    assert accept(path, a, "BG2") == val
    with pytest.raises(ValueError):
        accept(path, a, "BG1")
    path.write_text("{}")
    with pytest.raises(ValueError):
        accept(path, a, "BG2")
    assert store(path, stub) == val
    assert accept(path, a, "BG2") == val


def test_external_input(tmp_path):
    with pytest.raises(PermissionError):
        read_manifest(tmp_path / "private.json")
