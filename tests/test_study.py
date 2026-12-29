import hashlib
from pathlib import Path

import numpy as np
import pytest
import yaml

from atrix.nemar import verify
from atrix.study import protocol
from atrix.study_data import bipolar
from atrix.study_metrics import coupled, modality, spike_metrics
from atrix.study_report import average, compare

ROOT = Path(__file__).resolve().parents[1]


def test_manifest_checksums(tmp_path):
    data = b"sample"
    path = tmp_path / "sample"
    path.write_bytes(data)
    for kind, digest in [
        ("git", hashlib.sha1(b"blob 6\0" + data).hexdigest()),
        ("sha256", hashlib.sha256(data).hexdigest()),
    ]:
        entry = {"size": 6, "checksum": digest, "checksum_algorithm": kind}
        assert verify(path, entry)
        path.write_bytes(b"damaged")
        assert not verify(path, entry)
        path.write_bytes(data)


def test_patient_partition(tmp_path):
    plan = protocol(ROOT / "configs/validation.yaml")
    plan["koessler"]["evaluation"].append("07")
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(plan))
    with pytest.raises(ValueError, match="partition"):
        protocol(path)


def test_bipolar_never_bridges_gaps():
    x = np.arange(24).reshape(1, 6, 4)
    y, names = bipolar(x, ["A1", "A2", "A4", "B1", "B2", "C1"])
    assert names == ["A1-A2", "B1-B2"]
    np.testing.assert_array_equal(y, -4)


def test_covariance_spectra_and_lags():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(20, 3, 200))
    x -= x.mean(axis=-1, keepdims=True)
    metrics, profiles = {}, {}
    modality(x, "eeg", metrics, profiles)
    assert sum(
        metrics["eeg." + band] for band in ["delta", "theta", "alpha", "beta"]
    ) == pytest.approx(1)
    assert metrics["eeg.abs_cov_uv2"] == pytest.approx(
        np.abs(np.cov(x.transpose(1, 0, 2).reshape(3, -1), bias=True)[np.triu_indices(3, 1)]).mean()
    )
    coupled(np.roll(x, 4, axis=-1), x, metrics, profiles)
    assert metrics["cross.peak_lag_ms"] == 20
    coupled(x, x, metrics, profiles)
    assert metrics["cross.excess_over_shuffle"] > 0.25
    assert metrics["cross.abs_corr"] == pytest.approx(metrics["cross.peak_abs_corr"])


def test_spike_t0_not_largest_peak():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(12, 3, 200))
    x[:, 0, 98:103] = 100
    x[:, 1, 125] = 500
    x[:, 0, 100] += np.arange(12)
    metrics, profiles = {}, {}
    spike_metrics(x, x, metrics, profiles)
    assert metrics["spike.width_ms"] == 25
    assert metrics["spike.peak_uv"] == 105.5
    assert profiles["depth_eta"][100] == 1


def test_equal_patient_weight_and_real_reference():
    rows = [
        {"patient": s, "metrics": {"value": v}, "profiles": {}}
        for s, v in [("a", 1), ("a", 3), ("b", 4), ("c", 6)]
    ]
    human = average(rows)
    assert len(human) == 3
    synthetic = [{"patient": "v", "metrics": {"value": 8}}]
    result = compare(human, synthetic)["value"]
    assert result["real_pair_median"] == 2
    assert result["wasserstein"] == 4
    assert result["ratio"] == 2
