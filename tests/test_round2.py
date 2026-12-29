from pathlib import Path

import numpy as np
import pytest
import yaml

from atrix.round2 import configured, scale
from atrix.simulate import configs, simulate
from atrix.study_data import from_pair
from atrix.study_metrics import analyze

ROOT = Path(__file__).resolve().parents[1]
ARMS = yaml.safe_load((ROOT / "configs/round2.yaml").read_text())["experiments"]


@pytest.fixture(scope="module")
def base():
    c = next(configs(ROOT / "configs/local.yaml"))
    c.update(seconds=4, source_hz=512, eeg_hz=512, seeg_hz=512, artifacts=[])
    c["events"] = [{**c["events"][0], "onset": i + 0.44} for i in range(4)]
    return c


@pytest.mark.parametrize("arm", ["location", "orientation", "spatial", "propagation", "combined"])
def test_ensemble(base, arm):
    config = {**base, "ensemble": ARMS[arm]}
    p = simulate(config)
    q = simulate(config)
    assert p.events == q.events
    np.testing.assert_array_equal(p.seeg.data, q.seeg.data)
    for key in ("eeg", "seeg"):
        truth = p.truth
        np.testing.assert_allclose(
            truth[key + "_clean_uv"], truth[key + "_gain_uv_per_nam"] @ truth["source_nam"]
        )
        np.testing.assert_array_equal(
            truth[key + "_noise_uv"], simulate(base).truth[key + "_noise_uv"]
        )
    for event in p.events:
        idx = event["source"]
        point = p.truth["source_xyz_mm"][idx]
        axis = p.truth["directions"][idx]
        assert np.linalg.norm(axis) == pytest.approx(1)
        assert np.linalg.norm(p.truth["contact_xyz_mm"] - point, axis=1).min() >= 5
        if event["region"] == 0:
            assert event["peak_sample"] == event["trial"] * 512 + 256
        if "location_mm" in ARMS[arm]:
            source = (base["sources"] + base["local_sources"])[event["region"]]
            assert np.linalg.norm((point - source["xyz_mm"]) / ARMS[arm]["location_mm"]) <= 1


def test_spatial_streams_are_independent(base):
    pairs = {
        k: simulate({**base, "ensemble": ARMS[k]}) for k in ("location", "orientation", "spatial")
    }
    np.testing.assert_array_equal(
        pairs["location"].truth["source_xyz_mm"], pairs["spatial"].truth["source_xyz_mm"]
    )
    np.testing.assert_array_equal(
        pairs["orientation"].truth["directions"], pairs["spatial"].truth["directions"]
    )
    assert not np.array_equal(pairs["location"].eeg.data, pairs["orientation"].eeg.data)


def test_scalar_gain_cannot_change_correlation_or_event_contrast(base):
    record = from_pair(simulate(base), "spikes", 1)
    scaled = scale(record, {"eeg": 2.0, "seeg": 1.4})
    a = analyze(record, True)[0]
    b = analyze(scaled, True)[0]
    for key in (
        "cross.abs_corr",
        "spike.scalp_contrast_db",
        "spike.width_ms",
        "spike.repeatability_db",
    ):
        assert a[key] == pytest.approx(b[key])
    assert b["eeg.rms_uv"] == pytest.approx(2 * a["eeg.rms_uv"])


def test_background_variant_preserves_event_projection(base):
    a = simulate(base)
    b = simulate(configured(base, ARMS["background"]))
    for key in ("eeg", "seeg"):
        np.testing.assert_array_equal(a.truth[key + "_event_uv"], b.truth[key + "_event_uv"])
        assert not np.array_equal(a.truth[key + "_noise_uv"], b.truth[key + "_noise_uv"])
        assert np.std(b.truth[key + "_noise_uv"]) == pytest.approx(
            np.std(a.truth[key + "_noise_uv"]), rel=0.08
        )


def test_paired_patch_controls(base):
    a = simulate(configured(base, ARMS["parallel_patch"]))
    b = simulate(configured(base, ARMS["folded_patch"]))
    np.testing.assert_array_equal(a.truth["source_xyz_mm"], b.truth["source_xyz_mm"])
    np.testing.assert_array_equal(a.truth["source_nam"], b.truth["source_nam"])
    for e in b.events:
        i, j = e["source"], e["partner"]
        assert np.linalg.norm(
            b.truth["source_xyz_mm"][i] - b.truth["source_xyz_mm"][j]
        ) == pytest.approx(8)
        dot = b.truth["directions"][i] @ b.truth["directions"][j]
        assert dot < -0.93
        np.testing.assert_array_equal(b.truth["event_nam"][i], b.truth["event_nam"][j])
    np.testing.assert_array_equal(a.truth["eeg_noise_uv"], b.truth["eeg_noise_uv"])
    assert not np.array_equal(a.eeg.data, b.eeg.data)


def test_mixed_patch_preserves_lead_events(base):
    mixed = simulate(configured(base, ARMS["mixed_patch"]))
    original = simulate(configured(base, ARMS["combined_background"]))
    assert 0 < sum("partner" in e for e in mixed.events) < len(mixed.events)
    for a, b in zip(mixed.events, original.events, strict=True):
        assert a["peak_sample"] == b["peak_sample"]
        assert a["region"] == b["region"]
        for k in ["source_xyz_mm", "directions", "event_nam"]:
            np.testing.assert_array_equal(
                mixed.truth[k][a["source"]], original.truth[k][b["source"]]
            )


def test_invalid_placement(base):
    with pytest.raises(ValueError, match="radii"):
        simulate({**base, "ensemble": {"location_mm": [-1, 0, 0]}})
