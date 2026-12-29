from pathlib import Path

import numpy as np
import pytest
import yaml

from atrix.simulate import configs, simulate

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


def test_invalid_placement(base):
    with pytest.raises(ValueError, match="radii"):
        simulate({**base, "ensemble": {"location_mm": [-1, 0, 0]}})
