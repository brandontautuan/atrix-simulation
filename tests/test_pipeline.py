import json
from dataclasses import replace
from pathlib import Path

import mne
import numpy as np
import pytest
from scipy.signal import resample_poly

from atrix.augment import augment
from atrix.cli import bundles
from atrix.export import export
from atrix.forward import gains
from atrix.recording import Pair, Signal, split_for
from atrix.simulate import configs, simulate
from atrix.validation import analyze, cross

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def sample():
    return simulate(next(configs(ROOT / "configs/sample.yaml")))


def test_forward_units_and_sign():
    scalp = np.array([[0.0, 0.0, 90.0], [90.0, 0.0, 0.0], [0.0, 90.0, 0.0]])
    depth = np.array([[10.0, 0.0, 0.0], [-10.0, 0.0, 0.0]])
    s, d = gains(
        ["a", "b", "c"],
        scalp,
        depth,
        np.array([[1.0, 0.0, 0.0]]),
        np.array([[1.0, 0.0, 0.0]]),
        [0.33, 1.0, 0.004, 0.33],
    )
    np.testing.assert_allclose(
        d[:, 0], np.array([1 / 0.009**2, -1 / 0.011**2]) * 1e-3 / (4 * np.pi * 0.33)
    )
    assert s[1, 0] > 0
    assert s[0, 0] == pytest.approx(s[2, 0])


def test_reproducible_and_synchronized(sample):
    other = simulate(sample.meta["config"])
    assert sample.events == other.events
    assert sample.events[1]["peak_sample"] - sample.events[0]["peak_sample"] == 18
    for name in ["eeg", "seeg"]:
        sig = getattr(sample, name)
        np.testing.assert_array_equal(sig.data, getattr(other, name).data)
        truth = sample.truth
        clean = truth[name + "_gain_uv_per_nam"] @ truth["source_nam"]
        np.testing.assert_allclose(
            resample_poly(clean, sig.hz, 1000, axis=1), truth[name + "_clean_uv"]
        )
        np.testing.assert_allclose(sig.data, truth[name + "_clean_uv"] + truth[name + "_noise_uv"])
        assert np.max(np.abs(sig.data.mean(axis=0))) < 1e-9
    assert sample.eeg.data.shape == (19, 800)
    assert sample.seeg.data.shape == (16, 4000)


def test_invalid_geometry_and_events(sample):
    cfg = sample.meta["config"]
    with pytest.raises(ValueError, match="5 mm"):
        simulate(
            {
                **cfg,
                "events": [],
                "sources": [{"xyz_mm": [-22, -15, -12], "direction": [1, 0, 0], "rms_nam": 1}],
            }
        )
    bad = {**cfg["events"][0], "onset": 3.99}
    with pytest.raises(ValueError, match="interval"):
        simulate({**cfg, "events": [bad]})


def test_brainvision_and_numpy(tmp_path, sample):
    target = tmp_path / "result"
    export([sample], target)
    path, pair = next(bundles(target))
    for name in ("eeg", "seeg"):
        kind = "ieeg" if name == "seeg" else "eeg"
        vhdr = next((target / "bids" / "sub-Demo" / kind).glob("*.vhdr"))
        raw = mne.io.read_raw_brainvision(vhdr, verbose=False)
        sig = getattr(pair, name)
        assert raw.ch_names == sig.names
        assert raw.info["sfreq"] == sig.hz
        np.testing.assert_allclose(raw.get_data() * 1e6, sig.data, rtol=2e-7, atol=1e-6)
        np.testing.assert_allclose(
            raw.annotations.onset, [e["onset"] for e in sample.events], atol=0.5 / sig.hz
        )
    assert pair.events == sample.events
    with pytest.raises(FileExistsError):
        export([sample], target)
    with (path / "signals.npz").open("ab") as f:
        f.write(b"corruption")
    with pytest.raises(ValueError, match="Manifest"):
        list(bundles(target))


def test_patient_lineage(tmp_path):
    rng = np.random.default_rng(2)
    for subject in ("01", "07", "12"):
        patient = "ds004752:" + subject
        meta = {"patient": patient, "kind": "original_real", "split": split_for(patient)}
        a = Signal(rng.normal(size=(2, 400)), 200, ["A", "B"], "average")
        b = Signal(rng.normal(size=(2, 2000)), 1000, ["C", "D"], "average")
        pair = Pair(a, b, [{"onset": 0, "duration": 2, "trial_type": "trial"}], meta)
        folder = tmp_path / subject
        pair.save(folder)
        if subject != "01":
            with pytest.raises(ValueError, match="training"):
                augment(folder, 2)
            continue
        aug = augment(folder, 2)
        assert aug.meta["patient"] == patient and aug.meta["split"] == "train"
        assert aug.events == pair.events and aug.meta["kind"] == "augmented_real"
        assert (
            aug.meta["parent_sha256"]
            == json.loads((folder / "metadata.json").read_text())["sha256"]
        )
        assert not np.array_equal(aug.seeg.data, b.data)
        np.testing.assert_array_equal(augment(folder, 2).eeg.data, aug.eeg.data)
        aug.save(tmp_path / "aug")
        with pytest.raises(ValueError, match="training"):
            augment(tmp_path / "aug", 2)
        with pytest.raises(ValueError, match="split"):
            replace(pair, meta={**meta, "split": "test"}).check()


def test_temporal_lag_and_metrics(sample):
    depth = np.random.default_rng(4).normal(size=(2, 3, 1600))
    result, _ = cross(np.roll(depth, 4, axis=-1), depth)
    assert result["peak_lag_ms"] == 20
    metrics, _ = analyze(sample)
    assert metrics["known_spikes"]["count"] == 2
    assert "clean_to_noise_db" in metrics["eeg"]
    assert 0 < metrics["eeg"]["alpha_fraction"] < 1


def test_named_reference_and_bipolar(sample):
    c = sample.meta["config"]
    head = c["head"]
    modified = simulate(
        {
            **c,
            "head": {
                **head,
                "eeg_reference": "Cz",
                "seeg_reference": "bipolar",
                "contacts_mm": {k: v for k, v in head["contacts_mm"].items() if k.startswith("L")},
            },
        }
    )
    assert "Cz" not in modified.eeg.names
    assert modified.seeg.names[0] == "L1-L2"
    assert modified.seeg.data.shape == (7, 4000)
    assert modified.truth["contact_xyz_mm"].shape == (8, 3)


def test_bundled_demo():
    _, pair = next(bundles(ROOT / "examples/paired"))
    assert pair.meta["kind"] == "synthetic"
    assert pair.truth["source_nam"].shape == (27, 4000)
