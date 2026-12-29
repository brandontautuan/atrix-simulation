"""Regression tests for training isolation, signal identity and common source projection."""

import json
from copy import deepcopy

import numpy as np
import pytest
import run
import torch
from audit import REPORT, SCALP
from coupling import PATH, PLAN, SETTINGS, derangements, paired
from inputs import maintenance, pick, preprocess
from mechanisms import shafts, variant
from model import Decoder, fit, noise_control, train_ssl
from results import check_job, verify_lock

from atrix.round2 import configured
from atrix.study import study_configs
from atrix.study_data import bipolar


def test_fold_isolation_and_nested_budgets():
    verify_lock()
    for f in run.FOLDS:
        table, x, y, train, test = run.fold_info(f)
        assert not set(train) & set(test)
        assert sorted([*train, *test]) == list(range(len(x)))
        if f["split"] == "session":
            assert set(table.iloc[train].session).isdisjoint(table.iloc[test].session)
        key = [42, int(f["subject"][4:]), f["fold"]]
        small, medium = [run.subset(train, y, frac, key) for frac in (0.25, 0.5)]
        assert set(small) <= set(medium) <= set(train)
        assert set(y[small]) == {4, 6, 8}


def test_ssl_never_uses_test_windows():
    _, x, _, train, test = run.fold_info(run.FOLDS[0])
    states, _ = run.pretrain(x, train, 11, ["H1", "S2"])
    changed = x.copy()
    changed[test] *= 100
    second, _ = run.pretrain(changed, train, 11, ["H1", "S2"])
    for name in ["H1", "S2"]:
        for key in states[name]:
            assert torch.equal(states[name][key], second[name][key])
    with pytest.raises(TypeError):
        train_ssl(11, syn=run.SYN[:12], labels=np.zeros(12))
    with pytest.raises(ValueError):
        fit(11, x[:3], np.array([4, 6, 8]), x[:1])


def test_synthetic_holdouts_and_spectrum_control():
    meta = json.loads((REPORT / "synthetic_inputs.json").read_text())
    assert meta["labels"] is None
    assert len({r["config"]["seed"] for r in meta["records"]}) == 62
    for part in ("small", "large_only"):
        counts = [r["config"]["subject"] for r in meta["records"] if r["partition"] == part]
        assert len(set(counts)) == 5 and len(counts) % 5 == 0
    x = run.SYN[:12]
    sur = noise_control(x, 713)
    np.testing.assert_allclose(abs(np.fft.rfft(x)), abs(np.fft.rfft(sur)), rtol=1e-5, atol=1e-4)
    assert not np.array_equal(x, sur)


def test_channel_mapping_and_time_cut():
    x = np.random.default_rng(0).normal(size=(2, 6, 1600))
    assert np.array_equal(pick(x[:, ::-1], SCALP[::-1]), x)
    for names in [SCALP[:-1], SCALP[:-1] + [SCALP[0]], SCALP + ["T3"]]:
        with pytest.raises(ValueError):
            pick(x, names)
    y = maintenance(x, 200)
    changed = x.copy()
    changed[..., 1200:] = 1000.0
    np.testing.assert_array_equal(maintenance(changed, 200), y)
    np.testing.assert_allclose(y.mean(axis=2), 0, atol=1e-6)
    with pytest.raises(ValueError):
        preprocess(x[:, :5, :200], 200)
    with pytest.raises(ValueError):
        preprocess(np.zeros((1, 6, 200)), 200)
    z = np.arange(6.0).reshape(1, 6, 1)
    _, labels = bipolar(z, ["A1", "A2", "A4", "B1", "B2", "B4"])
    assert labels == ["A1-A2", "B1-B2"]


def test_scalp_only_and_determinism():
    x = run.HUMAN["sub-01"][:18]
    y = np.arange(18) % 3
    expected, loss = fit(33, x, y, x[:3])
    actual, second = fit(33, x, y, x[:3])
    np.testing.assert_array_equal(expected, actual)
    assert loss == second
    assert expected.shape == (3, 3)
    model = Decoder(11).eval()
    assert model(torch.from_numpy(x[:2])).shape == (2, 3)
    with pytest.raises(ValueError):
        model(torch.from_numpy(x[:2, :, :5]))
    with pytest.raises(TypeError):
        model(torch.from_numpy(x[:2]), seeg=None)


def test_generated_sources_are_identical_in_both_projections():
    c = configured(next(study_configs(PLAN, PATH, 41001, True)), SETTINGS["propagation"])
    c["seconds"] = 2
    c["events"] = c["events"][:2]
    c = shafts(c)
    a, b = variant(c, True), variant(deepcopy(c), True)
    for modality in ["eeg", "seeg"]:
        sig = getattr(a, modality)
        np.testing.assert_array_equal(sig.data, getattr(b, modality).data)
        np.testing.assert_allclose(
            sig.data,
            a.truth[modality + "_gain_uv_per_nam"] @ a.truth["source_nam"]
            + a.truth[modality + "_noise_uv"],
        )
    assert np.linalg.norm(a.truth["packets_nam"]) > 0
    assert len(a.seeg.names) == len(set(a.seeg.names))


def test_derangement_and_template_controls():
    assert all(np.all(p != np.arange(32)) for p in derangements(32, 99))
    x = np.random.default_rng(23).normal(size=(32, 2, 200))
    assert paired(x, x)["cross.residual_excess"] > 0.45
    template = np.tile(x[:1], (32, 1, 1))
    r = paired(template, template)
    assert abs(r["cross.excess_over_shuffle"]) < 1e-10
    assert abs(r["cross.residual_excess"]) < 1e-10


def test_prediction_manifest_rejects_overlap(tmp_path, monkeypatch):
    path = min((run.CACHE / "primary").glob("*.json"), default=None)
    if path is None:
        monkeypatch.setattr(run, "CACHE", tmp_path)
        job = next(run.jobs("primary"))
        path = tmp_path / "primary" / run.run_job(job)
    data = json.loads(path.read_text())
    folds = {(f["subject"], f["split"], f["fold"]): f for f in run.FOLDS}
    check_job("primary", path, data, folds)
    row = data["rows"][0]
    f = folds[row["subject"], "original", row["fold"]]
    data["curves"][0]["ssl_train_indices"].append(f["test"][0])
    with pytest.raises(AssertionError):
        check_job("primary", path, data, folds)
