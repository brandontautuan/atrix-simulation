"""Synthetic fixtures, with no patient sources."""

import numpy as np
import pytest
from estimators import align_native, corr, mismatch_pairs, power, residual, trial_stats
from legacy import core
from shared import PLAN, check

from atrix.study_metrics import coupled, spike_metrics


def test_known_alignment_and_independence():
    rng = np.random.default_rng(50)
    x = rng.normal(size=(32, 3, 200))
    y = x[:, [2, 1, 0]] * np.array([2, -1, 4])[None, :, None]
    m = trial_stats(x, y)
    assert m["cross.abs_corr"] > 0.32 and m["cross.shifted"] < 0.05
    assert m["cross.residual_excess"] > 0.25
    independent = trial_stats(x, rng.normal(size=x.shape))
    assert independent["cross.abs_corr"] < 0.05 and abs(independent["cross.residual_excess"]) < 0.05
    assert np.isclose(corr(x, y), corr(x[:, ::-1], -y))
    assert np.isclose(corr(x, y), corr(x + 5, y * 12))


def test_cross_fit_and_shift():
    rng = np.random.default_rng(26)
    x = rng.normal(size=(32, 2, 200))
    expected = x.copy()
    expected[::2] -= x[1::2].mean(0)
    expected[1::2] -= x[::2].mean(0)
    assert np.array_equal(residual(x), expected)
    z = np.roll(x, -1, axis=0)
    assert np.isclose(trial_stats(x, z)["cross.shifted"], corr(x, x))
    check()
    c = core()
    for key, val in trial_stats(x, z).items():
        assert np.isclose(val, c.paired(x, z)[key], atol=1e-12)


def test_no_wrapping():
    x = np.zeros((3, 1, 2000))
    x[:, :, 0] = 2
    x[:, :, -1] = 4
    assert not np.any(align_native(x, np.array([500, 1000, 1500])))
    with pytest.raises(ValueError):
        align_native(x, np.array([249, 1000, 1500]))
    # A 15 ms lag in the second signal must appear at -15 ms in the locked convention.
    a = np.random.default_rng(12).normal(size=(32, 1, 200))
    b = np.zeros_like(a)
    b[:, :, 3:] = a[:, :, :-3]
    info = {}
    coupled(a, b, info, {})
    assert info["cross.peak_lag_ms"] == -15


def test_contrast_denominator():
    background = np.ones((32, 3, 200))
    event = np.zeros_like(background)
    event[:, :, 95:106] = 1
    full = event + background
    pieces, d = power(full, event, background)
    assert np.allclose(d, 10 * np.log10(4))
    assert np.all(pieces["pre_event"] == 0) and np.all(pieces["center_interference"] == 2)
    metrics = {}
    varied = full * np.linspace(1, 2, len(full))[:, None, None]
    varied[:, :, 125] += np.arange(len(full))[:, None] * 0.01
    spike_metrics(varied, varied, metrics, {})
    assert np.isclose(metrics["spike.scalp_contrast_db"], np.median(d))


def test_matching():
    groups = [(slot, slot % 2) for parent in range(12) for slot in range(4)]
    for seed in range(795, 807):
        pairs = mismatch_pairs(groups, seed)
        assert len(pairs) == 48
        assert all(groups[a] == groups[b] and a // 4 != b // 4 for a, b in pairs)
    assert len(PLAN["montages"]) == 4
