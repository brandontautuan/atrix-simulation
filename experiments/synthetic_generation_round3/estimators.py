"""Numerical audit of the locked contrast and pairing estimators."""

import numpy as np


def normalized(x):
    x = x - x.mean(-1, keepdims=True)
    return x / np.maximum(x.std(-1, keepdims=True), 1e-10)


def corr(a, b):
    x = normalized(a)
    y = normalized(b)
    if x.shape[0] != y.shape[0] or x.shape[2] != y.shape[2]:
        raise ValueError("Expected matched trial and sample axes")
    return np.mean(np.abs(np.einsum("ect,edt->cd", x, y, optimize=True) / (len(x) * x.shape[-1])))


def residual(x):
    out = np.empty_like(x)
    for parity in [0, 1]:
        out[parity::2] = x[parity::2] - x[1 - parity :: 2].mean(0)
    return out


def trial_stats(a, b):
    intact = corr(a, b)
    shifted = corr(a, np.roll(b, 1, axis=0))
    ar, br = residual(a), residual(b)
    r = [corr(ar[p::2], br[p::2]) for p in (0, 1)]
    s = [corr(ar[p::2], np.roll(br[p::2], 1, axis=0)) for p in (0, 1)]
    return {
        "cross.abs_corr": intact,
        "cross.shifted": shifted,
        "cross.excess_over_shuffle": intact - shifted,
        "cross.residual": np.mean(r),
        "cross.residual_shifted": np.mean(s),
        "cross.residual_excess": np.mean(r) - np.mean(s),
    }


def power(full, event, background, depth=False, index=None):
    if depth:
        index = np.argmax(abs(full[:, :, 100]), axis=1) if index is None else index
        rows = np.arange(len(full))
        full, event, background = [v[rows, index, None, :] for v in (full, event, background)]
    out = {}
    for label, sl in [("center", slice(95, 106)), ("pre", slice(20, 60))]:
        ev = event[:, :, sl]
        bg = background[:, :, sl]
        for k, z in [
            ("event", ev**2),
            ("background", bg**2),
            ("interference", 2 * ev * bg),
            ("total", full[:, :, sl] ** 2),
        ]:
            out[label + "_" + k] = np.mean(z, axis=(1, 2))
        assert np.allclose(
            sum(out[label + "_" + k] for k in ["event", "background", "interference"]),
            out[label + "_total"],
            atol=1e-8,
            rtol=1e-10,
        )
    ratio = 10 * np.log10(out["center_total"] / out["pre_total"])
    return out, ratio


def mismatch_pairs(groups, seed=795):
    # Exactly one trial per parent within state × strength and group.
    rng = np.random.default_rng(seed)
    keys = {}
    for i, k in enumerate(groups):
        keys.setdefault(k, []).append(i)
    pairs = []
    for group in keys.values():
        if len(group) < 2:
            continue
        perm = rng.permutation(group)
        pairs.extend(zip(perm, np.roll(perm, 1), strict=True))
    return np.asarray(pairs, dtype=int).reshape(-1, 2)


def null_stats(x, y, groups):
    # Diagnostic mismatch within a chosen population, unlike the locked one-trial shift.
    z = []
    for i in range(12):
        pairs = mismatch_pairs(groups, 795 + i)
        if len(pairs) < 2:
            continue
        a, b = pairs.T
        rx, ry = residual(x), residual(y)
        z.append([corr(x[a], y[a]), corr(x[a], y[b]), corr(rx[a], ry[a]), corr(rx[a], ry[b])])
    if not z:
        return {}
    aligned, null, ar, nr = np.mean(z, axis=0)
    return {
        "aligned": aligned,
        "null": null,
        "difference": aligned - null,
        "residual": ar,
        "residual_null": nr,
        "residual_difference": ar - nr,
        "trials": len(pairs),
        "mismatches": len(pairs) * 12,
    }


def align_native(x, markers):
    """Extract 1 s around a native marker without circular time wrap."""
    offsets = np.arange(-250, 250)
    if np.any(markers < 250) or np.any(markers + 250 > x.shape[-1]):
        raise ValueError("Incomplete support")
    return np.take_along_axis(x, markers[:, None, None] + offsets[None, None, :], axis=-1)
