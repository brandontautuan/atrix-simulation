"""Packet-level switches. Each atom projects from one of eleven fixed dipoles."""

from dataclasses import dataclass

import numpy as np
from audit4 import ARMS, fingerprint
from scipy.signal.windows import tukey


@dataclass(frozen=True)
class Atom:
    center: float
    source: int
    start: int
    pulse: np.ndarray


def bank(bursts, hz, regional):
    atoms = []
    t = np.arange(32 * hz) / hz
    for item in bursts:
        if regional:
            j = item["trial"]
            center = j + item["center_s"]
            x = np.arange(hz) / hz - item["center_s"]
            pulse = item["amplitude_nam"] * np.cos(2 * np.pi * item["hz"] * x + item["phase"])
            pulse *= np.exp(-0.5 * (x / item["sigma_s"]) ** 2) * tukey(hz, 0.15)
            atoms.append(Atom(center, item["source"], j * hz, pulse))
        else:
            region, center, duration, freq, strength, angle = item
            ix = np.flatnonzero(abs(t - center) < duration / 2)
            pulse = (
                strength * np.sin(2 * np.pi * freq * (t[ix] - center) + angle) * np.hanning(len(ix))
            )
            atoms.append(Atom(center, region, int(ix[0]), pulse))
    return sorted(atoms, key=lambda x: x.center)


def quantiles(n, m):
    return ((2 * np.arange(n) + 1) * m) // (2 * n)


def shift(atoms, other, hz):
    out = []
    clipped = 0
    for a, i in zip(atoms, quantiles(len(atoms), len(other)), strict=True):
        target = other[i].center
        proposed = a.start + round((target - a.center) * hz)
        start = max(0, min(proposed, 32 * hz - len(a.pulse)))
        clipped += proposed != start
        out.append(Atom(a.center + (start - a.start) / hz, a.source, start, a.pulse))
    return out, clipped


def assemble(atoms, labels, hz):
    z = np.zeros((11, 32 * hz))
    active = np.zeros_like(z, dtype=np.int16)
    weights = []
    for a, j in zip(atoms, labels, strict=True):
        sl = slice(a.start, a.start + len(a.pulse))
        z[j, sl] += a.pulse
        active[j, sl] += a.pulse != 0
        weights.append(np.sum(a.pulse**2))
    e = np.sum(z * z)
    base = np.sum(weights)
    metrics = {
        "count": len(atoms),
        "atom_energy": base,
        "assembled_energy": e,
        "overlap_cross_term": e - base,
        "same_source_overlap_samples": np.sum(active > 1),
        "multi_source_samples": np.sum(np.sum(active > 0, axis=0) > 1),
        "peak_concurrent_sources": np.max(np.sum(active > 0, axis=0)),
        "source_concentration": np.max(np.sum(z * z, axis=1)) / e,
    }
    return z, metrics


def quartet(bg, reg, ref, regional, hz):
    """Yield native, common-energy and fixed-waveform arms, with independent switch hashes."""
    original, _ = assemble(bg, [a.source for a in bg], hz)
    replacement, _ = assemble(reg, [a.source for a in reg], hz)
    assert np.allclose(original, ref, rtol=0, atol=1e-12)
    assert np.array_equal(replacement, regional)
    energy = np.linalg.norm(ref)
    factor = energy / np.linalg.norm(regional)
    moved, clipped = shift(bg, reg, hz)
    for mode in ["native", "energy", "clock"]:
        for code in ARMS:
            timing, assignment = map(int, code)
            atoms = (bg, moved if mode == "clock" else reg)[timing]
            assignments = (bg, reg)[assignment]
            labels = np.array(
                [assignments[j].source for j in quantiles(len(atoms), len(assignments))]
            )
            z, metrics = assemble(atoms, labels, hz)
            if code == "00":
                z = ref
            if code == "11" and mode != "clock":
                z = regional
            scale = (factor if timing else 1.0) if mode == "native" else energy / np.linalg.norm(z)
            if code == "00":
                scale = 1.0
            if code == "11" and mode != "clock":
                scale = factor
            z = z * scale
            if mode != "native":
                assert np.isclose(np.linalg.norm(z), energy, rtol=1e-12)
            metrics.update(
                {
                    "scale": scale,
                    "energy": np.sum(z * z),
                    "clamped": clipped if mode == "clock" and timing else 0,
                    "timing_hash": fingerprint(
                        np.array([(a.center, a.start, len(a.pulse)) for a in atoms])
                    ),
                    "pulse_hash": fingerprint(np.concatenate([a.pulse for a in atoms])),
                    "assignment_hash": fingerprint(labels),
                    "source_hash": fingerprint(z),
                }
            )
            yield mode, code, z, metrics
