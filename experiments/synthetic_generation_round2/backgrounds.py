"""Deterministic source backgrounds and controlled sensor-domain surrogates."""

import numpy as np
from base import HZ, LIMIT, N, rng
from components import car, invariants, phase
from generator import background
from mass_grid import simulate

from atrix.simulate import colored

FAMILIES = [
    "BG0",
    "BG1",
    "BG2",
    "BG2-flat",
    "BG2-local",
    "BG2-noburst",
    "BG3i-0",
    "BG3c-0",
    "BG3i-2",
    "BG3c-2",
    "BG4",
]


def source_fields(a, p, head, blocks):
    h, sites, _, depth, xyz, _axes = head
    z = background(rng(a, p, 2), xyz, sites, depth, h)
    source, packets, noise, dnoise, params = z
    states = np.array([b["state"] for b in blocks])
    t = np.arange(8 * N) / HZ
    slow = np.zeros_like(source)
    weight = np.ones(len(t))
    for i, state in enumerate(states):
        section = slice(i * N, (i + 1) * N)
        level = (
            np.ones(N)
            if state == "sleep"
            else np.linspace(0, 1, N)
            if state == "transition"
            else np.zeros(N)
        )
        slow[0, section] = (
            25 * np.sin(2 * np.pi * 2 * t[section] + rng(a, p, 50, i).uniform(0, 2 * np.pi)) * level
        )
        weight[section] = 1 + 0.3 * level
    common = {"noise": noise, "depth_noise": dnoise}
    original = {"activity": source * weight + packets + slow, "parameters": params}
    return common, {"BG0": original, **dynamics(a, p, weight, slow, HZ)}


def dynamics(a, p, weight, slow, hz):
    t = np.arange(len(weight)) / hz
    r = rng(a, p, 100)
    exponent = r.uniform(1.2, 2.0)
    frequencies = r.uniform(6, 15, 35)
    levels = np.r_[np.full(11, 10.0), r.uniform(18, 36, 24)]
    theta = r.uniform(-np.pi, np.pi, 35)
    colored_sources = colored(rng(a, p, 101), (35, len(t)), hz, exponent)
    # Independent slow modulation and short correlation-time oscillations.
    carrier = np.sin(2 * np.pi * frequencies[:, None] * t + theta[:, None])
    phase_noise = colored(rng(a, p, 102), (35, len(t)), hz, 1.1)
    osc = np.sin(2 * np.pi * frequencies[:, None] * t + theta[:, None] + phase_noise * 0.85)
    amp = r.uniform(0.12, 0.45, (35, 1))
    slow_phase = r.uniform(-np.pi, np.pi, 35)
    drift = np.cos(2 * np.pi * r.uniform(0.6, 1.4, (35, 1)) * t + slow_phase[:, None])
    base = levels[:, None] * (colored_sources + amp * (0.25 * carrier + 0.75 * osc) + 0.14 * drift)
    details = {
        "exponent": exponent,
        "frequencies": frequencies,
        "levels": levels,
        "phase": theta,
        "amplitudes": amp,
        "slow_phase": slow_phase,
    }
    flat = base + slow
    local = colored(rng(a, p, 103), (4, len(t)), hz, 1.5)
    coupling = r.uniform(0.15, 0.5, (35, 1)) * levels[:, None] * local[np.arange(35) % 4]
    rate = r.uniform(0.08, 0.4, (35, 1))
    envelope = 1 + 0.55 * np.sin(2 * np.pi * rate * t + r.uniform(-np.pi, np.pi, (35, 1)))
    recurrent = np.zeros_like(base)
    bursts = []
    for region in range(11):
        for _ in range(r.integers(3, 12)):
            c = r.uniform(0.3, 31.7)
            duration = r.uniform(0.12, 0.75)
            f = r.uniform(8, 18)
            strength = r.uniform(20, 90)
            angle = r.uniform(-np.pi, np.pi)
            ix = np.flatnonzero(abs(t - c) < duration / 2)
            recurrent[region, ix] += (
                strength * np.sin(2 * np.pi * f * (t[ix] - c) + angle) * np.hanning(len(ix))
            )
            bursts.append([region, c, duration, f, strength, angle])
    details.update(bursts=bursts, rate=rate)
    dynamic = base * envelope * weight + slow
    return {
        "BG1": {"activity": flat, "parameters": details},
        "BG2": {"activity": dynamic + coupling + recurrent, "parameters": details},
        "BG2-flat": {"activity": flat + coupling + recurrent, "parameters": details},
        "BG2-local": {"activity": dynamic + recurrent, "parameters": details},
        "BG2-noburst": {"activity": dynamic + coupling, "parameters": details},
    }


def mass(a, p):
    # Predeclared central-gain 110 Hz grid point for morphology only.
    r = rng(a, p, 92)
    x = simulate(r.uniform(80, 140, (17000, 3)), 3.25, 2)[:, 1000:]
    assert np.isfinite(x).all() and np.max(abs(x)) < 100 and np.min(x.std(1)) > 1e-6
    return (x - x.mean(1, keepdims=True)) * 10


def project(a, p, head, lead, blocks, families):
    common, fields = source_fields(a, p, head, blocks)
    s, d = lead
    result = {}
    for name in families:
        if name.startswith("BG3"):
            continue
        if name == "BG4":
            x = mass(a, p)
            params = {"drive_hz": [80, 140], "scale": "arbitrary 10 nAm/mV", "gain_mv": 3.25}
        else:
            x = fields[name]["activity"]
            params = fields[name]["parameters"]
        scalp = car(s[:, : len(x)] @ x)
        depth = car(d[:, : len(x)] @ x) + common["depth_noise"]
        result[name] = {
            "scalp": scalp,
            "depth": depth,
            "source": x,
            "noise": common["noise"],
            "parameters": params,
            "depth_noise": common["depth_noise"],
        }
    for name in families:
        if not name.startswith("BG3"):
            continue
        ref = result["BG" + name[-1]]
        y = phase(ref["scalp"], rng(a, p, 84 if name[3] == "i" else 85), name[3] == "c")
        stats = invariants(ref["scalp"], y)
        assert max(stats["magnitude"], stats["dc_nyquist"]) < LIMIT["fft_relative"]
        if name[3] == "c":
            assert stats["cross"] < LIMIT["fft_relative"]
        result[name] = {
            "scalp": car(y),
            "noise": common["noise"],
            "parameters": stats,
            "depth": None,
            "source": None,
        }
    return result
