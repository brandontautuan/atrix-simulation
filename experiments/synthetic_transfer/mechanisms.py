"""Paired development ablations. Reuse MNE and the original depth operator, not recorded targets."""

import sys
from copy import deepcopy

import numpy as np
from audit import ROOT
from scipy.signal.windows import tukey

sys.path.insert(0, str(ROOT / "src"))
from atrix.ensemble import orient
from atrix.forward import gains, reference
from atrix.simulate import simulate


def shafts(config):
    # Shaft trajectories are constant across repeats of an anatomy. Preserve contact order.
    c = deepcopy(config)
    rng = np.random.default_rng([int(c["subject"][1:]), 107])
    h = c["head"]
    contacts = {}
    for k in range(rng.integers(2, 5)):
        sign = -1 if k % 2 == 0 else 1
        # Anterior temporal trajectories with additional superior/posterior coverage.
        base = np.array([sign * 20.0, -15.0 if k < 2 else 8.0, -12.0 if k < 2 else 12.0])
        vector = np.array([sign, *rng.uniform(-0.16, 0.16, 2)])
        vector /= np.linalg.norm(vector)
        spacing = rng.uniform(4.0, 6.0)
        for i in range(rng.integers(8, 10)):
            contacts[f"{'LRAB'[k]}{i + 1}"] = (base + vector * i * spacing).tolist()
    h["contacts_mm"] = contacts
    # Avoid sub-5 mm contacts, including local background dipoles.
    for item in c["sources"] + c["local_sources"]:
        point = np.array(item["xyz_mm"], float)
        if np.linalg.norm(np.array(list(contacts.values())) - point, axis=1).min() < 6.5:
            point[1] += 8 if point[1] > -15 else -8
            item["xyz_mm"] = point.tolist()
    return c


def event_latents(pair, regional):
    """One neural pulse per recruited source. Paired electrodes see the same instance."""
    t = pair.truth
    c = pair.meta["config"]
    hz = c["source_hz"]
    event = np.zeros_like(t["event_nam"])
    axes = t["directions"].copy()
    rows = []
    for orig in pair.events:
        e = deepcopy(orig)
        i = e["source"]
        trial = e["trial"]
        rng = np.random.default_rng([c["seed"], trial, e["region"], 603])
        # Width is Gaussian sigma. A variable slow tail follows the sharp component.
        width = rng.uniform(0.007, 0.019)
        tail = rng.uniform(0.15, 0.55)
        delay = rng.uniform(0.045, 0.105)
        amp = e["amplitude_nam"] * rng.lognormal(-0.06, 0.35)
        # A regional patch may change the net dipole's direction and polarity.
        axis = orient(axes[i], 55, rng) * rng.choice([-1, 1])
        axes[i] = axis
        center = e["peak_sample"]
        left = max(trial * hz, center - round(hz * 0.09))
        right = min((trial + 1) * hz, center + round(hz * 0.3))
        x = (np.arange(left, right) - center) / hz
        pulse = np.exp(-0.5 * (x / width) ** 2) - tail * np.exp(-0.5 * ((x - delay) / 0.036) ** 2)
        pulse *= tukey(len(x), 0.15)
        event[i, left:right] = amp * pulse / pulse.max()
        if "partner" in e:
            j = e["partner"]
            # Keep cancellation with the same trial drive on the opposite bank.
            axes[j] = orient(-axis, 20, rng)
            event[j] = event[i]
        e.update(
            onset=left / hz,
            duration=(right - left) / hz,
            amplitude_nam=float(amp),
            width_sigma_s=float(width),
            slow_delay_s=float(delay),
            slow_fraction=float(tail),
        )
        rows.append(e)
    extra = np.zeros_like(event)
    bursts = []
    if regional:
        # Focal packets of 9–18 Hz activity with random phase, envelope and region.
        # The independent ongoing background and instrument error are retained.
        for trial in range(c["seconds"]):
            rng = np.random.default_rng([c["seed"], trial, 701])
            x = np.arange(hz) / hz
            for i in rng.choice(11, rng.integers(2, 6), replace=False):
                carrier = rng.uniform(9.0, 18.0)
                phase = rng.uniform(-np.pi, np.pi)
                center = rng.uniform(0.20, 0.80)
                sigma = rng.uniform(0.09, 0.20)
                size = rng.uniform(35.0, 100.0)
                burst = size * np.cos(2 * np.pi * carrier * (x - center) + phase)
                burst *= np.exp(-0.5 * ((x - center) / sigma) ** 2) * tukey(hz, 0.15)
                extra[i, trial * hz : (trial + 1) * hz] = burst
                bursts.append(
                    {
                        "trial": trial,
                        "source": int(i),
                        "hz": carrier,
                        "phase": phase,
                        "center_s": center,
                        "sigma_s": sigma,
                        "amplitude_nam": size,
                    }
                )
    return event, extra, axes, rows, bursts


def variant(config, regional=False):
    pair = simulate(config)
    t = pair.truth
    event, extra, axes, events, bursts = event_latents(pair, regional)
    t.update(event_nam=event, directions=axes, packets_nam=extra)
    t["background_nam"] += extra
    t["source_nam"] = t["background_nam"] + event
    pair.meta["packets"] = bursts
    pair.meta["mechanism"] = "regional" if regional else "variable_pulse"
    pair.events = sorted(events, key=lambda e: e["onset"])
    scalp, depth = gains(
        pair.eeg.names,
        t["scalp_xyz_mm"],
        t["contact_xyz_mm"],
        t["source_xyz_mm"],
        axes,
        config["head"]["conductivity_s_m"],
    )
    for name, gain in [("eeg", scalp), ("seeg", depth)]:
        sig = getattr(pair, name)
        assert sig.hz == config["source_hz"] and sig.reference == "average"
        lead = reference(gain, sig.names, sig.reference)
        t[name + "_gain_uv_per_nam"] = lead
        t[name + "_event_uv"] = lead @ event
        t[name + "_clean_uv"] = lead @ t["source_nam"]
        sig.data = t[name + "_clean_uv"] + t[name + "_noise_uv"]
    pair.check()
    return pair
