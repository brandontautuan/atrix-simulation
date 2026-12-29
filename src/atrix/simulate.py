"""Shared latent time base, source-domain events and sensor-domain interference."""

import itertools
from copy import deepcopy
from pathlib import Path

import numpy as np
import yaml
from scipy import signal

from .ensemble import expand
from .forward import gains, geometry, reference
from .recording import Pair, Signal, identifier, split_for


def configs(path: Path):
    config = yaml.safe_load(path.read_text())
    if "base" not in config:
        yield config
        return
    base = yaml.safe_load((path.parent / config["base"]).read_text())
    seen = set()
    for subject in config["subjects"]:
        c = deepcopy(base)
        c.update(subject)
        if c["subject"] in seen:
            raise ValueError("Duplicate synthetic patient")
        seen.add(c["subject"])
        if "focus_mm" in c:
            c["sources"][0]["xyz_mm"] = c.pop("focus_mm")
        if "skull_s_m" in c:
            c["head"]["conductivity_s_m"][2] = c.pop("skull_s_m")
        yield c


def standardize(x):
    x = x - x.mean(axis=-1, keepdims=True)
    return x / x.std(axis=-1, keepdims=True)


def colored(rng, shape, hz, exponent):
    f = np.fft.rfftfreq(shape[-1], 1 / hz)
    spectrum = np.fft.rfft(rng.standard_normal(shape))
    spectrum *= np.maximum(f, 0.5) ** (-exponent / 2)
    spectrum[..., f < 0.5] = 0
    return standardize(np.fft.irfft(spectrum, n=shape[-1]))


def project(gain, activity, backend):
    if backend == "cpu":
        return gain @ activity
    if backend == "gpu":
        import cupy as cp

        return cp.asnumpy(cp.asarray(gain) @ cp.asarray(activity))
    raise ValueError("Unknown backend")


def event_slice(event, hz, n):
    start = round(event["onset"] * hz)
    length = round(event["duration"] * hz)
    if start < 0 or length < 4 or start + length > n:
        raise ValueError("Invalid event interval")
    return slice(start, start + length)


def neural(c, rng, n, hz, depth):
    bg = c["background"]
    sources = c["sources"] + c.get("local_sources", [])
    count = bg["count"]
    if count < 1 or not sources or min(bg["rms_nam"], bg["exponent"]) < 0:
        raise ValueError("Invalid background")
    radial = rng.normal(size=(count, 3))
    radial /= np.linalg.norm(radial, axis=1, keepdims=True)
    for attempt in range(100):
        distances = np.linalg.norm(radial[:, None, :] * bg["radius_mm"] - depth[None, :, :], axis=2)
        close = distances.min(axis=1) < 5
        if not close.any():
            break
        replacement = rng.normal(size=(close.sum(), 3))
        radial[close] = replacement / np.linalg.norm(replacement, axis=1, keepdims=True)
    else:
        raise ValueError("Cannot place background sources")
    xyz = np.vstack([[s["xyz_mm"] for s in sources], radial * bg["radius_mm"]])
    axes = np.vstack([[s["direction"] for s in sources], radial])
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    if not np.isfinite(axes).all():
        raise ValueError("Invalid orientation")
    rms = np.array([s["rms_nam"] for s in sources] + [bg["rms_nam"]] * count)
    if np.any(rms < 0):
        raise ValueError("Negative RMS")
    activity = colored(rng, (len(xyz), n), hz, bg["exponent"])
    alpha = bg["alpha_hz"]
    if not 1 < alpha < hz / 2 - 1 or not all(
        0 <= bg[k] <= 1 for k in ("alpha_fraction", "shared_fraction")
    ):
        raise ValueError("Invalid oscillatory settings")
    band = signal.butter(3, [alpha - 1, alpha + 1], fs=hz, btype="bandpass", output="sos")
    oscillations = signal.sosfiltfilt(band, rng.normal(size=(count, n)))
    activity[-count:] += (
        standardize(oscillations) * bg["alpha_fraction"] * np.maximum(0, -radial[:, 1, None])
    )
    activity += bg["shared_fraction"] * colored(rng, (1, n), hz, bg["exponent"])
    background = standardize(activity) * rms[:, None]
    if c.get("spike_width_fraction", 0.045) <= 0:
        raise ValueError("Spike width must be positive")
    schedule = c["events"]
    projects = []
    if c.get("ensemble") and schedule:
        schedule, projects = expand(c, depth)
        # Event-only sources have no persistent background. Existing sources and
        # sensor RNG state remain identical across paired experiments.
        count = len(sources)
        xyz = np.vstack([xyz[:count], [s[0] for s in projects], xyz[count:]])
        axes = np.vstack([axes[:count], [s[1] for s in projects], axes[count:]])
        axes /= np.linalg.norm(axes, axis=1, keepdims=True)
        background = np.insert(background, [count] * len(projects), 0, axis=0)
    transient = np.zeros_like(background)
    events = []
    for event in schedule:
        path = event["path"]
        if not path or event["delay_ms"] < 0 or not 0 <= event["attenuation"] <= 1:
            raise ValueError("Invalid propagation")
        for i, index in enumerate(path):
            if not 0 <= index < len(sources) + len(projects):
                raise ValueError("Invalid source index")
            onset = event["onset"] + i * event["delay_ms"] / 1000
            interval = event_slice({**event, "onset": onset}, hz, n)
            u = np.arange(interval.stop - interval.start) / (interval.stop - interval.start)
            if event["kind"] == "spike":
                pulse = np.exp(
                    -0.5 * ((u - 0.2) / c.get("spike_width_fraction", 0.045)) ** 2
                ) - 0.35 * np.exp(-0.5 * ((u - 0.55) / 0.16) ** 2)
            elif event["kind"] == "burst":
                pulse = np.sin(2 * np.pi * event["frequency_hz"] * u * event["duration"])
            else:
                raise ValueError("Unknown neural event")
            pulse *= signal.windows.tukey(len(u), 0.2)
            if i == 0 and "primary_peak_sample" in event:
                start = event["primary_peak_sample"] - int(np.argmax(np.abs(pulse)))
                interval = event_slice({**event, "onset": start / hz}, hz, n)
            amplitude = event["amplitude_nam"] * event["attenuation"] ** i
            transient[index, interval] += amplitude * pulse / np.max(np.abs(pulse))
            partner = event.get("partners", {}).get(index)
            if partner is not None:
                transient[partner, interval] = transient[index, interval]
            events.append(
                {
                    "onset": interval.start / hz,
                    "duration": len(u) / hz,
                    "trial_type": event["kind"],
                    "source": index,
                    **(
                        {
                            "region": projects[index - len(sources)][2],
                            "trial": projects[index - len(sources)][3],
                        }
                        if projects
                        else {}
                    ),
                    **({"partner": partner} if partner is not None else {}),
                    "amplitude_nam": amplitude,
                    "peak_sample": interval.start + int(np.argmax(np.abs(pulse))),
                }
            )
    return xyz, axes, background, transient, events


def artifacts(c, rng, scalp, n, hz, events):
    x = np.zeros((len(scalp), n))
    for event in c["artifacts"]:
        interval = event_slice(event, hz, n)
        size = interval.stop - interval.start
        kind = event["kind"]
        if kind == "blink":
            weights = np.maximum(0, scalp[:, 1] / c["head"]["radius_mm"])
            pulse = np.hanning(size)
        elif kind == "movement":
            weights = rng.normal(size=len(scalp))
            pulse = np.sin(np.linspace(0, 2 * np.pi, size)) * np.hanning(size)
        elif kind == "muscle":
            weights = np.abs(scalp[:, 0]) / c["head"]["radius_mm"]
            band = signal.butter(3, [25, 80], fs=hz, btype="bandpass", output="sos")
            pulse = signal.sosfilt(band, rng.normal(size=size)) * np.hanning(size)
        else:
            raise ValueError("Unknown artifact")
        x[:, interval] += event["amplitude_uv"] * weights[:, None] * pulse / np.max(np.abs(pulse))
        events.append({"onset": interval.start / hz, "duration": size / hz, "trial_type": kind})
    return x


def simulate(c, backend="cpu"):
    subject = identifier(c["subject"])
    patient = "synthetic:" + subject
    hz = c["source_hz"]
    n = round(hz * c["seconds"])
    if n < 2 * hz or not all(
        isinstance(rate, int) and 100 <= rate <= hz and n * rate % hz == 0
        for rate in (hz, c["eeg_hz"], c["seeg_hz"])
    ):
        raise ValueError("Require integer rates and whole sample counts over >=2 seconds")
    rng = np.random.default_rng(c["seed"])
    head = c["head"]
    eeg_names, scalp, depth_names, depth = geometry(head, rng)
    xyz, axes, bg, spikes, events = neural(c, rng, n, hz, depth)
    scalp_gain, depth_gain = gains(eeg_names, scalp, depth, xyz, axes, head["conductivity_s_m"])
    truth = {
        "source_nam": bg + spikes,
        "background_nam": bg,
        "event_nam": spikes,
        "source_xyz_mm": xyz,
        "directions": axes,
        "contact_xyz_mm": depth,
        "scalp_xyz_mm": scalp,
    }
    noise = c["noise"]
    line = noise["line_hz"]
    if not 0 < line < hz / 2 or min(noise["eeg_uv"], noise["seeg_uv"], noise["line_uv"]) < 0:
        raise ValueError("Invalid noise settings")
    interference = np.sin(2 * np.pi * line * np.arange(n) / hz) * noise["line_uv"]
    signals = []
    for key, names, positions, gain in [
        ("eeg", eeg_names, scalp, scalp_gain),
        ("seeg", depth_names, depth, depth_gain),
    ]:
        rate = c[key + "_hz"]
        ref = head[key + "_reference"]
        if ref == "bipolar" and key != "seeg":
            raise ValueError("Bipolar mode requires ordered depth contacts")
        if ref == "bipolar" and len({name.rstrip("0123456789") for name in names}) != 1:
            raise ValueError("Use a single ordered shaft for bipolar mode")
        artifact = artifacts(c, rng, scalp, n, hz, events) if key == "eeg" else 0
        measurement = rng.normal(size=(len(names), n))
        fraction = noise.get("color_fraction", 0)
        if not 0 <= fraction <= 1:
            raise ValueError("Noise color fraction must be in [0, 1]")
        if fraction:
            noise_rng = np.random.default_rng([c["seed"], len(names), 902])
            measurement = np.sqrt(1 - fraction) * measurement + np.sqrt(fraction) * colored(
                noise_rng, measurement.shape, hz, 1
            )
        error = (
            measurement * noise[key + "_uv"]
            + rng.normal(size=(len(names), 1)) * interference
            + artifact
        )

        def sample(x, rate=rate):
            return signal.resample_poly(x, rate, hz, axis=-1)

        lead = reference(gain, names, ref)
        truth[key + "_gain_uv_per_nam"] = lead
        truth[key + "_clean_uv"] = sample(project(lead, bg + spikes, backend))
        truth[key + "_event_uv"] = sample(project(lead, spikes, backend))
        truth[key + "_noise_uv"] = sample(reference(error, names, ref))
        data = truth[key + "_clean_uv"] + truth[key + "_noise_uv"]
        if ref == "bipolar":
            positions = (positions[1:] + positions[:-1]) / 2
            names = [a + "-" + b for a, b in itertools.pairwise(names)]
        elif ref != "average":
            index = names.index(ref)
            positions = np.delete(positions, index, axis=0)
            names = [name for name in names if name != ref]
        signals.append(Signal(data, rate, names, ref, positions.tolist(), "sphere-RAS"))
    meta = {
        "patient": patient,
        "kind": "synthetic",
        "split": split_for(patient),
        "config": c,
        "backend": backend,
        "seed": c["seed"],
        "source_hz": hz,
        "model": "MNE four-shell + local dipole",
    }
    if not events:
        events.append({"onset": 0.0, "duration": n / hz, "trial_type": "background"})
    pair = Pair(*signals, sorted(events, key=lambda e: e["onset"]), meta, truth)
    pair.check()
    return pair
