"""Block-aware, paired synthetic recording and matched scalp controls."""

import json
import resource
import time
from collections import Counter
from copy import deepcopy

import numpy as np
from common import HERE, NAMES, PLAN, REPORT, RUN, TOL, check, digest, sha, write
from components import (
    BLOCK,
    HZ,
    Component,
    car,
    compose,
    crop,
    invariants,
    phase,
    process,
    support,
    window,
)
from mass import pilot
from scipy import signal
from scipy.spatial.distance import cdist
from smoke import BASE, anatomy, unit

from atrix.ensemble import offset, orient, patch_partner
from atrix.forward import gains, geometry
from atrix.simulate import artifacts, colored

CFG = PLAN["pilot"]


def make_head(rng, errors):
    for _ in range(256):
        h = deepcopy(BASE["head"])
        h["scalp"] = list(NAMES)
        r = rng.uniform(84, 98)
        h["radius_mm"] = r
        h["conductivity_s_m"][2] = np.exp(rng.uniform(np.log(0.004), np.log(0.012)))
        shafts = {}
        for k in range(rng.integers(2, 5)):
            direction = unit(rng)
            mid = direction * r * rng.uniform(0.25, 0.53)
            axis = orient(direction, 35, rng)
            n = rng.integers(8, 10)
            step = rng.uniform(4, 6)
            for i in range(n):
                shafts[f"{'LRAB'[k]}{i + 1}"] = (mid + axis * step * (i - (n - 1) / 2)).tolist()
        h["contacts_mm"] = shafts
        contacts = np.array(list(shafts.values()))
        if np.max(np.linalg.norm(contacts, axis=1)) >= r * 0.88:
            errors["shaft_shell"] += 1
            continue
        focus, axis = anatomy(rng, contacts, r, errors)
        if cdist(focus[None], contacts).min() > 20:
            errors["focus_reach"] += 1
            continue
        names, sites, depth_names, depth = geometry(h, rng)
        if cdist(focus[None], depth).min() < 5 or cdist(focus[None], depth).min() > 20:
            errors["jitter"] += 1
            continue
        assert tuple(names) == NAMES
        sources = [focus]
        for _ in range(10):
            center = depth[rng.integers(len(depth))]
            sources.append(offset(center, np.full(3, 16.0), depth, r, rng))
        for _ in range(24):
            for _ in range(256):
                point = unit(rng) * r * rng.uniform(0.66, 0.82)
                if cdist(point[None], depth).min() >= 5:
                    sources.append(point)
                    break
                errors["distributed_contact"] += 1
            else:
                raise ValueError("Invalid background geometry")
        xyz = np.array(sources)
        axes = np.array([axis, *[unit(rng) for _ in range(10)], *xyz[11:]])
        axes /= np.linalg.norm(axes, axis=1, keepdims=True)
        assert cdist(xyz, depth).min() >= 5
        return h, sites, depth_names, depth, xyz, axes
    raise ValueError("Geometry budget exceeded")


def background(rng, xyz, scalp, depth, h):
    n = 8 * BLOCK
    exponent = rng.uniform(1.2, 2.0)
    alpha = rng.uniform(8, 12)
    alpha_fraction = rng.uniform(0.12, 0.4)
    amp = rng.uniform(18, 36)
    shared = rng.uniform(0.03, 0.15)
    activity = colored(rng, (len(xyz), n), HZ, exponent)
    activity += shared * colored(rng, (1, n), HZ, exponent)
    band = signal.butter(3, [alpha - 1, alpha + 1], fs=HZ, btype="bandpass", output="sos")
    oscillation = signal.sosfiltfilt(band, rng.normal(size=(24, n)))
    activity[11:] += alpha_fraction * oscillation / oscillation.std(axis=-1, keepdims=True)
    activity *= np.r_[np.full(11, 10.0), np.full(24, amp)][:, None]
    packets = np.zeros_like(activity)
    params = []
    for second in range(32):
        sec = slice(second * HZ, (second + 1) * HZ)
        for j in rng.choice(11, rng.integers(2, 6), replace=False):
            freq = rng.uniform(9, 18)
            theta = rng.uniform(-np.pi, np.pi)
            center = rng.uniform(0.2, 0.8)
            sigma = rng.uniform(0.09, 0.2)
            size = rng.uniform(35, 100)
            t = np.arange(HZ) / HZ - center
            packets[j, sec] = (
                size
                * np.cos(2 * np.pi * freq * t + theta)
                * np.exp(-0.5 * (t / sigma) ** 2)
                * signal.windows.tukey(HZ, 0.15)
            )
            params.append([second, j, freq, theta, center, sigma, size])
    error = car(rng.normal(size=(19, n)) * 1.5)
    error_depth = car(rng.normal(size=(len(depth), n)) * 2)
    return (
        activity,
        packets,
        error,
        error_depth,
        {
            "exponent": exponent,
            "alpha_hz": alpha,
            "alpha_fraction": alpha_fraction,
            "amplitude_nam": amp,
            "shared": shared,
            "packets": params,
        },
    )


def event(rng, center, xyz, axes, depth, r, variant):
    count = rng.integers(0, 4)
    regions = [0, *rng.choice(np.arange(1, 11), count, replace=False)]
    delta = rng.uniform(6, 35)
    attenuation = rng.uniform(0.4, 0.85)
    positions, directions, activities, details = [], [], [], []
    spec = PLAN["visibility"]["new"].get(variant)
    for step, j in enumerate(regions):
        sigma = rng.uniform(0.007, 0.019)
        tail = rng.uniform(0.15, 0.55)
        delay = rng.uniform(0.045, 0.105)
        amp = 180 * attenuation**step * rng.lognormal(-0.06, 0.35)
        axis = orient(axes[j], 55, rng) * rng.choice([-1, 1])
        peak = center + round(step * delta * HZ / 1000)
        pulse = support(peak, sigma, tail, delay, amp)
        positions.append(xyz[j])
        directions.append(axis)
        activities.append(pulse)
        entry = {
            "region": j,
            "sigma_s": sigma,
            "slow_fraction": tail,
            "slow_delay_s": delay,
            "amplitude_nam": amp,
            "peak_sample": peak,
            "onset": peak - 45,
            "stop": peak + 150,
        }
        if spec and rng.random() < spec["active_fraction"]:
            other, normal = patch_partner(
                xyz[j],
                axis,
                depth,
                r,
                {"spacing_mm": 8, "normals": "opposed", "normal_jitter_deg": 20},
                rng,
            )
            positions.append(other)
            directions.append(normal)
            activities.append(pulse * spec["moment_ratio"])
            entry["partner"] = True
        details.append(entry)
    return np.array(positions), np.array(directions), np.array(activities), details


def analytic(rng, sites, center):
    focus = unit(rng)
    spread = rng.uniform(0.28, 1.2)
    distance = np.arccos(np.clip(sites @ focus / np.linalg.norm(sites, axis=1), -1, 1))
    weights = np.exp(-0.5 * (distance / spread) ** 2)
    sigma = rng.uniform(0.007, 0.019)
    tail = rng.uniform(0.15, 0.55)
    delay = rng.uniform(0.045, 0.105)
    polarity = rng.choice([-1, 1])
    wave = support(center, sigma, tail, delay, polarity)
    return car(weights[:, None] * wave), {
        "focus": focus,
        "spread_rad": spread,
        "sigma_s": sigma,
        "slow_fraction": tail,
        "slow_delay_s": delay,
        "polarity": polarity,
    }


def schedule(rng):
    # Matched strata are randomly assigned to the eight independent blocks.
    out = []
    for slot, kind in enumerate(rng.permutation(["none", "blink", "muscle", "movement"])):
        state = "awake" if slot < 2 else "sleep"
        sharp = slot % 2 == 0
        center = int(rng.integers(750, 1251))
        severity = rng.uniform(0.5, 1.5)
        for positive in (True, False):
            out.append(
                {
                    "slot": slot,
                    "kind": kind,
                    "state": state,
                    "sharp": sharp,
                    "target": positive,
                    "center": center,
                    "severity": severity,
                }
            )
    rng.shuffle(out)
    return out


def nuisance(rng, sites, block, head):
    kind = block["kind"]
    amp = {"blink": 65, "movement": 40, "muscle": 25, "none": 0}[kind] * block["severity"]
    params = (
        []
        if not amp
        else [
            {
                "kind": kind,
                "onset": block["center"] / HZ - 0.16,
                "duration": 0.32,
                "amplitude_uv": amp,
            }
        ]
    )
    x = artifacts({"head": head, "artifacts": params}, rng, sites, BLOCK, HZ, [])
    sharp = np.zeros_like(x)
    if block["sharp"]:
        pulse = support(
            block["center"] + int(rng.integers(-70, 71)), 0.016, 0.35, 0.07, rng.uniform(5, 25)
        )
        sharp = (sites @ unit(rng) / head["radius_mm"])[:, None] * pulse
    return car(x), car(sharp)


def controls(bg, ev, component, start, rng):
    # Mock-only donors. Apply rotations before injection and never transform event targets.
    donor = Component(car(rng.normal(size=bg.shape) * 8), "mock")
    mock = window(process(compose(donor, Component(ev, "event"))), start)
    err = np.max(abs(mock - window(process(donor.values), start) - component))
    results = {"mock_error_uv": err}
    assert err < TOL["component_uv"]
    for label, shared in [("independent", False), ("shared", True)]:
        y = phase(bg, rng, shared)
        stats = invariants(bg, y)
        assert (
            stats["magnitude"] < TOL["fft_relative"] and stats["dc_nyquist"] < TOL["fft_relative"]
        )
        if shared:
            assert stats["cross"] < TOL["fft_relative"]
        transformed = window(process(car(y) + ev), start)
        assert (
            np.max(abs(transformed - window(process(y), start) - component)) < TOL["component_uv"]
        )
        results[label] = stats
    return results


def generate(row, variant, mass=None, timings=None):
    timers = Counter()
    clock = time.perf_counter()
    seed = row["seed"]
    errors = Counter()
    random = lambda stream: np.random.default_rng([seed, stream])
    h, sites, names, depth, xyz, axes = make_head(random(1), errors)
    radius = h["radius_mm"]
    sigma = h["conductivity_s_m"]
    s, d = gains(list(NAMES), sites, depth, xyz, axes, sigma)
    source, packets, noise, depth_noise, params = background(random(2), xyz, sites, depth, h)
    blocks = schedule(random(3))
    arrays = {"scalp_gain_uv_per_nam": car(s), "depth_gain_uv_per_nam": car(d)}
    meta = {
        **row,
        "generator": variant,
        "plan_sha256": sha(HERE / "plan.json"),
        "units": "uV",
        "names": NAMES,
        "reference": "average",
        "hz": 200,
        "source_hz": HZ,
        "head": h,
        "scalp_mm": sites,
        "depth_names": names,
        "depth_mm": depth,
        "xyz_mm": xyz,
        "directions": axes,
        "side": "R" if xyz[0, 0] > 0 else "L",
        "background": params,
        "geometry_hash": digest(np.vstack([sites, depth, xyz, axes])),
        "streams": "SeedSequence([seed,stream]), geometry 1, background 2, schedule 3, regional 10+slot, analytic 20+slot, crop 30+slot, artifact 40+slot, slow 50+block, mocks 70+block",
        "min_contact_distance_mm": cdist(xyz, depth).min(),
        "blocks": blocks,
    }
    arrays.update(
        source_nam=source, packets_nam=packets, noise_uv=noise, depth_noise_uv=depth_noise
    )
    timers["shared_background_s"] = time.perf_counter() - clock
    bank = {}
    projections = []
    for block in blocks:
        j = block["slot"]
        if j not in bank:
            t = time.perf_counter()
            loc, axis, pulses, details = event(
                random(10 + j), block["center"], xyz, axes, depth, radius, variant
            )
            timers["C_event_s"] += time.perf_counter() - t
            t = time.perf_counter()
            a, info = analytic(random(20 + j), sites, block["center"])
            timers["A_event_s"] += time.perf_counter() - t
            start = crop(random(30 + j), block["center"], block["center"] - 45, details[-1]["stop"])
            bank[j] = (a, info, start, details, loc, axis, pulses)
            projections.append((loc, axis))
    # Batch identical geometry projections, keep separate orientations for each event.
    t = time.perf_counter()
    gain, deep = gains(
        list(NAMES),
        sites,
        depth,
        np.vstack([p[0] for p in projections]),
        np.vstack([p[1] for p in projections]),
        sigma,
    )
    cursor = 0
    event_data = {}
    for key, (_, _, _, _, _, _, pulses) in bank.items():
        end = cursor + len(pulses)
        event_data[key] = (car(gain[:, cursor:end] @ pulses), car(deep[:, cursor:end] @ pulses))
        cursor = end
    timers["C_event_s"] += time.perf_counter() - t
    continuous = np.zeros((19, 8 * BLOCK))
    for i, block in enumerate(blocks):
        j = block["slot"]
        a, info, start, details, loc, axis, pulses = bank[j]
        physical, dep = event_data[j]
        on = block["target"]
        seg = slice(i * BLOCK, (i + 1) * BLOCK)
        left = block["center"] - 45
        right = details[-1]["stop"]
        assert start <= left < right <= start + 1000
        strength = 1.0 if block["state"] == "awake" else 1.3
        base = car(s @ (strength * source[:, seg]))
        regional = car(s @ packets[:, seg])
        art, sharp = nuisance(random(40 + j), sites, block, h)
        bg = base + regional + noise[:, seg] + art + sharp
        depth_bg = car(d @ (strength * source[:, seg] + packets[:, seg])) + depth_noise[:, seg]
        slow_projection = np.zeros_like(bg)
        if block["state"] == "sleep":
            # Slow oscillatory component in the sleep proxy is projected to both sensors.
            slow = 25 * np.sin(
                2 * np.pi * 2 * np.arange(BLOCK) / HZ + random(50 + i).uniform(0, 2 * np.pi)
            )
            slow_projection = car(s[:, 0, None] * slow)
            bg += slow_projection
            depth_bg += car(d[:, 0, None] * slow)
            arrays[f"slow_{i}"] = slow
        bg = car(bg)
        arrays[f"background_{i}"] = window(process(bg), start)
        for key, x in [
            ("artifact", art),
            ("sharp", sharp),
            ("regional", regional),
            ("base", base),
            ("slow_projection", slow_projection),
            ("noise", noise[:, seg]),
        ]:
            arrays[f"{key}_{i}"] = window(process(x), start)
        pieces = ["artifact", "sharp", "regional", "base", "noise", "slow_projection"]
        restored = sum(arrays[f"{key}_{i}"] for key in pieces)
        assert np.max(abs(restored - arrays[f"background_{i}"])) < TOL["component_uv"]
        arrays[f"depth_bg_{i}"] = window(process(depth_bg), start)
        p = window(process(physical), start)
        template = window(process(a), start)
        scale = abs(p).max() / abs(template).max()
        assert np.isfinite(scale)
        a = a * scale
        block.update(
            block=i,
            parent=row["id"],
            event_id=f"{row['id']}-{i}" if on else None,
            start_sample=i * BLOCK + start,
            peak_sample=i * BLOCK + block["center"],
            support_samples=[i * BLOCK + left, i * BLOCK + right],
            crop_s=(block["center"] - start) / HZ,
            analytic={**info, "scale_uv": scale},
            recruitment=details,
            xyz_mm=loc,
            directions=axis,
        )
        arrays[f"latent_{i}"] = pulses if on else np.zeros_like(pulses)
        arrays[f"depth_native_{i}"] = dep if on else np.zeros_like(dep)
        arrays[f"depth_event_{i}"] = window(process(dep if on else np.zeros_like(dep)), start)
        continuous[:, seg] = physical if on else 0
        for arm, ev in [("A", a), ("C", physical)]:
            t = time.perf_counter()
            if not on:
                ev = np.zeros_like(ev)
            part = window(process(ev), start)
            full = window(
                process(compose(Component(bg, "synthetic"), Component(ev, "event"))), start
            )
            disabled = window(
                process(compose(Component(bg, "synthetic"), Component(np.zeros_like(ev), "event"))),
                start,
            )
            error = np.max(abs(full - part - disabled))
            assert error < TOL["component_uv"] and np.array_equal(
                disabled, arrays[f"background_{i}"]
            )
            assert on or not part.any()
            assert np.max(abs(full.sum(0))) < TOL["reference_uv"] and np.isfinite(full).all()
            arrays[f"{arm}_native_{i}"] = ev
            arrays[f"{arm}_event_{i}"] = part
            arrays[f"{arm}_{i}"] = full
            block[arm] = {
                "removal_error_uv": error,
                "peak_uv": abs(part).max(),
                "peak_s": int(np.argmax(abs(part)) % 400) / 200 if on else None,
            }
            timers[arm + "_processing_s"] += time.perf_counter() - t
            if on:
                t = time.perf_counter()
                block[arm]["mock"] = controls(bg, ev, part, start, random(70 + i))
                timers[arm + "_controls_s"] += time.perf_counter() - t
        assert abs(block["A"]["peak_uv"] - block["C"]["peak_uv"]) < TOL["peak_uv"]
        if mass is not None and on and i == next(k for k, v in enumerate(blocks) if v["target"]):
            alternative = car(s[:, :3] @ mass) + regional + art + sharp + noise[:, seg]
            arrays["mass_background"] = window(process(alternative), start)
            arrays["mass_event"] = p
            arrays["mass_mixture"] = window(process(alternative + physical), start)
            assert (
                np.max(
                    abs(arrays["mass_mixture"] - arrays["mass_event"] - arrays["mass_background"])
                )
                < TOL["component_uv"]
            )
            meta["mass_block"] = i
    # Quantify leakage from an incorrect continuous filter. Never use it in the corpus.
    cross = process(continuous)
    meta["continuous_negative_tail_uv"] = max(
        abs(window(cross, b["start_sample"])).max() for b in blocks if not b["target"]
    )
    meta["rejected"] = errors
    if timings is not None:
        timings.update(timers)
    return meta, arrays


def main():
    check()
    run = RUN / "pilot"
    run.mkdir(parents=True, exist_ok=False)
    result = json.loads((REPORT / "physiology.json").read_text())
    rows = json.loads((REPORT / "splits.json").read_text())
    start = time.perf_counter()
    mass, info = pilot()
    info["seconds"] = time.perf_counter() - start
    write(REPORT / "mass.json", info)
    if not info["stable"] or info["invalid"] or info["saturated"]:
        mass = None
    durations = []
    for i, row in enumerate(rows):
        clock = time.perf_counter()
        timings = {}
        meta, arrays = generate(
            row,
            result["selected"],
            mass[3 * i : 3 * i + 3] if mass is not None and i < 4 else None,
            timings,
        )
        generation = time.perf_counter() - clock
        if i in (0, 12, 18):
            other, again = generate(
                row,
                result["selected"],
                mass[3 * i : 3 * i + 3] if mass is not None and i < 4 else None,
            )
            assert all(np.array_equal(again[k], v) for k, v in arrays.items())
            assert other["geometry_hash"] == meta["geometry_hash"]
        clock = time.perf_counter()
        path = run / (row["id"] + ".npz")
        np.savez_compressed(path, **arrays)
        meta["archive_sha256"] = sha(path)
        write(run / (row["id"] + ".json"), meta)
        durations.append(
            {
                "id": row["id"],
                "generation_s": generation,
                "peak_memory_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                **timings,
                "io_s": time.perf_counter() - clock,
                "bytes": path.stat().st_size,
            }
        )
        print(row["id"], round(generation, 3), flush=True)
    write(REPORT / "timing.json", durations)


if __name__ == "__main__":
    main()
