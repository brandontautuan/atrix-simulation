"""Reconstruction of the prose smoke protocol using the original source simulator."""

import time
from collections import Counter
from copy import deepcopy

import numpy as np
import yaml
from common import NAMES, PLAN, REPORT, ROOT, RUN, TOL, check, write

from atrix.simulate import simulate

BASE = yaml.safe_load((ROOT / "configs/baseline.yaml").read_text())


def unit(rng):
    x = rng.normal(size=3)
    return x / np.linalg.norm(x)


def anatomy(rng, contacts, radius, rejects):
    for _ in range(256):
        axis = unit(rng)
        focus = axis * radius * rng.uniform(0.35, 0.8)
        if focus[2] <= -35 or np.linalg.norm(focus - contacts, axis=1).min() < 7.5:
            rejects["focus"] += 1
            continue
        return focus, unit(rng)
    raise ValueError("No valid focus")


def main():
    check()
    config = PLAN["smoke"]
    hz = config["hz"]
    rng = np.random.default_rng(config["seed"])
    stats = []
    rejects = Counter()
    start = time.perf_counter()
    replay = []
    for i in range(config["brains"]):
        c = deepcopy(BASE)
        c.update(
            subject=f"Smoke{i:03d}",
            seed=config["seed"] + i,
            seconds=32,
            eeg_hz=hz,
            seeg_hz=hz,
            source_hz=hz,
            artifacts=[],
            events=[],
        )
        h = c["head"]
        radius = rng.uniform(84, 98)
        h["radius_mm"] = radius
        h["scalp"] = list(NAMES)
        h["conductivity_s_m"][2] = np.exp(rng.uniform(np.log(0.004), np.log(0.012)))
        contacts = np.array(list(h["contacts_mm"].values()))
        focus, axis = anatomy(rng, contacts, radius, rejects)
        c["sources"] = [{"xyz_mm": focus.tolist(), "direction": axis.tolist(), "rms_nam": 12}]
        c["background"]["radius_mm"] = radius * 0.76
        targets = set(rng.choice(8, 4, replace=False))
        crops = []
        for b in range(8):
            peak = b * 4 * hz + rng.integers(750, 1251)
            offset = peak - b * 4 * hz
            position = rng.integers(max(100, offset - 2 * hz), min(900, offset) + 1)
            left = peak - position
            assert b * 4 * hz <= left and left + 2 * hz <= 4 * hz * (b + 1)
            if b in targets:
                c["events"].append(
                    {
                        "kind": "spike",
                        "onset": (peak - 30) / hz,
                        "duration": 0.30,
                        "amplitude_nam": 180,
                        "path": [0],
                        "delay_ms": 0,
                        "attenuation": 1,
                    }
                )
            crops.append((left, peak))
        pair = simulate(c)
        assert pair.eeg.data.shape == (19, 32 * hz) and pair.eeg.names == list(NAMES)
        t = pair.truth
        d = np.linalg.norm(t["source_xyz_mm"][:, None] - t["contact_xyz_mm"], axis=2).min()
        assert d >= 5
        if i < 9:
            blank = simulate({**c, "events": []})
            error = np.max(np.abs(pair.eeg.data - t["eeg_event_uv"] - blank.eeg.data))
            assert error < TOL["smoke_uv"]
            replay.append(error)
        for b, (left, peak) in enumerate(crops):
            event = t["eeg_event_uv"][:, left : left + 2 * hz]
            assert event.shape == (19, 1000)
            if b in targets:
                ch, arg = np.unravel_index(abs(event).argmax(), event.shape)
                pos = arg / hz
                assert abs(pos - (peak - left) / hz) < 0.005
                strongest = NAMES[ch]
            else:
                assert not event.any()
                strongest = pos = None
            stats.append(
                {
                    "anatomy": c["subject"],
                    "seed": c["seed"],
                    "block": b,
                    "target": b in targets,
                    "radius_mm": radius,
                    "skull_s_m": h["conductivity_s_m"][2],
                    "focus_mm": focus,
                    "side": "R" if focus[0] > 0 else "L",
                    "axis": axis,
                    "min_distance_mm": d,
                    "peak_s": pos,
                    "scheduled_s": (peak - left) / hz,
                    "channel": strongest,
                }
            )
    elapsed = time.perf_counter() - start
    p = [r for r in stats if r["target"]]
    positions = [r["peak_s"] for r in p]
    counts = Counter(r["channel"] for r in p)
    summary = {
        "status": "rebuild from written specification",
        "seconds": elapsed,
        "windows": len(stats),
        "positive": len(p),
        "hemispheres": Counter(r["side"] for r in stats[::8]),
        "peak_s": [min(positions), np.mean(positions), max(positions)],
        "channels": counts,
        "max_fraction": max(counts.values()) / len(p),
        "disabled_error_uv": replay,
        "rejections": rejects,
        "minutes_per_100k": elapsed * 100000 / len(stats) / 60,
    }
    write(RUN / "smoke_rows.json", stats)
    write(REPORT / "smoke.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
