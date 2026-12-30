"""Data-only quality scorecard. No fitting, no human arrays, no thresholds learned from data."""

import csv
import json
import resource
import time
from collections import Counter
from itertools import combinations

import numpy as np
from common import NAMES, REPORT, RUN, TOL, bootstrap, check, digest, sha, write
from scipy import signal
from scipy.spatial.distance import cdist
from scipy.stats import rankdata

BANDS = [(0.5, 4), (4, 8), (8, 13), (13, 30), (30, 45)]
N = 400


def features(x):
    centered = x - x.mean(axis=-1, keepdims=True)
    cov = centered @ centered.T / N
    corr = np.corrcoef(x)
    f, p = signal.welch(x, fs=200, nperseg=400, axis=-1)
    psd = p.mean(axis=0)
    band = np.array([psd[(f >= lo) & (f < hi)].sum() for lo, hi in BANDS])
    slope = np.polyfit(np.log(f[4:60]), np.log(psd[4:60]), 1)[0]
    tri = np.triu_indices(19, 1)
    return {
        "channel_rms": np.sqrt(np.mean(x**2, axis=1)),
        "quantiles_uv": np.quantile(x, [0.01, 0.05, 0.5, 0.95, 0.99]),
        "rms_uv": np.sqrt(np.mean(x**2)),
        "psd": psd[:91],
        "slope": slope,
        "covariance": cov,
        "correlation": corr,
        "abs_cov_uv2": np.mean(abs(cov[tri])),
        "abs_corr": np.mean(abs(corr[tri])),
        "bands": band / band.sum(),
    }


def morphology(event, bg):
    ch, t = np.unravel_index(abs(event).argmax(), event.shape)
    peak = abs(event[ch, t])
    sign = np.sign(event[ch, t])
    wave = event[ch] * sign
    a = b = t
    while a > 0 and wave[a - 1] >= peak * 0.5:
        a -= 1
    while b + 1 < N and wave[b + 1] >= peak * 0.5:
        b += 1
    # Peak-aligned absolute and normalized waveforms, 0.2 s on either side.
    idx = np.arange(t - 40, t + 41)
    trace = np.interp(idx, np.arange(N), wave, left=0, right=0)
    interval = slice(max(t - 10, 0), t + 11)
    contrast = 10 * np.log10(1 + np.sum(event[:, interval] ** 2) / np.sum(bg[:, interval] ** 2))
    slow = -np.min(trace[48:])
    return {
        "channel": NAMES[ch],
        "peak_uv": peak,
        "polarity": int(sign),
        "peak_s": t / 200,
        "width_ms": 5 * (b - a + 1),
        "rise_ms": 5 * (t - a),
        "fall_ms": 5 * (b - t),
        "slow_uv": slow,
        "slow_fraction": slow / peak,
        "contrast_db": contrast,
        "weak": bool(contrast <= 1),
        "trace": trace,
        "normalized": trace / peak,
        "spatial": np.sqrt(np.mean(event**2, axis=1)),
    }


def dtw(a, b):
    # Sakoe-Chiba band ±5, 100 samples at 50 Hz.
    previous = np.full(len(b) + 1, np.inf)
    previous[0] = 0.0
    for i in range(1, len(a) + 1):
        row = np.full(len(b) + 1, np.inf)
        for j in range(max(1, i - 5), min(len(b), i + 5) + 1):
            row[j] = abs(a[i - 1] - b[j - 1]) + min(previous[j - 1], row[j - 1], previous[j])
        previous = row
    return previous[-1] / len(a)


def descriptor(row):
    spatial = row["spatial"]
    return np.r_[
        row["normalized"][::2][:40],
        spatial / np.linalg.norm(spatial),
        row["bands"],
        row["peak_uv"] / 10,
        row["width_ms"] / 100,
    ]


def cover(a, b):
    k = 3
    radius = np.sort(cdist(a, a), axis=1)[:, k]
    d = cdist(a, b)
    np.fill_diagonal(d, np.inf)
    hits = d <= radius[:, None]
    return {
        "density": hits.sum() / len(b) / k,
        "coverage": np.mean(hits.any(1)),
        "nearest": d.min(axis=0),
        "reference_radius": radius,
        "query_hits": hits.sum(axis=0),
        "reference_covered": hits.any(axis=1),
    }


def distance(rows):
    ids = np.array([r["id"] for r in rows])
    x = np.array([descriptor(r) for r in rows])
    d = cdist(x, x)
    same = ids[:, None] == ids
    ref = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
    within = []
    between = []
    nearest = []
    for name in np.unique(ids):
        p = ids == name
        within.append(np.mean(d[p][:, p][np.triu_indices(p.sum(), 1)]))
        between.append(np.mean(d[p][:, ~p]))
        nearest.append(d[p][:, ~p].min(axis=1).mean())
    distinct = d[~same]
    cases = []
    for first, second in list(combinations(ref, 2))[:12]:
        a, b = rows[first], rows[second]
        cases.append(
            {"pair": [a["id"], b["id"]], "distance": dtw(a["full_trace"], b["full_trace"])}
        )
    return {
        "within": bootstrap(within),
        "between": bootstrap(between),
        "nearest": bootstrap(nearest),
        "min_between": distinct.min(),
        "dtw": cases,
        "n": len(ref),
    }, x[ref]


def duplicates(xs, ids):
    y = np.array(xs).reshape(len(xs), -1)
    hashes = [digest(x) for x in y]
    y -= y.mean(axis=1, keepdims=True)
    y /= np.linalg.norm(y, axis=1, keepdims=True)
    r = np.abs(y @ y.T)
    across = np.array(ids)[:, None] != np.array(ids)
    mask = np.triu(across, 1)
    return {
        "exact": len(xs) - len(set(hashes)),
        "near_across_anatomies": int((r[mask] >= TOL["near_duplicate_abs_r"]).sum()),
        "largest_abs_r": float(r[mask].max()),
    }


def rollup(rows, fields):
    ids = sorted({r["id"] for r in rows})
    summary = {}
    for field in fields:
        values = [np.mean([r[field] for r in rows if r["id"] == i]) for i in ids]
        summary[field] = bootstrap(values)
    return summary


def profiles(rows):
    result = rollup(rows, ["rms_uv", "slope", "abs_cov_uv2", "abs_corr"])
    for name in ["channel_rms", "quantiles_uv", "psd", "covariance", "correlation", "bands"]:
        result[name] = np.mean([r[name] for r in rows], axis=0)
    return result


def group_report(rows):
    fields = [
        "peak_uv",
        "width_ms",
        "rise_ms",
        "fall_ms",
        "slow_fraction",
        "slow_uv",
        "contrast_db",
        "weak",
        "peak_s",
    ]
    result = rollup(rows, fields)
    for k in fields:
        result[k]["quantiles"] = np.quantile(
            [float(r[k]) for r in rows], [0, 0.05, 0.25, 0.5, 0.75, 0.95, 1]
        )
    result["n"] = len(rows)
    result["channel_counts"] = Counter(r["channel"] for r in rows)
    result["polarity"] = Counter(str(r["polarity"]) for r in rows)
    wave = np.array([r["normalized"] for r in rows])
    result["repeatability"] = (
        np.mean(wave.mean(0) ** 2) / np.mean((wave - wave.mean(0)) ** 2) if len(rows) > 1 else None
    )
    result["absolute"] = np.mean([r["trace"] for r in rows], axis=0)
    result["normalized"] = wave.mean(0)
    return result


def read_data():
    path = RUN / "pilot"
    manifest = json.loads((REPORT / "splits.json").read_text())
    rows, backgrounds, all_blocks, meta, alt = [], [], [], [], []
    full = {a: [] for a in "AC"}
    checks = Counter()
    for row in manifest:
        name = row["id"]
        m = json.loads((path / (name + ".json")).read_text())
        file = path / (name + ".npz")
        assert m["archive_sha256"] == sha(file)
        assert all(m[k] == v for k, v in row.items())
        assert m["names"] == list(NAMES) and m["units"] == "uV" and m["reference"] == "average"
        assert m["hz"] == 200 and m["min_contact_distance_mm"] >= 5
        meta.append(m)
        with np.load(file, allow_pickle=False) as f:
            for block in m["blocks"]:
                i = block["block"]
                pos = block["target"]
                bg = f[f"background_{i}"]
                assert bg.shape == (19, N) and np.isfinite(bg).all()
                focus = np.array(m["xyz_mm"][0])
                frac = np.linalg.norm(focus) / m["head"]["radius_mm"]
                common = {
                    **row,
                    "block": i,
                    "target": pos,
                    "state": block["state"],
                    "kind": block["kind"],
                    "sharp": block["sharp"],
                    "slot": block["slot"],
                    "side": m["side"],
                    "radial": frac,
                    "radius_mm": m["head"]["radius_mm"],
                    "skull_s_m": m["head"]["conductivity_s_m"][2],
                    "scheduled_s": block["crop_s"],
                }
                backgrounds.append({**common, **features(bg)})
                all_blocks.append(common)
                if i == m.get("mass_block"):
                    alt.append(
                        {
                            "id": name,
                            "standard": features(bg)["rms_uv"],
                            "mass": features(f["mass_background"])["rms_uv"],
                            "mass_contrast": morphology(f["mass_event"], f["mass_background"])[
                                "contrast_db"
                            ],
                            "standard_contrast": morphology(f["mass_event"], bg)["contrast_db"],
                        }
                    )
                assert bool(f[f"depth_event_{i}"].any()) == pos
                assert bool(f[f"latent_{i}"].any()) == pos
                for arm in "AC":
                    x = f[f"{arm}_{i}"]
                    ev = f[f"{arm}_event_{i}"]
                    full[arm].append(x)
                    assert bool(ev.any()) == pos
                    assert np.max(abs(x - ev - bg)) < TOL["component_uv"]
                    assert np.max(abs(x.sum(axis=0))) < TOL["reference_uv"]
                    assert np.isfinite(x).all()
                    checks["windows"] += 1
                    item = {
                        **common,
                        "arm": arm,
                        "max_uv": abs(x).max(),
                        "full_rms": np.sqrt(np.mean(x**2)),
                    }
                    if pos:
                        event = morphology(ev, bg)
                        assert event["peak_s"] == block[arm]["peak_s"]
                        trace = ev[NAMES.index(event["channel"])] / event["peak_uv"]
                        item.update(event, full_trace=trace[::4], bands=features(ev)["bands"])
                    rows.append(item)
                if not pos:
                    assert np.array_equal(full["A"][-1], full["C"][-1])
                else:
                    assert abs(rows[-1]["peak_uv"] - rows[-2]["peak_uv"]) < TOL["peak_uv"]
    assert len({m["geometry_hash"] for m in meta}) == len(meta) == 24
    for key in ["kind", "sharp", "state", "scheduled_s", "slot"]:
        assert Counter(x[key] for x in all_blocks if x["target"]) == Counter(
            x[key] for x in all_blocks if not x["target"]
        )
    assert len({m["id"] for m in meta}) == 24 and len({m["seed"] for m in meta}) == 24
    ids = [r["id"] for r in all_blocks]
    dupe = {a: duplicates(v, ids) for a, v in full.items()}
    assert all(not x["exact"] and not x["near_across_anatomies"] for x in dupe.values())
    return rows, backgrounds, meta, alt, dupe


def analysis():
    check()
    start = time.perf_counter()
    rows, backgrounds, meta, alt, dupe = read_data()
    timing = json.loads((REPORT / "timing.json").read_text())
    seconds = np.array([t["generation_s"] for t in timing])
    io = np.array([t["io_s"] for t in timing])
    cost = {
        "first_s": seconds[0],
        "steady_s_per_parent": seconds[1:].mean(),
        "generation_s": seconds.sum(),
        "io_s": io.sum(),
        "bytes": sum(t["bytes"] for t in timing),
        "minutes_per_compute_hour_per_arm": 192 * 2 / 60 * 3600 / seconds.sum(),
        "estimated_minutes_100k_per_arm": seconds.sum() / 192 * 100000 / 60,
        "estimated_bytes_100k_per_arm_pair": sum(t["bytes"] for t in timing) / 192 * 100000,
        "donor_minutes_per_arm_100k": 100000 * 4 / 60,
    }
    cost["generator_peak_memory_bytes"] = max(t["peak_memory_bytes"] for t in timing)
    cost["phase_totals_s"] = {
        key: sum(t[key] for t in timing) for key in timing[0] if key.endswith("_s")
    }
    report = {
        "accepted": len(rows),
        "parents": len(meta),
        "latent_blocks": len(backgrounds),
        "target_events": len(rows) // 4,
        "duplicates": dupe,
        "mass": alt,
        "cost": cost,
        "background": {
            state: profiles([r for r in backgrounds if state == "all" or r["state"] == state])
            for state in ["all", "awake", "sleep"]
        },
        "arms": {},
        "surrogates": {},
    }
    report["rejections"] = sum((Counter(m["rejected"]) for m in meta), Counter())
    report["max_continuous_leak_uv"] = max(m["continuous_negative_tail_uv"] for m in meta)
    report["min_contact_mm"] = min(m["min_contact_distance_mm"] for m in meta)
    report["hemispheres"] = Counter(m["side"] for m in meta)
    report["max_removal_uv"] = max(
        b[a]["removal_error_uv"] for m in meta for b in m["blocks"] for a in "AC"
    )
    report["max_mock_uv"] = max(
        b[a]["mock"]["mock_error_uv"]
        for m in meta
        for b in m["blocks"]
        if b["target"]
        for a in "AC"
    )
    report["max_peak_mismatch_uv"] = max(
        abs(b["A"]["peak_uv"] - b["C"]["peak_uv"]) for m in meta for b in m["blocks"]
    )
    for key in ["shared", "independent"]:
        stats = [b["C"]["mock"][key] for m in meta for b in m["blocks"] if b["target"]]
        report["surrogates"][key] = {k: np.max([s[k] for s in stats]) for k in stats[0]}
        report["surrogates"][key]["median_transient_ratio"] = np.median(
            [s["transient_ratio"] for s in stats]
        )
    desc = {}
    for arm in "AC":
        active = [r for r in rows if r["arm"] == arm and r["target"]]
        all_rows = [r for r in rows if r["arm"] == arm]
        values = np.array([r["max_uv"] for r in all_rows])
        labels = np.array([r["target"] for r in all_rows])
        n = labels.sum()
        rank = (rankdata(values)[labels].sum() - n * (n + 1) / 2) / (n * (len(labels) - n))
        stats = group_report(active)
        stats["peak_rank"] = rank
        stats["distances"], desc[arm] = distance(active)
        groups = {}
        for r in active:
            for key in ["state", "kind", "side", "split"]:
                groups.setdefault(key + "-" + r[key], []).append(r)
            for key, limits in [
                ("peak_s", [0.6, 1.0, 1.4]),
                ("radial", [0.5, 0.65]),
                ("radius_mm", [89, 94]),
                ("skull_s_m", [0.006, 0.009]),
            ]:
                groups.setdefault(key + "-" + str(np.digitize(r[key], limits)), []).append(r)
        stats["strata"] = {k: group_report(v) for k, v in groups.items()}
        stats["outside_position"] = sum(not 0.2 <= r["peak_s"] <= 1.8 for r in active)
        stats["max_timing_error_s"] = max(abs(r["scheduled_s"] - r["peak_s"]) for r in active)
        stats["max_channel_fraction"] = max(stats["channel_counts"].values()) / n
        stats["full_signal"] = profiles(
            [{**r, **features(x)} for r, x in zip(all_rows, load_windows(meta, arm), strict=True)]
        )
        report["arms"][arm] = stats
    report["coverage"] = {a + "-" + b: cover(desc[a], desc[b]) for a in "AC" for b in "AC"}
    report["paired_contrast_delta_C_minus_A"] = bootstrap(
        [
            np.mean(
                [
                    r["contrast_db"] - s["contrast_db"]
                    for r, s in zip(rows[1::2], rows[::2], strict=True)
                    if r["target"] and r["id"] == m["id"]
                ]
            )
            for m in meta
        ]
    )
    report["score_s"] = time.perf_counter() - start
    report["peak_memory_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report["eligibility"] = {
        "paired_assay": "direct saved Koessler aggregates only",
        "2s_scalp": "synthetic-only, no identical human representation",
        "A_B": "paired physiology inapplicable",
        "B_D": "mock software only, actual donor quality blocked",
        "surrogate": "mechanically preserved spectra",
        "nearest_DTW_human": "blocked",
        "independent_human": "deferred",
    }
    write(REPORT / "scorecard.json", report)
    write(REPORT / "manifest.json", meta)
    with (REPORT / "windows.csv").open("w") as fd:
        fields = [
            k
            for k in next(r for r in rows if r["target"])
            if k not in ["bands", "trace", "normalized", "full_trace", "spatial"]
        ]
        writer = csv.DictWriter(fd, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("Checked", len(rows), "windows", dupe)
    print("Cost", cost)


def load_windows(meta, arm):
    for m in meta:
        with np.load(RUN / "pilot" / (m["id"] + ".npz"), allow_pickle=False) as f:
            for i in range(8):
                yield f[f"{arm}_{i}"]


if __name__ == "__main__":
    analysis()
