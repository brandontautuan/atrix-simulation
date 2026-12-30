"""Streaming verification and anatomy-level coverage for the portable virtual manifest."""

import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
from base import CONFIG, REPORT, SEED, check, dump, note, partition, series, table
from corpus import read_manifest, replay
from metrics import estimate


def audit(manifest, report=REPORT):
    check()
    start = time.perf_counter()
    m = read_manifest(manifest)
    assert [r["anatomy"] for r in m["anatomies"]] == list(range(400))
    report.mkdir(parents=True, exist_ok=True)
    seen = set()
    geometry = set()
    parents = set()
    events = set()
    signals = set()
    counts = Counter()
    labels = Counter()
    coverage = []
    geometry_reject = Counter()
    channel = Counter()
    hist = Counter()
    peak = Counter()
    time_bins = Counter()
    durations = Counter()
    artifacts = Counter()
    state = Counter()
    max_error = max_ref = 0.0
    size = Path(manifest).stat().st_size
    replay_ids = []
    for row in m["anatomies"]:
        a = row["anatomy"]
        path = Path(manifest).parent / "corpus" / row["path"]
        size += path.stat().st_size + path.with_suffix(".sha256").stat().st_size
        d = json.loads(path.read_text())
        assert d["geometry"] not in geometry
        geometry.add(d["geometry"])
        assert d["split"] == partition(a)
        geometry_reject.update(d["rejections"])
        ref = np.array(d["focus"])
        frac = np.linalg.norm(ref) / d["radius"]
        side = "R" if ref[0] > 0 else "L"
        orientation = np.array(d["orientation"])
        summary = {
            "anatomy": a,
            "split": partition(a),
            "geometry_hash": d["geometry"],
            "radius_mm": d["radius"],
            "skull_s_m": d["skull"],
            "radial_fraction": frac,
            "side": side,
            "contacts": d["contacts"],
            "orientation_x": orientation[0],
            "orientation_y": orientation[1],
            "orientation_z": orientation[2],
        }
        sub = Counter()
        peak_uv = []
        contrast = []
        rms = []
        for p, record in enumerate(d["parents"]):
            assert record["id"] == series(a, p) and record["seed"] == [SEED, a, p]
            assert record["id"] not in parents and record["signal"] not in signals
            parents.add(record["id"])
            signals.add(record["signal"])
            counts[d["split"] + "_parents"] += 1
            info = record["summary"]
            max_error = max(max_error, info["max_error_uv"])
            max_ref = max(max_ref, info["max_reference_uv"])
            assert len(record["windows"]) == 8
            assert sum(w["label"] for w in record["windows"]) == 4
            for i, w in enumerate(record["windows"]):
                assert w["id"] == record["id"] + f"-B{i}"
                assert w["id"] not in seen
                seen.add(w["id"])
                assert 0 <= w["start"] <= w["support"][0] < w["support"][1] <= w["start"] + 1000
                assert bool(w["events"]) == bool(w["label"])
                assert len(w["events"]) == len(set(w["events"]))
                assert not events.intersection(w["events"])
                events.update(w["events"])
                label = "positive" if w["label"] else "negative"
                labels[d["split"] + "_" + label] += 1
                state[w["state"] + "_" + label] += 1
                artifacts[w["artifact"] + "_" + label] += 1
                counts[label] += 1
                rms.append(w["rms"])
                if w["label"]:
                    assert w["hashes"][0] != w["hashes"][1]
                    sub["events"] += len(w["events"])
                    sub["positive"] += 1
                    sub["weak"] += int(w["weak"])
                    sub["clusters"] += int(len(w["events"]) == 2)
                    peak_uv.append(w["peak_uv"])
                    contrast.append(w["contrast_db"])
                    channel[w["channel"]] += 1
                    peak[str(w["polarity"])] += 1
                    time_bins[
                        str(int(np.digitize(w["peak"]["C"] / 200, [0.2, 0.6, 1, 1.4, 1.8])))
                    ] += 1
                    durations[str(int(np.digitize(w["width_ms"], [20, 30, 40, 50])))] += 1
                    hist.update(str(n) for n in w["recruitment"])
                else:
                    assert w["hashes"][0] == w["hashes"][1]
                for h in set(w["hashes"]):
                    if h in signals:
                        raise ValueError("Unexpected exact duplicate")
                    signals.add(h)
            for slot in range(4):
                pair = [w for w in record["windows"] if w["slot"] == slot]
                assert len(pair) == 2 and pair[0]["label"] != pair[1]["label"]
                for k in ["start", "center", "state", "artifact", "severity", "support", "gap"]:
                    assert pair[0][k] == pair[1][k]
        summary.update(sub)
        summary.update(
            parents=len(d["parents"]),
            windows=8 * len(d["parents"]),
            peak_uv=np.mean(peak_uv),
            contrast_db=np.mean(contrast),
            rms_uv=np.mean(rms),
            weak_fraction=sub["weak"] / sub["positive"],
            seconds=d["seconds"],
            bytes=path.stat().st_size,
        )
        coverage.append(summary)
        if a in [0, 12, 120, 299, 300, 349, 350, 399]:
            p = len(d["parents"]) - 1
            _output, info = replay(manifest, a, p)
            assert info["max_error_uv"] < 1e-9
            replay_ids.append(series(a, p))
    assert len(parents) == 12800 and len(geometry) == 400 and len(seen) == 102400
    assert len(events) == 54200
    assert max_error < 1e-9 and max_ref < 1e-9
    assert counts["positive"] == counts["negative"] == 51200
    assert all(
        artifacts[k] == artifacts[k.replace("positive", "negative")]
        for k in artifacts
        if "positive" in k
    )
    assert all(
        state[k] == state[k.replace("positive", "negative")] for k in state if "positive" in k
    )
    table(report / "coverage.csv", coverage)
    stats = {
        k: estimate([v[k] for v in coverage])
        for k in ["weak_fraction", "peak_uv", "contrast_db", "rms_uv"]
    }
    result = {
        "schema": "sg2.1",
        "engineering": "pass",
        "config": CONFIG,
        "geometry_count": len(geometry),
        "unique_parents": len(parents),
        "unique_windows_per_arm": len(seen),
        "injections": len(events),
        "labels": labels,
        "counts": counts,
        "events_by_recruitment": hist,
        "state": state,
        "artifact": artifacts,
        "max_channel": channel,
        "polarity": peak,
        "actual_peak_bins": time_bins,
        "width_bins": durations,
        "geometry_rejections": geometry_reject,
        "max_recombine_uv": max_error,
        "max_reference_uv": max_ref,
        "replay_ids": replay_ids,
        "exact_duplicate_count": 0,
        "disk_bytes": size,
        "bytes_per_window": size / len(seen),
        "bytes_per_parent": size / len(parents),
        "bytes_per_anatomy": size / len(geometry),
        "anatomy_stats": stats,
        "summary_time_s": time.perf_counter() - start,
        "materialized": "8 windows per arm in local example, virtual elsewhere",
    }
    dump(report / "integrity_checks.json", result)
    dump(report / "manifest.json", m)
    if report == REPORT:
        note(
            "6-audit",
            "complete",
            start,
            [report / "coverage.csv", report / "integrity_checks.json", report / "manifest.json"],
        )
    print(
        "Verified", len(parents), "parents", len(seen), "windows per arm", len(events), "injections"
    )
    return result
