"""A/C factorial on common parents. Checkpoint every anatomy before aggregation."""

import json
import resource
import time

import numpy as np
from backgrounds import FAMILIES
from base import CONFIG, REPORT, RUN, check, dump, note, table
from engine import build, fingerprint, integrity
from metrics import describe, estimate, event_stats, near, ranks
from scipy.spatial.distance import cdist
from score import cover, dtw

SCALARS = [
    "rms",
    "ptp",
    "line",
    "d1",
    "d2",
    "flat",
    "saturation",
    "nonfinite",
    "tail",
    "reference",
    "slope",
    "entropy",
    "dominant_hz",
    "cutoff_fraction",
    "rank",
    "abs_cov",
    "abs_corr",
    "distance_r",
    "occupancy",
    "burst_ms",
    "variation",
    "energy_cv",
    "block_cv",
    "mean_coherence",
]
EVENT = [
    "peak_uv",
    "width_ms",
    "rise_ms",
    "fall_ms",
    "slow_fraction",
    "contrast_db",
    "weak",
    "latency_ms",
    "local_sharpness",
    "extent",
    "multi_peaks",
]
ARRAYS = [
    "psd",
    "bands",
    "power",
    "quantiles",
    "cov",
    "corr",
    "eigen",
    "channel_energy",
    "coherence",
    "cross_real",
    "cross_imag",
]


def summarize_parent(a, p, families, stage):
    root = RUN / "metrics" / stage
    dest = root / f"V{a:03d}.json"
    if dest.exists():
        saved = json.loads(dest.read_text())
        assert (
            saved["config"] == CONFIG
            and saved["a"] == a
            and saved["p"] == p
            and list(saved["families"]) == families
        )
        return saved
    start = time.perf_counter()
    data = build(a, p, families)
    info = integrity(data)
    metadata = data["meta"]
    sites = metadata["sites"]
    blocks = metadata["blocks"]
    labels = [b["target"] for b in blocks]
    output = {
        "a": a,
        "p": p,
        "config": CONFIG,
        "geometry": metadata["geometry"],
        "integrity": info,
        "time": data["time"],
        "families": {},
        "blocks": blocks,
        "head": metadata["head"],
        "xyz": metadata["xyz"],
        "directions": metadata["directions"],
        "contacts": metadata["contacts"],
        "rejections": metadata["rejections"],
    }
    for name, d in data["data"].items():
        clock = time.perf_counter()
        arrays = d["arrays"]
        metrics = describe(d["processed"], sites)
        stats = {key: metrics[key] for key in SCALARS + ARRAYS}
        stats["state_rms"] = {
            k: np.sqrt(np.mean(d["processed"][[b["state"] == k for b in blocks]] ** 2))
            for k in ["awake", "sleep", "transition"]
        }
        stats["parameters"] = d["latent"]["parameters"] if name.startswith("BG3") else {}
        stats["arms"] = {}
        for arm in ["A", "C", "A_native"]:
            signal = arrays[arm]
            details = []
            for i, b in enumerate(blocks):
                if not b["target"]:
                    continue
                m = event_stats(
                    arrays[arm + "_event"][i], arrays["background"][i], sites, b["center_s"]
                )
                details.append(
                    {
                        k: m[k]
                        for k in [
                            *EVENT,
                            "peak_s",
                            "channel",
                            "polarity",
                            "descriptor",
                            "full_trace",
                            "normalized",
                            "trace",
                        ]
                    }
                )
            stats["arms"][arm] = {
                "events": details,
                "rank": ranks(signal, labels),
                "rms": np.sqrt(np.mean(signal**2)),
                "peak": np.max(abs(signal)),
                "near": near(signal),
                "event_hash": fingerprint({arm: arrays[arm + "_event"]}),
                "digest": fingerprint({arm: signal}),
            }
        stats["measure_s"] = time.perf_counter() - clock
        output["families"][name] = stats
    for arm in ["A", "C", "A_native"]:
        assert len({v["arms"][arm]["event_hash"] for v in output["families"].values()}) == 1
    output["seconds"] = time.perf_counter() - start
    output["memory"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    dump(dest, output)
    return json.loads(dest.read_text())


def group(rows, stage):
    result = {}
    table_rows = []
    for family in rows[0]["families"]:
        metrics = [r["families"][family] for r in rows]
        entry = {k: estimate([m[k] for m in metrics]) for k in SCALARS}
        for key in ARRAYS:
            entry[key] = np.mean([m[key] for m in metrics], axis=0)
        entry["state_rms"] = {
            k: estimate([m["state_rms"][k] for m in metrics])
            for k in ["awake", "sleep", "transition"]
        }
        entry["arms"] = {}
        for arm in ["A", "C", "A_native"]:
            signals = [m["arms"][arm] for m in metrics]
            events = [s["events"] for s in signals]
            summary = {
                key: estimate([np.mean([e[key] for e in ev]) for ev in events]) for key in EVENT
            }
            summary["ranks"] = {
                k: estimate([s["rank"][k] for s in signals]) for k in signals[0]["rank"]
            }
            summary["mixture_rms"] = estimate([s["rms"] for s in signals])
            summary["maximum_r"] = max(s["near"] for s in signals)
            summary["mean_shape"] = np.mean([e["normalized"] for ev in events for e in ev], axis=0)
            summary["repeatability"] = np.mean(summary["mean_shape"] ** 2) / np.mean(
                [(e["normalized"] - summary["mean_shape"]) ** 2 for ev in events for e in ev]
            )
            desc = np.array([e["descriptor"] for ev in events for e in ev])
            ids = np.repeat(np.arange(len(rows)), 4)
            distances = cdist(desc, desc)
            same = ids[:, None] == ids
            between = np.where(same, np.inf, distances)
            summary["nearest"] = estimate(between.min(1).reshape(-1, 4).mean(1))
            summary["within"] = estimate((distances * same).sum(1).reshape(-1, 4).mean(1) / 3)
            summary["between"] = estimate(
                (distances * ~same).sum(1).reshape(-1, 4).mean(1) / (len(ids) - 4)
            )
            summary["dtw"] = [
                dtw(events[i][0]["full_trace"], events[i + 1][0]["full_trace"]) for i in range(12)
            ]
            summary["descriptors"] = desc[::4]
            entry["arms"][arm] = summary
            table_rows.append(
                {
                    "stage": stage,
                    "background": family,
                    "arm": arm,
                    "anatomies": len(rows),
                    "positive": len(rows) * 4,
                    "negative": len(rows) * 4,
                    "status": "morphology only"
                    if family == "BG4"
                    else "invariance control"
                    if family.startswith("BG3")
                    else "synthetic engineering",
                    "paired": arm == "C"
                    and family in ["BG0", "BG1", "BG2", "BG2-flat", "BG2-local", "BG2-noburst"],
                    "human": "unavailable for nominal crops",
                    "cost_s_parent": np.mean([r["seconds"] for r in rows]),
                    **{k: entry[k]["mean"] for k in SCALARS},
                    **{k: summary[k]["mean"] for k in EVENT},
                    **{k + "_rank": v["mean"] for k, v in summary["ranks"].items()},
                    "nearest": summary["nearest"]["mean"],
                    "dtw": np.mean(summary["dtw"]),
                }
            )
        entry["coverage_C_to_A"] = cover(
            entry["arms"]["C"]["descriptors"], entry["arms"]["A"]["descriptors"]
        )
        entry["coverage_A_to_C"] = cover(
            entry["arms"]["A"]["descriptors"], entry["arms"]["C"]["descriptors"]
        )
        if family.startswith("BG3"):
            entry["surrogate"] = {
                k: max(m["parameters"][k] for m in metrics) for k in metrics[0]["parameters"]
            }
            base = result["BG" + family[-1]]
            entry["processed_psd_relative_change"] = np.linalg.norm(
                entry["psd"] - base["psd"]
            ) / np.linalg.norm(base["psd"])
        result[family] = entry
    for key in ["BG2", "BG2-flat", "BG2-local", "BG2-noburst"]:
        if key in result and "BG1" in result:
            result[key]["vs_BG1"] = {
                k: estimate(np.array(result[key][k]["values"]) - result["BG1"][k]["values"])
                for k in ["variation", "rank", "occupancy", "energy_cv", "mean_coherence"]
            }
    return result, table_rows


def stage(name, ids, p, families):
    check()
    start = time.perf_counter()
    path = REPORT / (name + "_metrics.json")
    if path.exists():
        raise FileExistsError(path)
    rows = []
    for a in ids:
        data = summarize_parent(a, p, families, name)
        rows.append(data)
        if len(rows) % 5 == 0:
            print(name, len(rows), flush=True)
    assert len({r["geometry"] for r in rows}) == len(rows)
    for k in families:
        for arm in ["A", "C"]:
            assert len({r["families"][k]["arms"][arm]["digest"] for r in rows}) == len(rows)
    result, summary = group(rows, name)
    dump(path, result)
    table(REPORT / (name + "_scorecard.csv"), summary)
    note(
        name,
        "complete",
        start,
        [path, REPORT / (name + "_scorecard.csv")],
        n=len(rows),
        max_error_uv=max(r["integrity"]["max_error_uv"] for r in rows),
        peak_bytes=max(r["memory"] for r in rows),
        families=families,
    )
    return result


def choose(result):
    bg = result["BG2"]
    ref = result["BG0"]
    edge = bg["arms"]["C"]["ranks"]["edge"]["mean"]
    baseline = ref["arms"]["C"]["ranks"]["edge"]["mean"]
    good = (
        bg["variation"]["mean"] > result["BG1"]["variation"]["mean"]
        and 0.35 <= edge <= 0.65
        and abs(edge - baseline) <= 0.1
    )
    return "BG2" if good else "BG0"


if __name__ == "__main__":
    stage("development", range(24), 0, FAMILIES)
