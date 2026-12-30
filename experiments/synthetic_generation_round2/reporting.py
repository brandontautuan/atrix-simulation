"""Compact comparison tables from frozen results and synthetic checkpoints."""

import csv
import json
import time
from collections import defaultdict

import numpy as np
from base import OLD, REPORT, RUN, check, dump, note, table
from metrics import estimate


def load(path):
    return json.loads(path.read_text())


def arm_comparisons():
    rows = []
    for stage in ["development", "validation", "test"]:
        with (REPORT / (stage + "_scorecard.csv")).open() as f:
            rows.extend(csv.DictReader(f))
    for variant, status in [
        ("BG5", "deferred: no calibrated complementary mechanism"),
        ("B", "blocked: real donor"),
        ("D", "blocked: real donor"),
        ("BG4 central", "failed: 5.75% burn-in sensitivity"),
    ]:
        rows.append(
            {
                "stage": "development",
                "background": variant,
                "status": status,
                "human": "unavailable",
            }
        )
    for variant, status in [
        ("BG0", "pilot frozen control"),
        ("BG1", "paired research only"),
        ("BG2", "engineering only"),
    ]:
        rows.append(
            {
                "stage": "paired",
                "background": variant,
                "arm": "C",
                "status": status,
                "human": "legacy aggregate only",
                "paired": True,
                "anatomies": 5,
            }
        )
    table(REPORT / "candidate_scorecard.csv", rows)


def diagnostics():
    out = {}
    for stage in ["development", "validation", "test"]:
        stats = load(REPORT / (stage + "_metrics.json"))
        k = stats["BG2"]
        delta = {}
        for field in ["peak_uv", "contrast_db", "width_ms", "extent", "local_sharpness", "weak"]:
            a = np.asarray(k["arms"]["A"][field]["values"])
            b = np.asarray(k["arms"]["C"][field]["values"])
            delta[field] = estimate(b - a)
        out[stage] = {
            "C_minus_A": delta,
            "BG2": {n: k[n] for n in ["variation", "rank", "slope", "occupancy", "rms"]},
            "edge_rank": k["arms"]["C"]["ranks"]["edge"],
        }
        if "BG0" in stats:
            out[stage]["BG2_minus_BG0"] = {
                field: estimate(np.asarray(k[field]["values"]) - stats["BG0"][field]["values"])
                for field in ["variation", "rank", "slope", "occupancy", "rms", "energy_cv"]
            }
    dump(REPORT / "deltas.json", out)
    print("Development contrast delta", out["development"]["C_minus_A"]["contrast_db"]["mean"])


def timing():
    data = defaultdict(list)
    for path in sorted((RUN / "metrics/development").glob("V*.json")):
        values = load(path)
        for name, x in values["families"].items():
            data[name].append(x["measure_s"])
    result = [
        {"family": k, "mean_descriptor_s": np.mean(values), "n": len(values)}
        for k, values in data.items()
    ]
    table(REPORT / "measurement_costs.csv", result)


def snapshots():
    path = RUN / "metrics/development"
    rows = []
    for file in sorted(path.glob("V*.json")):
        d = load(file)
        for name, m in d["families"].items():
            for arm in ["A", "C"]:
                events = m["arms"][arm]["events"]
                for block, ev in zip([b for b in d["blocks"] if b["target"]], events, strict=True):
                    rows.append(
                        {
                            "anatomy": d["a"],
                            "arm": arm,
                            "family": name,
                            "block": block["index"],
                            "site": ev["channel"],
                            "kind": block["kind"],
                            "state": block["state"],
                            "width_ms": ev["width_ms"],
                            "peak_uv": ev["peak_uv"],
                            "contrast": ev["contrast_db"],
                            "peak_s": ev["peak_s"],
                            "center_s": block["center_s"],
                        }
                    )
    table(REPORT / "event_metrics.csv", rows)
    profiles = defaultdict(list)
    for row in rows:
        if row["family"] != "BG2":
            continue
        for key, level in [
            ("state", row["state"]),
            ("kind", row["kind"]),
            ("timing", str(np.digitize(row["peak_s"], [0.6, 1.0, 1.4]))),
        ]:
            profiles[(row["arm"], key, level)].append(row)
    summary = []
    for (arm, key, level), values in profiles.items():
        ids = sorted({v["anatomy"] for v in values})
        for metric in ["contrast", "width_ms", "peak_uv"]:
            mean = estimate(
                [np.mean([v[metric] for v in values if v["anatomy"] == a]) for a in ids]
            )
            summary.append(
                {
                    "arm": arm,
                    "group": key,
                    "level": level,
                    "n": len(ids),
                    "metric": metric,
                    "mean": mean["mean"],
                    "lower": mean["ci95"][0],
                    "upper": mean["ci95"][1],
                }
            )
    table(REPORT / "event_strata.csv", summary)


def paired_summary():
    new = load(REPORT / "paired.json")
    old = load(OLD / "physiology.json")["arms"]
    keys = [
        "cross.abs_corr",
        "cross.excess_over_shuffle",
        "cross.residual_excess",
        "spike.scalp_contrast_db",
    ]
    rows = []
    for name in ["original", "propagation", "regional", "weak", "bank90", "BG1", "BG2"]:
        for mode in ["full", "matched", "matched713"]:
            data = old[name]["results"][mode] if name in old else new[name]["metrics"][mode]
            gate = (
                old[name]["gate"][mode] if name in old else new[name]["historical_thresholds"][mode]
            )
            for k in keys:
                v = data[k]
                rows.append(
                    {
                        "arm": name,
                        "mode": mode,
                        "metric": k,
                        "human": v["human"],
                        "estimate": v["median"],
                        "gap": v["median"] - v["human"],
                        "lower": v["ci95"][0],
                        "upper": v["ci95"][1],
                        "joint": gate["joint_passes"],
                        "passed": gate["passed"],
                        "reference": "saved Koessler development metrics",
                    }
                )
    table(REPORT / "paired_comparison.csv", rows)


def main():
    check()
    start = time.perf_counter()
    arm_comparisons()
    diagnostics()
    timing()
    snapshots()
    paired_summary()
    files = [
        REPORT / n
        for n in [
            "candidate_scorecard.csv",
            "deltas.json",
            "measurement_costs.csv",
            "event_metrics.csv",
            "event_strata.csv",
            "paired_comparison.csv",
        ]
    ]
    note("7-comparisons", "complete", start, files)
    print("Completed", len(files), "tables and diagnostics")


if __name__ == "__main__":
    main()
