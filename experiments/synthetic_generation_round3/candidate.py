"""One prespecified source-domain packet substitution. No individual human inputs."""

import time
from collections import Counter, defaultdict

import numpy as np
from legacy import aggregate, analytic, core, evaluate, matched_draws, project, source_fields
from scipy.stats import wasserstein_distance
from shared import (
    GATE,
    PLAN,
    PORT,
    REPORT,
    ROOT,
    archive,
    check,
    dump,
    fingerprint,
    read,
    record,
    sha,
    stats,
    table,
)

from atrix.study_data import from_pair
from atrix.study_metrics import analyze


def geometry(c, i):
    from generator import make_head
    from scipy.spatial.distance import cdist

    rng = np.random.default_rng([7013031, i])
    rejections = Counter()
    for _ in range(256):
        h, _sites, names, depth, xyz, axes = make_head(rng, rejections)
        if len(depth) == 16 and names[-1] == "R8" and names[7] == "L8":
            break
        rejections["shaft_count"] += 1
    else:
        raise ValueError("No two-shaft layout")
    assert cdist(xyz, depth).min() >= 5
    # Use a representative regional profile with new geometry and independent seeds.
    config = next(c.study_configs(c.PLAN, c.PATH, 8730100 + i, True))
    config["subject"] = f"V{700 + i}"
    config["seed"] = 8730100 + i
    h["scalp"] = c.PLAN["scalp"]
    h["contacts_mm"] = dict(zip(names, depth.tolist(), strict=True))
    h["jitter_mm"] = 0.0
    config["head"] = h
    config["background"]["radius_mm"] = h["radius_mm"] * 69 / 90
    for j, entry in enumerate(config["sources"] + config["local_sources"]):
        entry["xyz_mm"] = xyz[j].tolist()
        entry["direction"] = axes[j].tolist()
    return config, {
        "id": config["subject"],
        "seed": config["seed"],
        "geometry_seed": [7013031, i],
        "focus_mm": xyz[0],
        "head_radius_mm": h["radius_mm"],
        "skull_s_m": h["conductivity_s_m"][2],
        "contact_hash": fingerprint(depth),
        "geometry_hash": fingerprint(np.vstack([depth, xyz, axes])),
        "rejections": rejections,
    }


def change(fields, original):
    recurrent = fields["BG2"] - fields["BG2-noburst"]
    packets = original.truth["packets_nam"]
    energy = np.linalg.norm(recurrent)
    factor = energy / np.linalg.norm(packets)
    adjusted = packets * factor
    assert np.isclose(np.linalg.norm(adjusted), energy, rtol=1e-12)
    return fields["BG2-noburst"] + adjusted, factor


def assess(name, values, weak, mode):
    ref = archive()
    keys = [*GATE["criteria"], *GATE["joint_metrics"]]
    result = {}
    median = lambda v: np.median(np.median(v, axis=0)) if v.ndim == 2 else np.median(v)
    for k in keys:
        item = ref["BG2"][mode][k]
        data = values[k]
        raw = np.median(data, axis=1) if data.ndim == 2 else data
        center = median(data)
        ci = stats(raw, True)["ci95"]
        if data.ndim == 2:
            ids = np.random.default_rng(42).integers(len(data), size=(10000, len(data)))
            ci = np.percentile(np.median(np.median(data[ids], axis=1), axis=1), [2.5, 97.5])
        result[k] = {
            "estimate": center,
            "ci95": ci,
            "reference": item["human"],
            "gap": center - item["human"],
            "human_ci95": item["human_ci95"],
        }
        if k in GATE["criteria"]:
            result[k]["pass"] = bool(abs(center - item["human"]) <= GATE["criteria"][k])
        else:
            # Bound the unavailable human Wasserstein distance via archived control distances.
            bounds = []
            for anchor in ref.values():
                source = anchor[mode][k]
                scale = source["human_real_pair"]
                if scale <= 1e-10:
                    continue
                distance = wasserstein_distance(raw, source["values"]) / scale
                bounds.append([abs(source["ratio"] - distance), source["ratio"] + distance])
            low = max(v[0] for v in bounds)
            high = min(v[1] for v in bounds)
            assert low <= high + 1e-10
            result[k]["ratio_bounds"] = [low, high]
            result[k]["pass"] = True if high <= 1.5 else False if low > 1.5 else None
    n = sum(result[k]["pass"] is True for k in GATE["joint_metrics"])
    unknown = sum(result[k]["pass"] is None for k in GATE["joint_metrics"])
    lower = result["cross.residual_excess"]["ci95"][0]
    scalar = all(result[k]["pass"] for k in GATE["criteria"])
    eligible = scalar and lower > 0 and weak <= GATE["weak_max_contrast_db"] and n >= 5
    return {
        "metrics": result,
        "joint_known_passes": n,
        "joint_unknown": unknown,
        "weak_contrast": weak,
        "weak_pass": bool(weak <= 1),
        "residual_lower": lower,
        "pass": bool(eligible),
        "scope": "Direct human distributions unavailable. Existing aggregate distance bounds only.",
    }


def run():
    check()
    start = time.perf_counter()
    lock = read(REPORT / "candidate_lock.json")
    assert all(sha(ROOT / k) == h for k, h in lock["sha256"].items())
    assert not (REPORT / "confirmation.json").exists()
    c = core()
    rows = defaultdict(list)
    meta = []
    seen = set()
    known = set()
    for a in range(400):
        shard = read(PORT / "manifest/corpus" / f"V{a:03d}.json")
        known.add(fingerprint(np.array(shard["focus"])))
    for i in range(20):
        config, geometry_meta = geometry(c, i)
        assert (
            geometry_meta["geometry_hash"] not in seen
            and fingerprint(geometry_meta["focus_mm"]) not in known
        )
        seen.add(geometry_meta["geometry_hash"])
        pair, fields = source_fields(c, config)
        events = analytic(pair, config["seed"])
        changed, ratio = change(fields, pair)
        geometry_meta["source_energy_scale"] = ratio
        meta.append(geometry_meta)
        conditions = {"R": fields["R"], "BG2": fields["BG2"], "swap": changed}
        weak = c.variant(c.configured(config, c.SETTINGS["folded_recruitment"]), regional=True)
        for j, m in enumerate(PLAN["montages"]):
            fixed = analyze(from_pair(pair, "spikes", config["seed"]), True, m)[2]["seeg"]
            indices = np.argmax(abs(fixed[:, :, 100]), axis=1)
            for arm, field in conditions.items():
                q = project(pair, field)
                scores, diag, x, y = evaluate(c, q, config["seed"], arm, m, events, indices)
                rows[arm].append(
                    {"anatomy": config["subject"], "metrics": {**scores, **diag}, "arrays": (x, y)}
                )
            # Carry the original weak case forward, with no adjustment of its mechanism.
            weak_stats = analyze(from_pair(weak, "spikes", config["seed"]), True, m)[0]
            rows["weak"].append({"anatomy": config["subject"], "metrics": weak_stats})
        print("Fresh", i, flush=True)
    results = {}
    per = {}
    for name, raw in rows.items():
        per[name] = aggregate(raw)
    weak = np.median(per["weak"]["spike.scalp_contrast_db"])
    for name in ["R", "BG2", "swap"]:
        full = per[name]
        matched = matched_draws(c, rows[name])
        results[name] = {
            k: assess(name, v, weak, k)
            for k, v in [("full", full), ("matched", full), ("matched713", matched)]
        }
        print("Scored", name, flush=True)
    keys = [
        "cross.abs_corr",
        "cross.excess_over_shuffle",
        "cross.residual_excess",
        "spike.scalp_contrast_db",
        "eeg.center_background",
        "eeg.pre_background",
        "depth.center_background",
        "depth.pre_background",
        "A.contrast_db",
        "eeg.center_event",
        "depth.center_event",
        "cross.residual",
        "cross.residual_shifted",
    ]
    delta = {k: stats(per["swap"][k] - per["BG2"][k], True) for k in keys}
    ref = archive()["BG2"]["full"]
    improvement = {
        k: stats(abs(per["BG2"][k] - ref[k]["human"]) - abs(per["swap"][k] - ref[k]["human"]), True)
        for k in ["cross.residual_excess", "spike.scalp_contrast_db"]
    }
    for k in ["eeg.center_event", "depth.center_event"]:
        assert delta[k]["estimate"] == 0
    powers = {
        k: np.median(per["swap"][k]) / np.median(per["BG2"][k]) - 1
        for k in [
            "eeg.center_background",
            "eeg.pre_background",
            "depth.center_background",
            "depth.pre_background",
        ]
    }
    promote = (
        all(v["ci95"][0] > 0 for v in improvement.values())
        and all(abs(x) <= 0.1 for x in powers.values())
        and all(v["pass"] for v in results["swap"].values())
    )
    table(
        REPORT / "confirmation_anatomies.csv",
        [
            {"arm": name, "anatomy": meta[i]["id"], **{key: v[i] for key, v in values.items()}}
            for name, values in per.items()
            for i in range(20)
        ],
    )
    out = {
        "cases": meta,
        "gates": results,
        "delta": delta,
        "gap_improvement": improvement,
        "power_change": powers,
        "promote": bool(promote),
        "seconds": time.perf_counter() - start,
    }
    dump(REPORT / "confirmation.json", out)
    record("confirmation", {"seconds": out["seconds"], "n": len(meta), "promote": promote})
    print("Decision", promote, "gaps", improvement)


if __name__ == "__main__":
    run()
