"""Exact legacy simulation and frozen aggregate scoring. Numerical helpers only."""

import time
from collections import defaultdict
from copy import deepcopy

import numpy as np
from estimators import power, trial_stats
from scipy.signal.windows import tukey
from shared import (
    GATE,
    LIMIT,
    PLAN,
    REPORT,
    ROOT,
    TOL,
    archive,
    check,
    dump,
    read,
    record,
    stats,
    table,
)

from atrix.study_data import bipolar, from_pair
from atrix.study_metrics import analyze, prep


def core():
    from physiology import helpers

    return helpers()


def source_fields(c, config):
    from backgrounds import dynamics

    pair = c.variant(c.configured(config, c.SETTINGS["propagation"]), regional=True)
    truth = pair.truth
    hz = config["source_hz"]
    n = 32 * hz
    ix = np.r_[np.arange(11), np.arange(len(truth["source_nam"]) - 24, len(truth["source_nam"]))]
    assert not np.any(truth["event_nam"][ix])
    fields = dynamics(config["seed"], 0, np.ones(n), np.zeros((35, n)), hz)
    regional = truth["background_nam"]
    parts = {"R": regional, "R_no_packets": regional - truth["packets_nam"]}
    for name in ["BG2", "BG2-noburst", "BG2-local"]:
        f = np.zeros_like(regional)
        f[ix] = fields[name]["activity"]
        parts[name] = f
    return pair, parts


def project(pair, activity):
    q = deepcopy(pair)
    t = q.truth
    t["background_nam"] = activity
    t["source_nam"] = activity + t["event_nam"]
    for key in ("eeg", "seeg"):
        lead = t[key + "_gain_uv_per_nam"]
        assert np.array_equal(lead @ t["event_nam"], t[key + "_event_uv"])
        t[key + "_clean_uv"] = lead @ t["source_nam"]
        getattr(q, key).data = t[key + "_clean_uv"] + t[key + "_noise_uv"]
        assert (
            np.max(
                abs(
                    getattr(q, key).data
                    - t[key + "_event_uv"]
                    - lead @ activity
                    - t[key + "_noise_uv"]
                )
            )
            < LIMIT
        )
    return q


def components(pair, montage):
    t = pair.truth
    hz = pair.eeg.hz

    def convert(x):
        return x.reshape(len(x), -1, hz).transpose(1, 0, 2)

    def transform(x):
        y = prep(x, hz, False)
        return y - y.mean(-1, keepdims=True)

    selected = [pair.eeg.names.index(name) for name in montage]
    out = {}
    for key in ("eeg", "seeg"):
        x = convert(t[key + "_event_uv"])
        z = convert(getattr(pair, key).data - t[key + "_event_uv"])
        if key == "eeg":
            x, z = x[:, selected], z[:, selected]
            x -= x.mean(axis=1, keepdims=True)
            z -= z.mean(axis=1, keepdims=True)
        else:
            x = bipolar(x, pair.seeg.names)[0]
            z = bipolar(z, pair.seeg.names)[0]
        out[key] = (transform(x), transform(z))
    return out


def analytic(pair, seed):
    # One scalp-only projection per trial, matched to C in the full sensor array.
    n = pair.eeg.hz
    sites = np.array(pair.truth["scalp_xyz_mm"])
    sites = sites / np.linalg.norm(sites, axis=1, keepdims=True)
    all_events = []
    for i in range(32):
        rng = np.random.default_rng([seed, i, 368])
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        distance = np.arccos(np.clip(sites @ axis, -1, 1))
        spatial = np.exp(-0.5 * (distance / rng.uniform(0.28, 1.2)) ** 2)
        spatial -= spatial.mean()
        sigma = rng.uniform(0.007, 0.019)
        delay = rng.uniform(0.045, 0.105)
        tail = rng.uniform(0.15, 0.55)
        t = (np.arange(n) - n // 2) / n
        pulse = np.exp(-0.5 * (t / sigma) ** 2) - tail * np.exp(-0.5 * ((t - delay) / 0.036) ** 2)
        pulse *= tukey(n, 0.15) * rng.choice([-1, 1])
        all_events.append(spatial[:, None] * pulse)
    x = prep(np.array(all_events), n, False)
    x -= x.mean(axis=2, keepdims=True)
    ev = pair.truth["eeg_event_uv"].reshape(len(sites), 32, n).transpose(1, 0, 2)
    c = prep(ev, n, False)
    c -= c.mean(axis=2, keepdims=True)
    x *= np.max(abs(c), axis=(1, 2))[:, None, None] / np.max(abs(x), axis=(1, 2))[:, None, None]
    return x


def evaluate(c, pair, run, arm, montage, analytic_event, indices):
    rec = from_pair(pair, "spikes", run)
    metrics, _, arrays = analyze(rec, True, montage)
    a, b = arrays["eeg"], arrays["seeg"]
    metrics.update(c.paired(a, b))
    new = trial_stats(a, b)
    check_error = max(abs(v - metrics[k]) for k, v in new.items())
    assert check_error < 1e-11
    sources = components(pair, montage)
    x, g = sources["eeg"]
    y, h = sources["seeg"]
    error = max(np.max(abs(a - x - g)), np.max(abs(b - y - h)))
    assert error < LIMIT
    values = {"max_error_uv": error, "score_delta": check_error}
    for label, parts in [("eeg", (a, x, g)), ("depth", (b, y, h))]:
        item, q = power(*parts, depth=label == "depth", index=indices if label == "depth" else None)
        for k, v in item.items():
            values[label + "." + k] = np.mean(v)
        values[label + ".contrast_db"] = np.median(q)
    assert abs(values["eeg.contrast_db"] - metrics["spike.scalp_contrast_db"]) < 1e-11
    for tag, e, d in [("background", g, h), ("event", x, y)]:
        values.update({tag + "." + k: v for k, v in trial_stats(e, d).items()})
    aa = analytic_event[:, [rec.scalp.index(n) for n in montage]]
    aa -= aa.mean(1, keepdims=True)
    values["A.contrast_db"] = np.median(power(aa + g, aa, g)[1])
    values["A.event_power"] = np.mean(aa[:, :, 95:106] ** 2)
    values["C.event_power"] = np.mean(x[:, :, 95:106] ** 2)
    values["depth.actual_contrast_db"] = metrics["spike.depth_contrast_db"]
    return metrics, values, a, b


def aggregate(rows):
    values = defaultdict(list)
    for x in rows:
        values[x["anatomy"]].append(x["metrics"])
    return {
        k: np.array([np.mean([r[k] for r in v]) for _, v in sorted(values.items())])
        for k in rows[0]["metrics"]
    }


def matched_draws(c, rows):
    # Preserve exact 713 order: seed, anatomy, montage, 40 draws.
    rng = np.random.default_rng(713)
    groups = defaultdict(list)
    for r in rows:
        x, y = r["arrays"]
        draws = []
        for _ in range(40):
            t = rng.choice(32, 32, replace=False)
            channels = rng.choice(14, 14, replace=False)
            draws.append(c.native_stats(x[t], y[t][:, channels]))
        groups[r["anatomy"]].append(draws)
    return {
        k: np.array(
            [
                np.mean([[d[k] for d in draw] for draw in v], axis=0)
                for _, v in sorted(groups.items())
            ]
        )
        for k in draws[0]
    }


def run():
    check()
    start = time.perf_counter()
    c = core()
    montages = PLAN["montages"]
    previous = archive()
    rows = defaultdict(list)
    details = []
    draws_by_arm = {}
    for seed in c.PLAN["seeds"]:
        for config in c.study_configs(c.PLAN, c.PATH, seed, True):
            pair, conditions = source_fields(c, config)
            aa = analytic(pair, config["seed"])
            for arm, field in conditions.items():
                q = pair if arm == "R" else project(pair, field)
                for j, m in enumerate(montages):
                    ref = from_pair(pair, "spikes", seed)
                    depth = analyze(ref, True, m)[2]["seeg"]
                    idx = np.argmax(abs(depth[:, :, 100]), axis=1)
                    scores, diag, x, y = evaluate(c, q, seed, arm, m, aa, idx)
                    record_id = {
                        "anatomy": config["subject"],
                        "seed": seed,
                        "montage": j,
                        "arm": arm,
                    }
                    rows[arm].append({**record_id, "metrics": scores, "arrays": (x, y)})
                    details.append({**record_id, **scores, **diag})
            print("Legacy", seed, config["subject"], flush=True)
    for arm in ["R", "BG2"]:
        draws_by_arm[arm] = matched_draws(c, rows[arm])
    out = {}
    recomputed = {}
    gates = {}
    table(REPORT / "legacy_runs.csv", details)
    for arm, vals in rows.items():
        per = aggregate(vals)
        out[arm] = {k: {"values": v, **stats(v, True)} for k, v in per.items()}
        if arm not in previous:
            continue
        for mode in ["full", "matched", "matched713"]:
            reference_metrics = previous[arm][mode]
            values = per if mode != "matched713" else draws_by_arm[arm]
            result = {}
            for k, reference_value in reference_metrics.items():
                val = values[k]
                calc = np.median(val) if mode != "matched713" else np.median(np.median(val, axis=0))
                actual = val if mode != "matched713" else np.median(val, axis=1)
                error = max(
                    abs(calc - reference_value["median"]),
                    np.max(abs(actual - reference_value["values"])),
                )
                if error > TOL:
                    raise ValueError(f"Historical mismatch {arm} {k} {mode}: {error}")
                result[k] = {
                    "median": calc,
                    "max_abs_error": error,
                    "values": actual,
                    "human": reference_value["human"],
                    "ci95": reference_value["ci95"],
                    "human_ci95": reference_value["human_ci95"],
                    "gap": calc - reference_value["human"],
                    "ratio": reference_value["ratio"],
                }
            recomputed[arm + "_" + mode] = result
            checks = {k: abs(result[k]["gap"]) <= v for k, v in GATE["criteria"].items()}
            joint = {k: result[k]["ratio"] for k in GATE["joint_metrics"]}
            n = sum(
                v is not None and v <= GATE["maximum_wasserstein_over_real_pair_median"]
                for v in joint.values()
            )
            weak = read(ROOT / "reports/synthetic_generation/physiology.json")["arms"]["weak"][
                "results"
            ][mode]["spike.scalp_contrast_db"]["median"]
            lower = result["cross.residual_excess"]["ci95"][0]
            gates[arm + "_" + mode] = {
                "checks": checks,
                "joint_ratios": joint,
                "n": n,
                "weak_contrast": weak,
                "residual_lower": lower,
                "pass": bool(
                    all(checks.values())
                    and n >= GATE["minimum_joint_metrics"]
                    and lower > 0
                    and weak <= GATE["weak_max_contrast_db"]
                ),
            }
    rows_by_arm = defaultdict(list)
    for r in details:
        rows_by_arm[r["arm"]].append(
            {
                "anatomy": r["anatomy"],
                "metrics": {
                    k: v for k, v in r.items() if k not in ["anatomy", "arm", "montage", "seed"]
                },
            }
        )
    all_metrics = {arm: aggregate(v) for arm, v in rows_by_arm.items()}
    comparisons = {}
    for first, second in [
        ("BG2", "R"),
        ("R_no_packets", "R"),
        ("BG2-noburst", "BG2"),
        ("BG2-local", "BG2"),
    ]:
        a, b = all_metrics[first], all_metrics[second]
        comparisons[first + "-" + second] = {k: stats(v - b[k], True) for k, v in a.items()}
        comparisons[first + "-" + second]["interaction"] = stats(
            (a["eeg.contrast_db"] - a["A.contrast_db"])
            - (b["eeg.contrast_db"] - b["A.contrast_db"]),
            True,
        )
    table(
        REPORT / "legacy_anatomies.csv",
        [
            {"arm": arm, "anatomy": f"S{i + 1:02d}", **{k: x[i] for k, x in values.items()}}
            for arm, values in all_metrics.items()
            for i in range(5)
        ],
    )
    dump(
        REPORT / "legacy.json",
        {"historical_replay": recomputed, "gates": gates, "paired": comparisons, "anatomies": out},
    )
    record(
        "legacy",
        {
            "seconds": time.perf_counter() - start,
            "rows": len(details),
            "max_replay": max(
                v["max_abs_error"] for item in recomputed.values() for v in item.values()
            ),
            "max_scorer_difference": max(r["score_delta"] for r in details),
        },
    )
    print("Verified", len(details), "legacy conditions", gates["BG2_full"])


if __name__ == "__main__":
    run()
