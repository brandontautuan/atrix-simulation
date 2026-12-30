"""Matched 2 s development factorial, using frozen event banks and synthetic artifacts."""

import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from estimators import align_native, mismatch_pairs, null_stats, power, trial_stats
from scipy import signal
from scipy.signal.windows import tukey
from shared import (
    LIMIT,
    PLAN,
    PORT,
    REPORT,
    RUN,
    check,
    dump,
    fingerprint,
    read,
    record,
    stats,
    table,
)

from atrix.simulate import colored, standardize
from atrix.study_data import bipolar
from atrix.study_metrics import prep


def regional(seed, n, hz):
    """Same colored, alpha and common inputs as original regional, on fixed corpus sources."""
    from base import rng

    a, p = seed
    r = rng(a, p, 720)
    x = colored(r, (35, n), hz, 1.5)
    oscillations = signal.sosfiltfilt(
        signal.butter(3, [9, 11], fs=hz, btype="bandpass", output="sos"), r.normal(size=(24, n))
    )
    return x, oscillations, colored(r, (1, n), hz, 1.5)


def packets(a, p, hz):
    from base import rng

    result = np.zeros((35, 32 * hz))
    for second in range(32):
        r = rng(a, p, 701, second)
        t = np.arange(hz) / hz
        for j in r.choice(11, r.integers(2, 6), replace=False):
            frequency = r.uniform(9, 18)
            phase = r.uniform(-np.pi, np.pi)
            center = r.uniform(0.2, 0.8)
            sigma = r.uniform(0.09, 0.2)
            amp = r.uniform(35, 100)
            result[j, second * hz : (second + 1) * hz] = (
                amp
                * np.cos(2 * np.pi * frequency * (t - center) + phase)
                * np.exp(-0.5 * ((t - center) / sigma) ** 2)
                * tukey(hz, 0.15)
            )
    return result


def original(a, p, d):
    from components import car, process
    from engine import anatomy, slices

    head, lead, _, _ = anatomy(a)
    x, osc, common = regional((a, p), 16000, 500)
    radial = head[4][11:] / np.linalg.norm(head[4][11:], axis=1, keepdims=True)
    x[11:] += standardize(osc) * 0.25 * np.maximum(0, -radial[:, 1, None])
    x += 0.1 * common
    x = standardize(x) * np.r_[[12, 12, 12, 10, 9, 8, 7, 10, 9, 8, 7], np.full(24, 22.0)][:, None]
    x += packets(a, p, 500)
    src = d["data"]["BG2"]["latent"]
    scalp = car(lead[0] @ x) + src["noise"]
    depth = car(lead[1] @ x) + src["depth_noise"]
    bg = scalp.reshape(19, 8, 2000).transpose(1, 0, 2) + d["artifact_native"]
    db = depth.reshape(len(depth), 8, 2000).transpose(1, 0, 2)
    starts = [b["start"] for b in d["meta"]["blocks"]]
    return bg, db, slices(process(bg), starts)


def centered(x):
    data = prep(x, 500, False)
    return data - data.mean(-1, keepdims=True)


def get_parent(a, p, item):
    from engine import build
    from engine import fingerprint as digest

    d = build(a, p, ["BG2"])
    y = d["data"]["BG2"]
    arrays = y["arrays"]
    if digest(arrays) != item["signal"]:
        raise ValueError(f"Replay error {a} {p}")
    blocks = d["meta"]["blocks"]
    pos = np.array([b["target"] for b in blocks])
    idx = np.flatnonzero(pos)
    neg = np.flatnonzero(~pos)
    order = np.argsort([blocks[k]["slot"] for k in idx])
    idx = idx[order]
    neg = neg[np.argsort([blocks[k]["slot"] for k in neg])]
    markers = np.array([b["center"] for b in blocks])
    bg, db, ref = original(a, p, d)
    native = y["native"]
    depth = y["latent"]["depth"].reshape(len(db[0]), 8, 2000).transpose(1, 0, 2)
    names = d["meta"]["depth_names"]
    ev = {
        k: centered(align_native(v, markers))
        for k, v in d["event_native"].items()
        if k in ["C", "A", "depth"]
    }
    ev["depth"] = bipolar(ev["depth"], names)[0]
    sources = {}
    for arm, background, local, component in [
        ("R", bg, db, ref),
        ("BG2", native, depth, arrays["background"]),
    ]:
        x = centered(align_native(background, markers))
        z = bipolar(centered(align_native(local, markers)), names)[0]
        assert not np.any(ev["depth"][neg]) and not np.any(ev["C"][neg])
        sources[arm] = {
            "scalp": x[idx],
            "depth": z[idx],
            "negative_eeg": x[neg],
            "negative_depth": z[neg],
            "crop": component[idx],
        }
        for event in "AC":
            event_native = d["event_native"][event]
            full = centered(align_native(background + event_native, markers))
            assert np.max(abs(full - x - ev[event])) < LIMIT
            sources[arm][event + "_full"] = full[idx]
        assert (
            np.max(
                abs(
                    centered(align_native(local + d["event_native"]["depth"], markers))[:, 0]
                    - centered(align_native(local, markers))[:, 0]
                    - centered(align_native(d["event_native"]["depth"], markers))[:, 0]
                )
            )
            < LIMIT
        )
    event_rows = []
    for i, j in enumerate(idx):
        b = blocks[j]
        orig = item["windows"][j]
        assert all(
            fingerprint(arrays[k][j]) == h for k, h in zip("AC", orig["hashes"], strict=True)
        )
        row = {
            "anatomy": a,
            "parent": p,
            "slot": i,
            "state": b["state"],
            "kind": b["kind"],
            "cluster": bool(b["gap"]),
            "position_s": b["center_s"],
            "peak_s": orig["peak"]["C"] / 200,
            "margin": min(b["support"][0] - b["start"], b["start"] + 1000 - b["support"][1]) / 500,
        }
        for k in "AC":
            x = arrays[k + "_event"][j]
            t = int(abs(x).argmax() % 400)
            sl = slice(t - 10, t + 11)
            evpower = np.mean(x[:, sl] ** 2)
            row[k + "_event_power"] = evpower
            bgpowers = []
            for fam in sources:
                g = sources[fam]["crop"][i]
                power_bg = np.mean(g[:, sl] ** 2)
                bgpowers.append(power_bg)
                row[fam + "_" + k + "_contrast"] = 10 * np.log10(1 + evpower / power_bg)
                row[fam + "_" + k + "_bg_power"] = power_bg
                row[fam + "_" + k + "_mixture_power"] = np.mean((x[:, sl] + g[:, sl]) ** 2)
            if k == "C":
                row["weak"] = bool(10 * np.log10(1 + evpower / np.mean(bgpowers)) <= 1)
        event_rows.append(row)
    return sources, {k: v[idx] for k, v in ev.items()}, event_rows


def swaps(x, y, g, h, groups):
    pairs = mismatch_pairs(groups, 795)
    if len(pairs) < 2:
        return {}
    i, j = pairs.T
    results = {}
    for label, a, b in [
        ("original", x[i] + g[i], y[i] + h[i]),
        ("exchanged", x[i] + g[j], y[i] + h[j]),
        ("depth_only", x[i] + g[i], y[i] + h[j]),
    ]:
        result = trial_stats(a, b)
        results.update({label + "." + k: v for k, v in result.items()})
    return results


def one_anatomy(a):
    dest = RUN / "checkpoint" / f"V{a:03d}.json"
    if dest.is_file():
        d = read(dest)
        assert d["anatomy"] == a and d["plan"] == fingerprint(
            np.array(list(PLAN["version"].encode()))
        )
        return d
    start = time.perf_counter()
    shard = read(PORT / "manifest/corpus" / f"V{a:03d}.json")
    inputs = []
    for p, item in enumerate(shard["parents"]):
        inputs.append(get_parent(a, p, item))
    rows = [r for _, _, events in inputs for r in events]
    groups = [(r["state"], r["weak"]) for r in rows]
    # Sleep slots can occur twice. Use slot as an additional stratum to prevent siblings.
    groups = [(*k, r["slot"]) for k, r in zip(groups, rows, strict=True)]
    for i, j in mismatch_pairs(groups):
        assert rows[i]["parent"] != rows[j]["parent"]
    x, y = [np.concatenate([v[1][k] for v in inputs]) for k in ("C", "depth")]
    output = {}
    sub = {}
    for family in ["R", "BG2"]:
        source = {
            k: np.concatenate([v[0][family][k] for v in inputs])
            for k in ["scalp", "depth", "negative_eeg", "negative_depth", "C_full", "A_full"]
        }
        g, h = source["scalp"], source["depth"]
        a1, b1 = source["C_full"], y + h
        metrics = trial_stats(a1, b1)
        metrics.update({"bg." + k: v for k, v in trial_stats(g, h).items()})
        metrics.update(
            {
                "negative." + k: v
                for k, v in trial_stats(source["negative_eeg"], source["negative_depth"]).items()
            }
        )
        metrics.update({"mismatch." + k: v for k, v in null_stats(a1, b1, groups).items()})
        metrics.update({"swap." + k: v for k, v in swaps(x, y, g, h, groups).items()})
        pair_metrics = [trial_stats(a1[i : i + 4], b1[i : i + 4]) for i in range(0, len(a1), 4)]
        metrics.update(
            {"parent." + k: np.mean([q[k] for q in pair_metrics]) for k in pair_metrics[0]}
        )
        for arm in "AC":
            metrics[arm + ".contrast"] = np.mean(
                [r[family + "_" + arm + "_contrast"] for r in rows]
            )
            metrics[arm + ".event_power"] = np.mean([r[arm + "_event_power"] for r in rows])
            metrics[arm + ".bg_power"] = np.mean(
                [r[family + "_" + arm + "_bg_power"] for r in rows]
            )
            metrics[arm + ".total_power"] = np.mean(
                [r[family + "_" + arm + "_mixture_power"] for r in rows]
            )
            metrics[arm + ".interference"] = (
                metrics[arm + ".total_power"]
                - metrics[arm + ".event_power"]
                - metrics[arm + ".bg_power"]
            )
        metrics["C.interior_contrast"] = np.mean(
            [r[family + "_C_contrast"] for r in rows if r["margin"] > 0.05]
        )
        metrics["C.interior_n"] = sum(r["margin"] > 0.05 for r in rows)
        for k, val in power(b1, y, h, True, np.argmax(abs(y[:, :, 100]), axis=1))[0].items():
            metrics["depth." + k] = np.mean(val)
        metrics["scalp.energy"] = np.mean(g**2)
        metrics["depth.energy"] = np.mean(h**2)
        output[family] = metrics
        classes = {
            "weak": [r["weak"] for r in rows],
            "strong": [not r["weak"] for r in rows],
            "cluster": [r["cluster"] for r in rows],
            "isolated": [not r["cluster"] for r in rows],
            "artifact": [r["kind"] != "clean" for r in rows],
            "clean": [r["kind"] == "clean" for r in rows],
            **{s: [r["state"] == s for r in rows] for s in ["awake", "sleep", "transition"]},
        }
        sub[family] = {}
        for name, mask in classes.items():
            k = np.flatnonzero(mask)
            if len(k) < 4:
                continue
            vals = trial_stats(a1[k], b1[k])
            vals["contrast"] = np.mean([rows[i][family + "_C_contrast"] for i in k])
            vals["n"] = len(k)
            sub[family][name] = vals
    out = {
        "anatomy": a,
        "plan": fingerprint(np.array(list(PLAN["version"].encode()))),
        "seconds": time.perf_counter() - start,
        "focus": np.linalg.norm(shard["focus"]) / shard["radius"],
        "values": output,
        "strata": sub,
        "n": len(rows),
        "cluster_n": sum(r["cluster"] for r in rows),
        "matched": len(mismatch_pairs(groups)),
        "nuisance_count": sum(r["kind"] != "clean" for r in rows),
    }
    dump(dest, out)
    print("Development", a, round(out["seconds"], 1), flush=True)
    return out


def main():
    check()
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(one_anatomy, range(24)))
    table(
        REPORT / "cohort_anatomies.csv",
        [
            {"anatomy": r["anatomy"], "focus": r["focus"], "arm": arm, **values}
            for r in rows
            for arm, values in r["values"].items()
        ],
    )
    diffs = {}
    for k in rows[0]["values"]["R"]:
        first = np.array([r["values"]["BG2"][k] for r in rows])
        second = np.array([r["values"]["R"][k] for r in rows])
        diffs[k] = {"R": stats(second), "BG2": stats(first), "delta": stats(first - second)}
    interaction = np.array(
        [
            r["values"]["BG2"]["C.contrast"]
            - r["values"]["R"]["C.contrast"]
            - r["values"]["BG2"]["A.contrast"]
            + r["values"]["R"]["A.contrast"]
            for r in rows
        ]
    )
    strata = {}
    for name in rows[0]["strata"]["R"]:
        group = [r for r in rows if name in r["strata"]["R"]]
        keys = group[0]["strata"]["R"][name]
        strata[name] = {
            "anatomies": len(group),
            "n": sum(r["strata"]["R"][name]["n"] for r in group),
            "delta": {
                k: stats([r["strata"]["BG2"][name][k] - r["strata"]["R"][name][k] for r in group])
                for k in keys
                if k != "n"
            },
        }
    for name, group in [
        ("deep", [r for r in rows if r["focus"] < 0.55]),
        ("superficial", [r for r in rows if r["focus"] >= 0.55]),
    ]:
        strata[name] = {
            "anatomies": len(group),
            "n": sum(r["n"] for r in group),
            "delta": {
                k: stats([r["values"]["BG2"][k] - r["values"]["R"][k] for r in group])
                for k in ["C.contrast", "cross.residual_excess"]
            },
        }
    out = {
        "contrasts": diffs,
        "interaction": stats(interaction),
        "strata": strata,
        "n": sum(r["n"] for r in rows),
        "mismatches": sum(r["matched"] for r in rows) * 12,
        "cluster_n": sum(r["cluster_n"] for r in rows),
        "seconds": time.perf_counter() - start,
    }
    dump(REPORT / "cohort.json", out)
    record(
        "cohort",
        {
            "seconds": out["seconds"],
            "parents": 1008,
            "positives": out["n"],
            "mismatches": out["mismatches"],
        },
    )
    print("Completed", out["n"], out["mismatches"])


if __name__ == "__main__":
    main()
