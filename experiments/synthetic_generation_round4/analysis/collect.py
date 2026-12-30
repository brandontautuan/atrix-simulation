"""Aggregate matched heads without using the superseded per-head seed reset."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit4 import ARMS, GATE, MODES, OUT, PRIOR, RUN, X, Y, dump, read, rows, sha, table, validate
from candidate import assess

MEASURES = [
    "eeg.center_background",
    "eeg.pre_background",
    "depth.center_background",
    "depth.pre_background",
]


def collect():
    validate()
    heads = [read(RUN / f"V{700 + i}.json") for i in range(20)]
    assert all(
        h["id"] == f"V{700 + i}" and h["lock"] == sha(OUT / "lock.json")
        for i, h in enumerate(heads)
    )
    hashes = [x for h in heads for x in h["hashes"]]
    table(OUT / "hashes.csv", hashes)
    assert all(x["diagnostic_scalp"] == x["scalp"] for x in hashes)
    groups = {
        name: {k: np.array([h["values"][name][k] for h in heads]) for k in group}
        for name, group in heads[0]["values"].items()
        if not name.endswith("-draw")
    }
    previous = read(PRIOR / "confirmation.json")["gates"]
    weak = np.median(groups["weak"][X])
    assert weak == previous["BG2"]["full"]["weak_contrast"]
    corrected = read(OUT / "permutations.json")["gates"]
    corrected["clock11"] = read(OUT / "clock11.json")
    gates = {}
    raw = []
    for mode in MODES:
        for arm in ARMS:
            key = ("energy" if mode == "depth" else mode) + arm
            diag = groups[key + ("-sensor" if mode == "depth" else "-diag")]
            raw.extend(
                {
                    "anatomy": head["id"],
                    "mode": mode,
                    "arm": arm,
                    **{k: v[i] for k, v in diag.items()},
                }
                for i, head in enumerate(heads)
            )
            if mode == "depth":
                continue
            gates[key] = {m: assess(key, groups[key], weak, m) for m in ("full", "matched")}
            gates[key]["matched713"] = corrected[key]
    for key, old in [("native00", "BG2"), ("native11", "swap")]:
        for m, g in gates[key].items():
            ref = previous[old][m]
            for k, v in g["metrics"].items():
                assert np.isclose(v["estimate"], ref["metrics"][k]["estimate"], atol=1e-7, rtol=0)
                assert v["pass"] == ref["metrics"][k]["pass"]
            assert g["pass"] == ref["pass"]
    table(OUT / "matched_anatomies.csv", raw)
    dump(OUT / "gates.json", gates)
    dump(
        OUT / "execution.json",
        {
            "n": len(heads),
            "checkpoint_seconds": sum(h["seconds"] for h in heads),
            "permutation_seconds": read(OUT / "permutations.json")["seconds"],
            "corpus_seconds": read(OUT / "corpus_run.json")["seconds"],
            "verification": "All 20 exact endpoints. Reproduced gate decisions and estimates including corrected seed 713.",
        },
    )
    return gates, raw


def scorecard(gates, raw):
    records = []
    for key, results in gates.items():
        mode, arm = key[:-2], key[-2:]
        baseline = [r for r in raw if r["mode"] == mode and r["arm"] == "00"]
        treated = [r for r in raw if r["mode"] == mode and r["arm"] == arm]
        for name, g in results.items():
            for k, item in g["metrics"].items():
                joint = k in GATE["joint_metrics"]
                records.append(
                    {
                        "mode": mode,
                        "arm": arm,
                        "montage": name,
                        "measure": k,
                        "estimate": item["estimate"],
                        "reference": item["reference"],
                        "gap": item["gap"],
                        "lower": item["ci95"][0],
                        "upper": item["ci95"][1],
                        "ratio_bounds": item.get("ratio_bounds"),
                        "limit": 1.5 if joint else GATE["criteria"][k],
                        "passed": item["pass"] if item["pass"] is not None else "unknown",
                        "gate": g["pass"],
                    }
                )
            for k, limit in [("residual_lower", 0), ("weak_contrast", 1)]:
                records.append(
                    {
                        "mode": mode,
                        "arm": arm,
                        "montage": name,
                        "measure": k,
                        "estimate": g[k],
                        "limit": limit,
                        "passed": g[k] > 0 if not limit else g[k] <= limit,
                        "gate": g["pass"],
                    }
                )
            for k in MEASURES:
                base = np.median([r[k] for r in baseline])
                change = np.median([r[k] for r in treated]) / base - 1
                records.append(
                    {
                        "mode": mode,
                        "arm": arm,
                        "montage": name,
                        "measure": k,
                        "estimate": change,
                        "reference": base,
                        "limit": 0.1,
                        "passed": abs(change) <= 0.1,
                        "gate": g["pass"],
                    }
                )
    table(OUT / "scorecard.csv", records)


def summary(values):
    values = np.asarray(values)
    ids = np.random.default_rng(42).integers(len(values), size=(10000, len(values)))
    center = np.median(values)
    lo, hi = np.percentile(np.median(values[ids], axis=1), [2.5, 97.5])
    return {
        "estimate": center,
        "lo": lo,
        "hi": hi,
        "n": len(values),
        "positive": np.mean(values > 0),
        "n_positive": np.sum(values > 0),
    }


def effects(data, kind):
    contrasts = {
        "10-00": [-1, 1, 0, 0],
        "11-01": [0, 0, -1, 1],
        "01-00": [-1, 0, 1, 0],
        "11-10": [0, -1, 0, 1],
        "interaction": [1, -1, -1, 1],
        "11-00": [-1, 0, 0, 1],
    }
    out = []
    detail = []
    strata = sorted({r.get("stratum", "all") for r in data})
    for mode in sorted({r["mode"] for r in data}):
        for stratum in strata:
            group = [r for r in data if r["mode"] == mode and r.get("stratum", "all") == stratum]
            ids = sorted({r["anatomy"] for r in group})
            index = {(r["anatomy"], r["arm"]): r for r in group}
            assert len(index) == 4 * len(ids)
            variables = [
                k
                for k, v in group[0].items()
                if k not in ["n", "anatomy", "arm", "mode", "stratum"] and v != ""
            ]
            values = {
                k: np.array([[float(index[a, b][k]) for b in ARMS] for a in ids]) for k in variables
            }
            for k in variables:
                if k.startswith("on.") and "off." + k[3:] in values:
                    values["net." + k[3:]] = values[k] - values["off." + k[3:]]
            for k, v in values.items():
                for name, coeff in contrasts.items():
                    change = v @ coeff
                    extreme = np.argmax(abs(change))
                    est = summary(change)
                    record = {
                        "mode": mode,
                        "stratum": stratum,
                        "metric": k,
                        "contrast": name,
                        **est,
                        "largest": ids[extreme],
                        "largest_value": change[extreme],
                        "without_largest": np.median(np.delete(change, extreme)),
                    }
                    out.append(record)
                    if k in [
                        "on." + Y,
                        "off." + Y,
                        "net." + Y,
                        "on.contrast",
                        "depth.center_background",
                        "depth.pre_background",
                        "sham." + Y,
                    ]:
                        detail.extend(
                            {
                                "mode": mode,
                                "stratum": stratum,
                                "metric": k,
                                "contrast": name,
                                "anatomy": a,
                                "value": x,
                            }
                            for a, x in zip(ids, change, strict=True)
                        )
    table(OUT / (kind + "_effects.csv"), out)
    table(OUT / (kind + "_paired.csv"), detail)


def main():
    gates, raw = collect()
    scorecard(gates, raw)
    effects(raw, "matched")
    effects(rows(OUT / "corpus_anatomies.csv"), "corpus")
    effects(rows(OUT / "clusters.csv"), "clusters")


if __name__ == "__main__":
    main()
