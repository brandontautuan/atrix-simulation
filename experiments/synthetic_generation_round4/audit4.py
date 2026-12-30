"""Read-only verification of the prior study and its two contrast estimators."""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "synthetic_generation_round3"))
from shared import GATE, PORT, check, dump, fingerprint, read, sha, stats, table
from shared import REPORT as PRIOR

__all__ = ["fingerprint"]

OUT = ROOT / "reports/synthetic_generation_round4"
RUN = ROOT / "runs/synthetic_generation_round4/sg4.1"
PLAN4 = read(HERE / "plan.json")
ARMS = ("00", "10", "01", "11")
MODES = ("native", "energy", "clock", "depth")
Y = "cross.residual_excess"
X = "spike.scalp_contrast_db"


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def prior():
    check()
    for lock, key in [("run_manifest.json", "sha256"), ("candidate_lock.json", "sha256")]:
        assert all(sha(ROOT / k) == v for k, v in read(PRIOR / lock)[key].items())
    old = read(PRIOR / "legacy.json")
    fresh = read(PRIOR / "confirmation.json")
    score = rows(PRIOR / "scorecard.csv")
    assert len(score) == 195
    for row in score:
        arm, mode, k = row["arm"], row["mode"], row["metric"]
        legacy = row["cohort"] == "legacy"
        key = arm + "_" + mode
        g = old["gates"][key] if legacy else fresh["gates"][arm][mode]
        if k in ["residual_lower", "weak_contrast"]:
            value = g[k]
            passed = value > 0 if k == "residual_lower" else value <= GATE["weak_max_contrast_db"]
        else:
            item = old["historical_replay"][key][k] if legacy else g["metrics"][k]
            value = item["median" if legacy else "estimate"]
            if k in GATE["criteria"]:
                passed = abs(item["gap"]) <= GATE["criteria"][k]
            elif legacy:
                passed = item["ratio"] <= GATE["maximum_wasserstein_over_real_pair_median"]
            else:
                lo, hi = item["ratio_bounds"]
                passed = True if hi <= 1.5 else False if lo > 1.5 else None
        assert float(row["value"]) == value
        assert row["result"] == ("unknown" if passed is None else "pass" if passed else "fail")
        assert row["gate"] == "fail" and not g["pass"]
    raw = rows(PRIOR / "legacy_runs.csv")
    grouped = defaultdict(dict)
    for r in raw:
        if r["arm"] in ("R", "BG2"):
            grouped[r["anatomy"], r["seed"], r["montage"]][r["arm"]] = r
    assert len(grouped) == 60
    data = defaultdict(list)
    for (a, _, _), d in grouped.items():
        x, y = d["R"], d["BG2"]
        line = {"R": float(x[X]), "BG2": float(y[X])}
        line["delta"] = line["BG2"] - line["R"]
        for k in ("pre", "center"):
            t = "eeg." + k
            assert x[t + "_event"] == y[t + "_event"]
            line[k] = 10 * np.log10(float(y[t + "_total"]) / float(x[t + "_total"]))
        line["log_ratio"] = line["center"] - line["pre"]
        data[a].append(line)
    heads = [
        {"anatomy": a, **{k: np.mean([r[k] for r in items]) for k in items[0]}}
        for a, items in sorted(data.items())
    ]
    med = {k: np.median([r[k] for r in heads]) for k in data[heads[0]["anatomy"]][0]}
    med["difference_of_medians"] = med["BG2"] - med["R"]
    assert np.isclose(med["delta"], old["paired"]["BG2-R"][X]["estimate"])
    assert np.isclose(med["R"], old["historical_replay"]["R_full"][X]["median"])
    assert np.isclose(med["BG2"], old["historical_replay"]["BG2_full"][X]["median"])
    cohort = rows(PRIOR / "cohort_anatomies.csv")
    c = {(r["anatomy"], r["arm"]): r for r in cohort}
    changes = {}
    for k in [Y, "swap.depth_only." + Y]:
        changes[k] = stats(
            [float(c[a, "BG2"][k]) - float(c[a, "R"][k]) for a, arm in c if arm == "BG2"]
        )
    changes["relative_shrinkage"] = (
        1 - changes["swap.depth_only." + Y]["estimate"] / changes[Y]["estimate"]
    )
    from verify import replay

    parents = []
    for a, p in [(0, 3), (2, 4), (19, 41), (61, 39)]:
        shard = read(PORT / "manifest/corpus" / f"V{a:03d}.json")
        data, quality = replay(a, p, shard)
        windows = shard["parents"][p]["windows"]
        parents.append(
            {
                "id": data["meta"]["id"],
                "weak": sum(bool(w.get("weak")) for w in windows),
                "clusters": sum(len(w["events"]) == 2 for w in windows),
                **quality,
            }
        )
    assert sum(x["weak"] for x in parents) > 0 and sum(x["clusters"] for x in parents) > 0
    table(OUT / "contrast_reconstruction.csv", heads)
    dump(
        OUT / "prior.json",
        {
            "scorecard_rows": len(score),
            "raw_runs": len(grouped),
            "medians": med,
            "corpus": changes,
            "parents": parents,
        },
    )
    print(json.dumps(med), changes["relative_shrinkage"], parents)


def lock():
    return {
        str(f.relative_to(ROOT)): sha(f)
        for f in sorted(HERE.iterdir())
        if f.suffix in {".py", ".json"}
    }


def validate():
    check()
    assert read(OUT / "lock.json")["sha256"] == lock()
    assert all(sha(ROOT / k) == v for k, v in read(PRIOR / "run_manifest.json")["sha256"].items())


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    prior()
