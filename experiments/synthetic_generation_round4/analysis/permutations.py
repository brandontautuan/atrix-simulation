"""Restore the inherited seed stream across individually checkpointed anatomies."""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit4 import GATE, OUT, PRIOR, RUN, Y, dump, read, rows, sha, validate
from candidate import assess, geometry
from estimators import trial_stats
from legacy import core, project, source_fields
from matched4 import canonical_montages, source_banks
from packets4 import quartet

from atrix.study_data import from_pair
from atrix.study_metrics import analyze


def draws(i):
    rng = np.random.default_rng(713)
    by_montage = []
    for _ in range(i + 1):
        by_montage = [
            [
                (rng.choice(32, 32, replace=False), rng.choice(14, 14, replace=False))
                for _ in range(40)
            ]
            for _ in range(4)
        ]
    return by_montage


def per_head(c, i, targets):
    config, meta = geometry(c, i)
    pair, fields = source_fields(c, config)
    seed = config["seed"]
    base = fields["BG2-noburst"]
    bg, reg = source_banks(pair, fields, seed)
    ref = (fields["BG2"] - base)[:11]
    grids = draws(i)
    out = {}
    for mode, arm, packet, _ in quartet(bg, reg, ref, pair.truth["packets_nam"][:11], 512):
        if mode != "native" and arm in ["00", "11"]:
            continue
        key = mode + arm
        activity = base.copy()
        activity[:11] += packet
        q = project(pair, activity)
        vals = []
        for j, m in enumerate(canonical_montages()):
            raw, _, data = analyze(from_pair(q, "spikes", seed), True, m)
            a, b = data["eeg"], data["seeg"]
            original = c.paired(a, b)
            for k in (Y, "cross.excess_over_shuffle"):
                raw[k] = original[k]
            selected = []
            for t, ch in grids[j]:
                x, y = a[t], b[t][:, ch]
                scores = trial_stats(x, y)
                if not selected:
                    exact = c.native_stats(x, y)
                    for k in [*GATE["criteria"], *GATE["joint_metrics"]]:
                        assert np.isclose(
                            exact[k], scores.get(k, raw.get(k)), atol=1e-10, rtol=1e-10
                        ), (k, exact[k], scores.get(k, raw.get(k)))
                selected.append(
                    [
                        scores[k] if k in scores else raw[k]
                        for k in [*GATE["criteria"], *GATE["joint_metrics"]]
                    ]
                )
            vals.append(selected)
        out[key] = np.mean(vals, axis=0)
        if key in ["native00", "native11"]:
            name = "BG2" if arm == "00" else "swap"
            assert np.isclose(
                np.mean(
                    [
                        c.paired(
                            analyze(from_pair(q, "spikes", seed), True, m)[2]["eeg"],
                            analyze(from_pair(q, "spikes", seed), True, m)[2]["seeg"],
                        )[Y]
                        for m in canonical_montages()
                    ]
                ),
                float(targets[meta["id"], name][Y]),
                atol=1e-12,
            )
    return out


def main():
    validate()
    lock = read(OUT / "correction_lock.json")
    assert sha(Path(__file__)) == lock["code"]
    start = time.perf_counter()
    c = core()
    targets = {(r["anatomy"], r["arm"]): r for r in rows(PRIOR / "confirmation_anatomies.csv")}
    previous = read(PRIOR / "confirmation.json")
    weak = previous["gates"]["BG2"]["full"]["weak_contrast"]
    results = []
    for i in range(20):
        path = RUN / "corrected" / f"V{700 + i}.json"
        if not path.exists():
            dump(path, {"values": per_head(c, i, targets), "code": lock["code"]})
        item = read(path)
        assert item["code"] == lock["code"]
        results.append(item["values"])
        print("713", i, flush=True)
    gates = {}
    for key in results[0]:
        val = np.array([r[key] for r in results])
        metrics = {
            k: val[:, :, i] for i, k in enumerate([*GATE["criteria"], *GATE["joint_metrics"]])
        }
        gates[key] = assess(key, metrics, weak, "matched713")
    for mode in ["energy", "clock"]:
        gates[mode + "00"] = gates["native00"]
    gates["energy11"] = gates["native11"]
    for key, arm in [("native00", "BG2"), ("native11", "swap")]:
        target = previous["gates"][arm]["matched713"]
        for k, v in gates[key]["metrics"].items():
            assert np.isclose(v["estimate"], target["metrics"][k]["estimate"], atol=1e-7, rtol=0), (
                k,
                v["estimate"],
                target["metrics"][k]["estimate"],
            )
            assert v["pass"] == target["metrics"][k]["pass"]
        assert gates[key]["pass"] == target["pass"]
    dump(
        OUT / "permutations.json",
        {
            "gates": gates,
            "seconds": time.perf_counter() - start,
            "stream": "seed 713, continuous",
            "n": 20,
        },
    )


if __name__ == "__main__":
    main()
