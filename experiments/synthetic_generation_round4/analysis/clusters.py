"""Only the under-covered cluster stratum. Retain all other estimates unchanged."""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit4 import OUT, PORT, RUN, dump, read, sha, table, validate
from corpus4 import parent
from estimators import trial_stats


def head(a):
    shard = read(PORT / "manifest/corpus" / f"V{a:03d}.json")
    data = [parent(a, p, shard) for p in range(3, 32, 4)]
    result = []
    for mode, code in data[0][0]:
        fields = [
            np.concatenate([r[0][mode, code][i][r[1]["cluster"]] for r in data]) for i in range(7)
        ]
        assert len(fields[0]) == 8
        row = {"anatomy": f"V{a:03d}", "mode": mode, "arm": code, "stratum": "cluster", "n": 8}
        for label, i in [("on", 0), ("off", 2), ("sham", 4)]:
            g, h = fields[i : i + 2]
            row.update({label + "." + k: v for k, v in trial_stats(g, h).items()})
            row[label + ".depth_center_all"] = np.mean(h[:, :, 95:106] ** 2)
            row[label + ".depth_pre_all"] = np.mean(h[:, :, 20:60] ** 2)
            row[label + ".eeg_center_all"] = np.mean(g[:, :, 95:106] ** 2)
            row[label + ".eeg_pre_all"] = np.mean(g[:, :, 20:60] ** 2)
        row["on.contrast"] = np.mean(fields[6])
        result.append(row)
    return {"rows": result, "hashes": [h for r in data for h in r[2]], "code": sha(Path(__file__))}


def main():
    validate()
    start = time.perf_counter()
    assert sha(Path(__file__)) == read(OUT / "cluster_lock.json")["code"]
    data = []
    for i in range(24):
        p = RUN / "cluster" / f"V{i:03d}.json"
        if not p.is_file():
            dump(p, head(i))
        r = read(p)
        assert r["code"] == sha(Path(__file__))
        data.append(r)
        print("Cluster", i, flush=True)
    table(OUT / "clusters.csv", [r for h in data for r in h["rows"]])
    table(OUT / "cluster_hashes.csv", [r for h in data for r in h["hashes"]])
    dump(
        OUT / "cluster_run.json",
        {"seconds": time.perf_counter() - start, "heads": 24, "cluster_windows": 192},
    )


if __name__ == "__main__":
    main()
