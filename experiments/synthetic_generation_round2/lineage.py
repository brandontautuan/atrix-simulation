"""Check near-duplicates across fresh anatomies on one fixed parent per geometry."""

import json
import time

import numpy as np
from base import REPORT, RUN, check, dump, note, partition
from corpus import read_manifest
from engine import build, fingerprint


def run():
    start = time.perf_counter()
    check()
    m = read_manifest(RUN / "manifest.json")
    assert len(m["anatomies"]) == 400
    x = np.empty((2, 3200, 7600), dtype=np.float32)
    for i, row in enumerate(m["anatomies"]):
        a = row["anatomy"]
        data = json.loads((RUN / "corpus" / row["path"]).read_text())
        values = build(a, 0, [m["family"]])["data"][m["family"]]["arrays"]
        assert fingerprint(values) == data["parents"][0]["signal"]
        for k, arm in enumerate("AC"):
            v = values[arm].reshape(8, -1)
            v = v - v.mean(1, keepdims=True)
            x[k, i * 8 : i * 8 + 8] = v / np.linalg.norm(v, axis=1, keepdims=True)
    comparisons = {}
    for k, arm in enumerate("AC"):
        values = x[k]
        corr = np.abs(values @ values.T)
        groups = np.repeat(np.arange(400), 8)
        split = np.array([partition(i) for i in groups])
        mask = np.triu(groups[:, None] != groups, 1)
        cross = mask & (split[:, None] != split)
        candidates = np.argwhere(mask & (corr > 0.9998))
        for i, j in candidates:
            a = values[i].astype(float)
            b = values[j].astype(float)
            assert abs(a @ b) / np.linalg.norm(a) / np.linalg.norm(b) < 0.9999
        comparisons[arm] = {
            "windows": len(values),
            "pairs": int(mask.sum()),
            "cross_split_pairs": int(cross.sum()),
            "max_abs_r": corr[mask].max(),
            "max_cross_split_r": corr[cross].max(),
            "near_pairs": 0,
        }
    output = REPORT / "lineage.json"
    dump(output, comparisons)
    note("6-lineage", "complete", start, [output], parents=400)
    print("Cross-split duplicate checks", comparisons)


if __name__ == "__main__":
    run()
