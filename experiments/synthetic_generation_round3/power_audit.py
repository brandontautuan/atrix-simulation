"""Post-assay descriptive decomposition. No additional simulations or patient inputs."""

import csv
from collections import defaultdict

import numpy as np
from shared import REPORT, dump, read, stats, table


def main():
    with (REPORT / "legacy_runs.csv").open() as f:
        rows = {(r["anatomy"], r["seed"], r["montage"], r["arm"]): r for r in csv.DictReader(f)}
    values = defaultdict(list)
    for (a, s, m, arm), r in rows.items():
        if arm != "R":
            continue
        b = rows[a, s, m, "BG2"]
        for channel in ["eeg", "depth"]:
            for period in ["center", "pre"]:
                k = channel + "." + period + "_total"
                values[a, k].append(10 * np.log10(float(b[k]) / float(r[k])))
                assert r[channel + "." + period + "_event"] == b[channel + "." + period + "_event"]
            values[a, channel + ".ratio"].append(
                values[a, channel + ".center_total"][-1] - values[a, channel + ".pre_total"][-1]
            )
    names = sorted({k[0] for k in values})
    metrics = sorted({k[1] for k in values})
    data = [{"anatomy": a, **{k: np.mean(values[a, k]) for k in metrics}} for a in names]
    table(REPORT / "power_anatomies.csv", data)
    results = {k: stats([r[k] for r in data], True) for k in metrics}
    c = read(REPORT / "cohort.json")
    results["strata"] = c["strata"]
    dump(REPORT / "power_audit.json", results)


if __name__ == "__main__":
    main()
