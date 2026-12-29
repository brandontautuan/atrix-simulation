"""Compact ranked tables and a visual summary of the validation results."""

import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATASETS = {
    "nm000513": "Koessler",
    "nm000454": "Penn 3T–7T",
    "nm000438": "PennEPI",
    "ds004752": "OpenNeuro",
}


def summarize(report):
    rows = []
    for dataset, label in DATASETS.items():
        data = json.loads((report / (dataset + ".json")).read_text())
        items = sorted(data["comparison"].items(), key=lambda p: -(p[1]["ratio"] or 0))
        for rank, (key, values) in enumerate(items, 1):
            rows.append({"dataset": dataset, "rank": rank, "metric": key, **values})
    with (report / "ranked.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), layout="constrained")
    for axis, (dataset, label) in zip(axes.flat, DATASETS.items(), strict=True):
        top = [row for row in rows if row["dataset"] == dataset][:8][::-1]
        labels = [r["metric"].replace("_", " ") for r in top]
        axis.barh(labels, [r["ratio"] for r in top], color="#007885")
        axis.axvline(1, color="#b74e27", linestyle="--", linewidth=1.4)
        axis.set(title=label, xlabel="Wasserstein distance / median human pair difference")
        axis.grid(axis="x", alpha=0.22)
    fig.savefig(report / "ranked.png", dpi=150)
    plt.close(fig)
