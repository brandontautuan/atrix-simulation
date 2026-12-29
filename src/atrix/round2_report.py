"""Build an auditable comparison of the completed arms without refitting."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from .recording import save_json
from .study_summary import DATASETS

KEYS = [
    "cross.abs_corr",
    "cross.excess_over_shuffle",
    "spike.scalp_contrast_db",
    "spike.peak_uv",
    "spike.width_ms",
    "spike.repeatability_db",
    "seeg.abs_corr",
    "seeg.theta",
    "eeg.rms_uv",
    "seeg.rms_uv",
    "eeg.abs_cov_uv2",
    "seeg.abs_cov_uv2",
]


def report(config, root, output):
    spec = yaml.safe_load(config.read_text())
    previous = {
        ds: json.loads(Path("reports/validation", ds + ".json").read_text()) for ds in DATASETS
    }
    runs = {
        name: json.loads((root / name / "result.json").read_text()) for name in spec["experiments"]
    }
    output.mkdir(exist_ok=True, parents=True)
    for name, row in runs.items():
        if row["settings"] != spec["experiments"][name]:
            raise ValueError(f"Different configuration for {name}")
        save_json(output / (name + ".json"), row)
    tables = []
    for ds in DATASETS:
        old = previous[ds]["comparison"]
        for name, arm in runs.items():
            new = arm["datasets"][ds]["comparison"]
            for key, m in new.items():
                before = old[key]
                if (
                    m["human"] != before["human"]
                    or m["real_pair_median"] != before["real_pair_median"]
                ):
                    raise ValueError("Human reference changed")
                tables.append(
                    {
                        "dataset": ds,
                        "experiment": name,
                        "metric": key,
                        "human": m["human"],
                        "baseline": before["synthetic"],
                        "synthetic": m["synthetic"],
                        "baseline_w1": before["wasserstein"],
                        "w1": m["wasserstein"],
                        "reduction_percent": 100 * (1 - m["wasserstein"] / before["wasserstein"])
                        if before["wasserstein"]
                        else None,
                        "human_pair_median": m["real_pair_median"],
                    }
                )
    with (output / "comparison.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(tables[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(tables)
    primary = previous["nm000513"]
    items = {
        "baseline": primary,
        **{name: arm["datasets"]["nm000513"] for name, arm in runs.items()},
    }
    names = list(items)
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), layout="constrained")
    for ax, metric, label in zip(
        axes.flat,
        KEYS[:6],
        [
            "Mean absolute scalp–depth correlation",
            "Correlation above shifted epochs",
            "Scalp response (dB)",
            "Depth peak at t0 (µV)",
            "Half-height width (ms)",
            "Waveform repeatability (dB)",
        ],
        strict=True,
    ):
        values = [r["comparison"][metric]["synthetic"] for r in items.values()]
        human = primary["comparison"][metric]["human"]
        ax.barh(
            [s.replace("_", " ") for s in names],
            values,
            color=["#4e6478"] + ["#007d86"] * len(runs),
        )
        ax.axvline(human, color="#b94c26", lw=2, label="Human median")
        ax.set_title(label)
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.2)
    axes[0, 0].legend(frameon=False, loc="lower right")
    fig.savefig(output / "metrics.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), layout="constrained")
    lines = {"human": primary["human_patients"], "baseline": primary["synthetic_patients"]}
    lines.update(
        {
            name: items[name]["synthetic_patients"]
            for name in [
                "propagation",
                "combined_background",
                "folded_patch",
                "folded_recruitment",
                "mixed_patch",
            ]
        }
    )
    for name, records in lines.items():
        for ax, key, x, label in zip(
            axes.flat,
            ["eeg_psd", "seeg_psd", "lag", "depth_eta", "scalp_eta", "seeg_corr"],
            [
                np.arange(2, 31),
                np.arange(2, 31),
                np.arange(-20, 21) * 5,
                np.arange(-100, 100) * 5,
                np.arange(-100, 100) * 5,
                np.arange(1, 100),
            ],
            [
                "EEG power (µV²/Hz)",
                "SEEG power (µV²/Hz)",
                "Mean |r| by lag (ms)",
                "Depth shape at t0 (ms)",
                "Scalp RMS at t0 (µV)",
                "Depth correlation quantiles",
            ],
            strict=True,
        ):
            v = np.median([r["profiles"][key] for r in records], axis=0)
            ax.plot(x, v, label=name.replace("_", " "))
            if key.endswith("_psd"):
                ax.set_yscale("log")
            ax.set_title(label)
            ax.grid(alpha=0.2)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.savefig(output / "profiles.png", dpi=160)
    plt.close(fig)
    print(len(tables), "comparisons saved in", output)


if __name__ == "__main__":
    report(Path("configs/round2.yaml"), Path("runs/round2/experiments"), Path("reports/round2"))
