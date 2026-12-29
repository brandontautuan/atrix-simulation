"""Static figures from the validated machine-readable outputs."""

import ast
import json

import matplotlib
import numpy as np
import pandas as pd
from audit import REPORT

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, TEAL, GOLD, RED = "#255884", "#13958c", "#c67a18", "#ad4155"
ARMS = ["H0", "H1", "S1", "S2", "S3", "S1large", "surrogate", "Hhalf"]
COLORS = [BLUE, BLUE, TEAL, TEAL, GOLD, GOLD, RED, BLUE]


def save(fig, name):
    fig.savefig(REPORT / (name + ".png"), dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def prepare():
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.17,
            "axes.axisbelow": True,
        }
    )


def transfer():
    scores = pd.read_csv(REPORT / "scores.csv")
    people = pd.read_csv(REPORT / "per_participant.csv")
    paired = pd.read_csv(REPORT / "paired.csv")
    primary = scores.query('task=="primary" and fraction==1 and seed==0').set_index("arm").loc[ARMS]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), layout="constrained")
    ax = axes[0, 0]
    x = 100 * primary.balanced_accuracy.to_numpy()
    for i, val in enumerate(x):
        r = primary.iloc[i]
        ax.errorbar(
            val,
            i,
            xerr=[[val - r.lo * 100], [r.hi * 100 - val]],
            fmt="o",
            color=COLORS[i],
            capsize=3,
        )
    ax.set_yticks(range(len(ARMS)), ARMS)
    ax.invert_yaxis()
    ax.axvline(100 / 3, color="#666666", ls="--", label="Chance")
    ax.set_xlabel("Balanced accuracy (%)")
    ax.set_title("Full budget · participant mean and 95% interval")
    ax.legend(frameon=False)
    ax = axes[0, 1]
    frame = people.query('task=="primary" and fraction==1 and seed==0')
    pivot = frame.pivot(index="subject", columns="arm", values="balanced_accuracy")
    for i, arm in enumerate(["S1", "S2"]):
        delta = 100 * (pivot[arm] - pivot.H0)
        ax.scatter(delta, np.arange(len(delta)) + 0.24 * i, label=arm, color=[TEAL, GOLD][i])
    ax.set_yticks(np.arange(len(delta)) + 0.12, pivot.index)
    ax.invert_yaxis()
    ax.axvline(0, color="#444444", lw=1)
    ax.legend(frameon=False)
    ax.set_xlabel("Change from H0 (percentage points)")
    ax.set_title("Paired participant changes")
    ax = axes[1, 0]
    for i, arm in enumerate(["S1", "S2"]):
        for control, style in [("H0", "-"), ("H1", "--")]:
            data = paired.query('task=="primary" and seed==0 and arm==@arm and control==@control')
            ax.plot(
                data.fraction * 100,
                data.gain * 100,
                style,
                marker="o",
                color=[TEAL, GOLD][i],
                label=f"{arm} vs {control}",
            )
            ax.fill_between(
                data.fraction * 100, data.lo * 100, data.hi * 100, color=[TEAL, GOLD][i], alpha=0.10
            )
    ax.axhline(0, color="#444444", lw=1)
    ax.axhline(2, color="#777777", ls=":", lw=1)
    ax.legend(frameon=False, fontsize=9)
    ax.set_xticks([25, 50, 100])
    ax.set_xlabel("Labeled share (%)")
    ax.set_ylabel("Gain (percentage points)")
    ax.set_title("Label efficiency · fixed test keys")
    ax = axes[1, 1]
    for i, arm in enumerate(["H0", "H1", "S1", "S2"]):
        data = scores.query('task=="primary" and seed==0 and arm==@arm').sort_values("fraction")
        ax.plot(
            data.fraction * 100,
            data.balanced_accuracy * 100,
            marker="o",
            label=arm,
            color=[BLUE, RED, TEAL, GOLD][i],
        )
    ax.axhline(100 / 3, color="#666666", ls="--")
    ax.set_xticks([25, 50, 100])
    ax.set_xlabel("Labeled share (%)")
    ax.set_ylabel("Balanced accuracy (%)")
    ax.set_title("Three-way classification")
    ax.legend(frameon=False)
    save(fig, "transfer")
    fig, axes = plt.subplots(2, 4, figsize=(13, 7), layout="constrained")
    for ax, arm in zip(axes.flat, ARMS, strict=True):
        cm = np.array(ast.literal_eval(primary.loc[arm, "cm"]))
        pct = 100 * cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
        ax.grid(False)
        ax.set_title(arm)
        ax.set_xticks(range(3), [4, 6, 8])
        ax.set_yticks(range(3), [4, 6, 8])
        for i, j in np.ndindex(3, 3):
            ax.text(
                j,
                i,
                f"{pct[i, j]:.1f}%\n{cm[i, j]}",
                ha="center",
                va="center",
                fontsize=9,
                color="white" if pct[i, j] > 55 else "#132940",
            )
    fig.supxlabel("Predicted letters")
    fig.supylabel("Actual letters")
    fig.suptitle("Pooled held-out trials · row percentages and counts")
    save(fig, "confusion")


def physiology():
    data = json.loads((REPORT / "coupling.json").read_text())
    full = data["intervals"]["full"]
    names = [
        "human",
        "original",
        "propagation",
        "background",
        "folded_patch",
        "phase",
        "pulse",
        "regional",
        "shafts",
        "weak",
        "mixed",
    ]
    labels = [
        "Human",
        "Original",
        "Propagation",
        "Background",
        "Folded",
        "Phase control",
        "Pulse",
        "Regional",
        "Shafts",
        "Weak",
        "Mixed",
    ]

    def values(key):
        return np.array([full[name][key]["median"] for name in names])

    fig, axes = plt.subplots(2, 1, figsize=(13, 8), layout="constrained")
    pos = np.arange(len(names))
    for i, (key, label) in enumerate(
        [
            ("cross.abs_corr", "Aligned"),
            ("cross.shifted", "Shifted"),
            ("cross.deranged", "Deranged"),
        ]
    ):
        axes[0].bar(
            pos + (i - 1) * 0.25, values(key), 0.24, label=label, color=[BLUE, GOLD, RED][i]
        )
    axes[0].set_ylabel("Mean absolute correlation")
    axes[0].legend(frameon=False, ncol=3)
    axes[0].set_title("Event pairing · patient or anatomy medians")
    for i, (key, label) in enumerate(
        [
            ("cross.excess_over_shuffle", "Aligned minus shifted"),
            ("cross.residual_excess", "After template removal"),
        ]
    ):
        axes[1].bar(pos + (i - 0.5) * 0.35, values(key), 0.34, label=label, color=[TEAL, BLUE][i])
    axes[1].set_ylabel("Difference in correlation")
    axes[1].legend(frameon=False, ncol=2)
    axes[1].set_title("Template estimated on disjoint events")
    for ax in axes:
        ax.set_xticks(pos, labels, rotation=20, ha="right")
    save(fig, "coupling")
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), layout="constrained")
    for ax, (key, title) in zip(
        axes.flat,
        [
            ("spike.scalp_contrast_db", "Scalp contrast (dB)"),
            ("spike.peak_uv", "Depth peak (µV)"),
            ("spike.width_ms", "Half-height width (ms)"),
            ("seeg.abs_corr", "Depth correlation"),
            ("seeg.abs_cov_uv2", "Depth covariance (µV²)"),
            ("seeg.theta", "Depth theta fraction"),
        ],
        strict=True,
    ):
        y = values(key)
        ax.axhspan(*full["human"][key]["ci95"], color="#999999", alpha=0.16)
        ax.bar(pos, y, color=["#333333"] + [BLUE] * 5 + [TEAL] * 5)
        ax.set_xticks(pos, labels, rotation=55, ha="right", fontsize=8)
        ax.set_title(title)
    fig.suptitle("Joint realism · gray band is the human development bootstrap interval")
    save(fig, "realism")


if __name__ == "__main__":
    prepare()
    physiology()
    if (REPORT / "scores.csv").exists():
        transfer()
