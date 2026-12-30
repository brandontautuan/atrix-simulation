"""Plots from the paired anatomy tables."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit4 import ARMS, OUT, Y, rows

COLORS = ["#536c80", "#008873", "#b67e22", "#a0493e"]


def main():
    data = rows(OUT / "matched_anatomies.csv")
    effects = rows(OUT / "matched_effects.csv")
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for index, mode in enumerate(["native", "energy"]):
        for j, k in enumerate(["on." + Y, "on.contrast"]):
            ax = axes[j, index]
            for a, arm in enumerate(ARMS):
                raw = [float(r[k]) for r in data if r["mode"] == mode and r["arm"] == arm]
                ax.scatter(
                    a + np.linspace(-0.13, 0.13, len(raw)), raw, s=12, color=COLORS[a], alpha=0.6
                )
                ax.plot([a - 0.24, a + 0.24], [np.median(raw)] * 2, color=COLORS[a], lw=3)
            ax.set_xticks(range(4), ARMS)
            ax.grid(axis="y", alpha=0.16)
            ax.set_title("Native" if not index else "Equal source energy")
            ax.set_ylabel("Residual pairing" if not j else "Scalp contrast (dB)")
    fig.savefig(OUT / "quartets.png", dpi=165)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    for ax, mode in zip(axes, ["energy", "clock"], strict=True):
        for j, key in enumerate(["on.", "off.", "net."]):
            group = [r for r in effects if r["mode"] == mode and r["metric"] == key + Y]
            for i, r in enumerate(group):
                val = float(r["estimate"])
                ax.errorbar(
                    val,
                    i + (j - 1) * 0.21,
                    xerr=[[val - float(r["lo"])], [float(r["hi"]) - val]],
                    fmt="o",
                    color=COLORS[j + 1],
                    capsize=3,
                    label=["Injection on", "Injection off", "On minus off"][j] if not i else None,
                )
        ax.axvline(0, color="#777777", ls="--")
        ax.set_yticks(range(len(group)), [r["contrast"] for r in group])
        ax.invert_yaxis()
        ax.set_xlabel("Paired change in residual correlation")
        ax.set_title("Equal source energy" if mode == "energy" else "Fixed waveform timing control")
        ax.legend(loc="best", fontsize=8)
    fig.savefig(OUT / "event_specificity.png", dpi=165)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 5.5), layout="constrained")
    for arm in ARMS[1:]:
        for mode, marker in [("native", "s"), ("energy", "o"), ("clock", "^"), ("depth", "D")]:
            group = [r for r in data if r["mode"] == mode and r["arm"] in ["00", arm]]

            def med(k, which=arm, group=group):
                return np.median([float(r[k]) for r in group if r["arm"] == which])

            ratio = 100 * (
                med("depth.center_background") / med("depth.center_background", "00") - 1
            )
            diff = next(
                float(r["estimate"])
                for r in effects
                if r["mode"] == mode and r["metric"] == "on." + Y and r["contrast"] == arm + "-00"
            )
            ax.scatter(
                ratio,
                diff,
                marker=marker,
                color=COLORS[ARMS.index(arm)],
                s=120 if mode == "native" else 55,
                facecolors="none" if mode == "native" else COLORS[ARMS.index(arm)],
                label=f"{mode} {arm}",
            )
    ax.axhline(0, color="#999999", ls="--")
    ax.axvspan(-10, 10, color="#d8ece0", alpha=0.75, zorder=0, label="±10% center power")
    ax.set_xlabel("Depth background power change vs 00 (%)")
    ax.set_ylabel("Paired residual change vs 00")
    ax.set_xlim(-15, 156)
    ax.legend(bbox_to_anchor=(1, 1), loc="upper left", fontsize=8)
    fig.savefig(OUT / "power.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    main()
