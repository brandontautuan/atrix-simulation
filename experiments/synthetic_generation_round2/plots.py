"""Visual reports use synthetic material and saved aggregate references only."""

import csv
import json

import matplotlib.pyplot as plt
import numpy as np
from base import NAMES, OLD, REPORT, RUN, check
from engine import build, integrity

GOLD = "#bd6124"
TEAL = "#0a797f"
DARK = "#263947"
COLORS = ["#4a617d", "#c36b33", "#087078", "#765482", "#157da7"]


def data(name):
    return json.loads((REPORT / (name + ".json")).read_text())


def plot_metrics():
    d = data("development_metrics")
    fig, axes = plt.subplots(2, 3, figsize=(13, 8), layout="constrained")
    for k, c in zip(["BG0", "BG1", "BG2", "BG3i-2", "BG3c-2"], COLORS, strict=True):
        v = d[k]
        axes[0, 0].loglog(np.arange(1, 181) / 4, v["psd"][1:], label=k, color=c)
        axes[0, 1].plot(np.arange(5), v["bands"], marker="o", ms=3, label=k, color=c)
        axes[0, 2].scatter(v["rank"]["mean"], v["variation"]["mean"], label=k, color=c)
    axes[0, 0].set(title="32 s background · Welch", xlabel="Hz", ylabel="µV²/Hz")
    axes[0, 0].legend(fontsize=8)
    axes[0, 1].set(title="Band fractions", ylabel="Fraction of power")
    axes[0, 1].set_xticks(range(5), ["0.5–4", "4–8", "8–13", "13–30", "30–45"])
    axes[0, 2].set(
        title="Spatial structure vs temporal variation",
        xlabel="Effective rank",
        ylabel="Block covariance variation",
    )
    axes[0, 2].legend(fontsize=7)
    for ax, k in zip(axes[1, :2], ["BG0", "BG2"], strict=True):
        mat = np.array(d[k]["cov"])
        im = ax.imshow(mat, vmin=-200, vmax=200, cmap="RdBu_r")
        ax.set_title(k + " · scalp covariance (µV²)")
        ax.set_xticks(range(19), NAMES, rotation=90, fontsize=7)
        ax.set_yticks(range(19), NAMES, fontsize=7)
    fig.colorbar(im, ax=axes[1, :2], shrink=0.7)
    for arm, c in zip(["A", "C"], [GOLD, TEAL], strict=True):
        axes[1, 2].plot(
            np.arange(-40, 41) * 5, d["BG2"]["arms"][arm]["mean_shape"], label=arm, color=c
        )
    axes[1, 2].set(
        title="Matched event morphology",
        xlabel="Time from peak (ms)",
        ylabel="Normalized amplitude",
    )
    axes[1, 2].legend()
    fig.savefig(REPORT / "backgrounds.png", dpi=140)
    plt.close(fig)


def plot_mass():
    d = data("mass_grid")
    fig, axes = plt.subplots(3, 2, figsize=(10, 7), layout="constrained")
    for i, k in enumerate([3, 4, 7]):
        row = d["rows"][k]
        label = f"{row['gain_mv']} mV · {row['drive_hz']} Hz · " + (
            "stable" if row["eligible"] else "burn-in sensitive"
        )
        axes[i, 0].plot(np.arange(500) / 125, d["example_mv"][k], color=TEAL)
        axes[i, 1].plot(np.arange(91) * 0.5, d["spectra"][k], color=GOLD)
        axes[i, 0].set(title=label, ylabel="mV", xlabel="Seconds")
        axes[i, 1].set(xlabel="Hz", ylabel="mV²/Hz")
    fig.savefig(REPORT / "mass.png", dpi=130)
    plt.close(fig)


def plot_pairs():
    old = json.loads((OLD / "physiology.json").read_text())["arms"]
    d = data("paired")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for ax, mode in zip(axes, ["full", "matched713"], strict=True):
        reference = old["regional"]["results"][mode]
        for name, stats in [
            ("Original", old["original"]["results"][mode]),
            ("Regional", reference),
            ("Weak", old["weak"]["results"][mode]),
            ("BG1", d["BG1"]["metrics"][mode]),
            ("BG2", d["BG2"]["metrics"][mode]),
        ]:
            x = stats["spike.scalp_contrast_db"]["median"]
            y = stats["cross.residual_excess"]["median"]
            ax.scatter(x, y, color=GOLD if name.startswith("BG") else TEAL)
            ax.annotate(
                name,
                (x, y),
                xytext=(-42, 4) if name == "Original" else (4, 5),
                textcoords="offset points",
            )
        ax.scatter(
            reference["spike.scalp_contrast_db"]["human"],
            reference["cross.residual_excess"]["human"],
            marker="*",
            s=120,
            color=DARK,
            label="Saved human development",
        )
        ax.set(
            title="Full montage" if mode == "full" else "40 draws · seed 713",
            xlabel="Scalp contrast (dB)",
            ylabel="Residual pairing difference",
        )
        ax.legend(loc="lower left", fontsize=8)
        ax.grid(alpha=0.2)
    fig.savefig(REPORT / "paired.png", dpi=140)
    plt.close(fig)


def plot_waveforms():
    rows = []
    for a in range(24):
        data = json.loads((RUN / "metrics/development" / f"V{a:03d}.json").read_text())
        events = data["families"]["BG2"]["arms"]["C"]["events"]
        for b, e in zip([b for b in data["blocks"] if b["target"]], events, strict=True):
            rows.append((a, b["index"], e["peak_uv"]))
    cases = [
        rows[np.random.default_rng(78).integers(len(rows))],
        min(rows, key=lambda r: r[2]),
        max(rows, key=lambda r: r[2]),
    ]
    fig, axes = plt.subplots(3, 2, figsize=(11, 7), layout="constrained")
    for j, (a, i, peak) in enumerate(cases):
        data = build(a, 0, ["BG2"])
        integrity(data)
        x = data["data"]["BG2"]["arrays"]
        block = data["meta"]["blocks"][i]
        for col, arm in enumerate("AC"):
            ax = axes[j, col]
            ch = np.argmax(np.max(abs(x[arm + "_event"][i]), axis=1))
            times = np.arange(400) / 200
            ax.plot(times, x["background"][i, ch], color="#9eabb1", lw=0.8, label="Background")
            ax.plot(times, x[arm][i, ch], color=DARK, lw=0.8, label="Mixture")
            ax.plot(
                times,
                x[arm + "_event"][i, ch],
                color=GOLD if arm == "A" else TEAL,
                lw=1.2,
                label="Event",
            )
            ax.set(
                title=f"{['Random', 'Weakest', 'Strongest'][j]} · {arm} · V{a:03d} / {i} · {NAMES[ch]} · {peak:.1f} µV",
                xlabel="Seconds",
                ylabel="µV",
            )
            if j == 0 and col == 0:
                ax.legend(fontsize=8, ncol=3)
            ax.axvline(block["center_s"], color="gray", lw=0.6, ls=":")
    fig.savefig(REPORT / "waveforms.png", dpi=140)
    plt.close(fig)


def plot_costs():
    profile = data("profile")
    rows = profile["io"]
    labels = [r["dtype"] + " " + r["format"] for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for ax, key, title in zip(
        axes,
        ["bytes_per_window", "write_s", "random_64_s"],
        ["Bytes per window", "Write 8 parents (s)", "Read 64 windows (s)"],
        strict=True,
    ):
        ax.barh(labels, [r[key] for r in rows], color=[TEAL] * 3 + [GOLD] * 3)
        ax.set_title(title)
        ax.tick_params(axis="y", labelsize=8)
    fig.savefig(REPORT / "storage.png", dpi=130)
    plt.close(fig)


def coverage():
    rows = list(csv.DictReader((REPORT / "coverage.csv").open()))
    details = data("integrity_checks")
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    for split, color in zip(["development", "validation", "test"], COLORS, strict=False):
        group = [r for r in rows if r["split"] == split]
        axes[0, 0].scatter(
            [float(r["radial_fraction"]) for r in group],
            [float(r["radius_mm"]) for r in group],
            s=10,
            label=split,
            color=color,
            alpha=0.7,
        )
    axes[0, 0].set(
        title="Anatomy coverage", xlabel="Source radius / head radius", ylabel="Head radius (mm)"
    )
    axes[0, 0].legend(fontsize=8)
    axes[0, 1].hist([float(row["weak_fraction"]) for row in rows], bins=20, color=TEAL)
    axes[0, 1].set(title="Weak events by anatomy", xlabel="Fraction at ≤1 dB", ylabel="Anatomies")
    axes[1, 0].bar(NAMES, [details["max_channel"].get(key, 0) for key in NAMES], color=GOLD)
    axes[1, 0].tick_params(axis="x", rotation=70, labelsize=7)
    axes[1, 0].set(title="Physical peak site", ylabel="Target windows")
    items = {
        k.removesuffix("_positive"): v
        for k, v in details["artifact"].items()
        if k.endswith("_positive")
    }
    axes[1, 1].bar(items.keys(), items.values(), color=DARK)
    axes[1, 1].tick_params(axis="x", rotation=60, labelsize=8)
    axes[1, 1].set(title="Artifact schedule per class", ylabel="Windows")
    fig.savefig(REPORT / "coverage.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    check()
    plot_metrics()
    plot_mass()
    plot_pairs()
    plot_waveforms()
    plot_costs()
    if (REPORT / "coverage.csv").exists():
        coverage()
