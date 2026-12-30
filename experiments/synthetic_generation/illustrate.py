"""Render the fixed pilot examples and aggregate scorecards, all in synthetic units."""

import json

import matplotlib.pyplot as plt
import numpy as np
from common import NAMES, REPORT, RUN, check, write

BLUE = "#087c91"
GOLD = "#bd6024"
INK = "#222e3e"


def figures(scores, physiology, manifest):
    rows = [(m, b) for m in manifest for b in m["blocks"] if b["target"]]
    idx = [
        np.random.default_rng(78).integers(len(rows)),
        np.argmin([b["C"]["peak_uv"] for _, b in rows]),
        np.argmax([b["C"]["peak_uv"] for _, b in rows]),
    ]
    fig, ax = plt.subplots(3, 2, figsize=(11, 8), layout="constrained")
    for j, (label, index) in enumerate(zip(["Random", "Smallest", "Largest"], idx, strict=True)):
        m, b = rows[index]
        with np.load(RUN / "pilot" / (m["id"] + ".npz"), allow_pickle=False) as f:
            i = b["block"]
            for k, arm in enumerate("AC"):
                e = f[f"{arm}_event_{i}"]
                ch = np.argmax(abs(e).max(axis=1))
                x = np.arange(400) / 200
                a = ax[j, k]
                a.plot(x, f[f"background_{i}"][ch], lw=0.85, color="#95a4ae", label="Background")
                a.plot(x, f[f"{arm}_{i}"][ch], lw=1, color=INK, label="Mixture")
                a.plot(x, e[ch], lw=1.25, color=[GOLD, BLUE][k], label="Event only")
                a.axvline(b["crop_s"], color="#777777", lw=0.75, ls=":")
                a.set_title(
                    f"{label} · {arm} · {b['event_id']} · {NAMES[ch]} · {b[arm]['peak_uv']:.1f} µV"
                )
                a.set_ylabel("µV")
                a.set_xlabel("Seconds")
                if j == 0 and k == 0:
                    a.legend(ncol=3, fontsize=8)
                if j == 0:
                    if k == 0:
                        example = {
                            "background_uv": f[f"background_{i}"],
                            "artifact_uv": f[f"artifact_{i}"],
                            "regional_uv": f[f"regional_{i}"],
                            "sharp_uv": f[f"sharp_{i}"],
                            "depth_background_uv": f[f"depth_bg_{i}"],
                            "depth_event_uv": f[f"depth_event_{i}"],
                            "event_nam": f[f"latent_{i}"],
                        }
                    example[arm + "_event_uv"] = e
                    example[arm + "_mixture_uv"] = f[f"{arm}_{i}"]
                    if k == 1:
                        np.savez_compressed(REPORT / "example.npz", **example)
                        write(
                            REPORT / "example.json",
                            {
                                "metadata": m,
                                "chosen_block": i,
                                "sample_rate": 200,
                                "event_nam_hz": 500,
                                "event_nam_support": "4 s padded block",
                                "case": "seed 78, one positive block, matched A/C",
                            },
                        )
    fig.savefig(REPORT / "waveforms.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(2, 3, figsize=(13, 8), layout="constrained")
    f = np.arange(1, 91) / 2
    for arm, color in zip("AC", [GOLD, BLUE], strict=True):
        r = scores["arms"][arm]
        ax[0, 0].loglog(f, r["full_signal"]["psd"][1:], label=arm, color=color)
        ax[0, 1].plot(np.arange(-40, 41) * 5, r["normalized"], color=color, label=arm)
        ax[0, 2].plot(np.arange(-40, 41) * 5, r["absolute"], color=color, label=arm)
        ax[1, 0].plot(
            range(19),
            [r["channel_counts"].get(ch, 0) for ch in NAMES],
            marker="o",
            ms=3,
            color=color,
            label=arm,
        )
        contrast = [r["strata"][f"peak_s-{i}"]["contrast_db"]["mean"] for i in range(4)]
        ax[1, 1].plot(range(len(contrast)), contrast, color=color, label=arm, marker="o")
        means = [r["distances"][key]["mean"] for key in ["within", "between", "nearest"]]
        ax[1, 2].bar(
            np.arange(3) + (-0.18 if arm == "A" else 0.18), means, 0.35, color=color, label=arm
        )
    ax[0, 0].loglog(
        f, scores["background"]["all"]["psd"][1:], label="Background", color=INK, ls="--"
    )
    labels = [
        ("Welch spectrum", "Hz", "µV²/Hz"),
        ("Peak-normalized shape", "ms", "Relative amplitude"),
        ("Absolute waveform", "ms", "µV"),
        ("Strongest channel", "Scalp site", "Events"),
        ("Contrast by actual peak time", "Peak time (s)", "dB"),
        ("Descriptor distances", "Pairing", "Distance"),
    ]
    for a, (title, x, y) in zip(ax.flat, labels, strict=True):
        a.set(title=title, xlabel=x, ylabel=y)
        a.legend(fontsize=8)
        a.grid(alpha=0.15)
    ax[1, 0].set_xticks(range(19), NAMES, rotation=65, fontsize=8)
    ax[1, 1].set_xticks(range(4), [".2–.6", ".6–1", "1–1.4", "1.4–1.8"])
    ax[1, 2].set_xticks(range(3), ["Within", "Between", "Nearest"])
    fig.savefig(REPORT / "scalp.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.6), layout="constrained")
    for a, label in zip(ax[:2], ["awake", "sleep"], strict=True):
        matrix = np.array(scores["background"][label]["covariance"])
        bound = np.max(abs(np.array(scores["background"]["all"]["covariance"])))
        image = a.imshow(matrix, vmin=-bound, vmax=bound, cmap="RdBu_r")
        a.set_title(f"{label.capitalize()} background · µV²")
        a.set_xticks(range(19), NAMES, rotation=90, fontsize=7)
        a.set_yticks(range(19), NAMES, fontsize=7)
    fig.colorbar(image, ax=ax[:2], shrink=0.78)
    a = ax[2]
    for arm, entry in physiology["arms"].items():
        row = entry["results"]["full"]
        x = row["spike.scalp_contrast_db"]["median"]
        y = row["cross.residual_excess"]["median"]
        color = GOLD if arm.startswith("bank") else BLUE
        a.scatter(x, y, color=color)
        if arm in [
            "original",
            "propagation",
            "mixed",
            "regional",
            "weak",
            "bank65",
            "bank90",
            "bank90_half",
        ]:
            offset = (-44, 5) if arm == "original" else (3, 4)
            a.annotate(arm, (x, y), xytext=offset, textcoords="offset points", fontsize=8)
    a.scatter(
        row["spike.scalp_contrast_db"]["human"],
        row["cross.residual_excess"]["human"],
        color=INK,
        marker="*",
        s=90,
        label="Koessler development",
    )
    a.set(
        title="Paired assay · full montage",
        xlabel="Scalp contrast (dB)",
        ylabel="Residual pairing difference",
    )
    a.legend(fontsize=8)
    fig.savefig(REPORT / "physiology.png", dpi=150)
    plt.close(fig)


def main():
    check()
    figures(
        *[
            json.loads((REPORT / (key + ".json")).read_text())
            for key in ["scorecard", "physiology", "manifest"]
        ]
    )


if __name__ == "__main__":
    main()
