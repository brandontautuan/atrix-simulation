"""Create the audit tables and pictures from Round 3 synthetic results."""

import csv
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from shared import GATE, PLAN, REPORT, check, read, stats, table

X = "spike.scalp_contrast_db"
Y = "cross.residual_excess"
COLORS = {"R": "#345c99", "BG2": "#008671", "swap": "#b04a25"}
NAMES = {"R": "Regional", "BG2": "BG2", "swap": "Packets"}


def rows(name):
    with (REPORT / name).open() as f:
        return list(csv.DictReader(f))


def montage():
    raw = rows("legacy_runs.csv")
    results = []
    for j, sites in enumerate(PLAN["montages"]):
        groups = defaultdict(list)
        for row in raw:
            if int(row["montage"]) == j:
                groups[row["arm"], row["anatomy"]].append(row)
        for k in [
            X,
            Y,
            "cross.residual",
            "cross.residual_shifted",
            "cross.abs_corr",
            "cross.excess_over_shuffle",
            "A.contrast_db",
        ]:

            def values(arm, k=k, groups=groups):
                return np.array(
                    [
                        np.mean([float(row[k]) for row in groups[arm, s]])
                        for s in sorted({r["anatomy"] for r in raw})
                    ]
                )

            a, b = values("R"), values("BG2")
            result = stats(b - a, True)
            results.append(
                {
                    "montage": j,
                    "channels": len(sites),
                    "metric": k,
                    "R": np.median(a),
                    "BG2": np.median(b),
                    "delta": result["estimate"],
                    "lo": result["ci95"][0],
                    "hi": result["ci95"][1],
                    "n": len(a),
                }
            )
    table(REPORT / "montage.csv", results)


def scorecard(old, new):
    out = []
    for label in ["legacy", "fresh"]:
        for arm in ["R", "BG2"] if label == "legacy" else ["R", "BG2", "swap"]:
            for mode in ["full", "matched", "matched713"]:
                key = arm + "_" + mode
                gate = old["gates"][key] if label == "legacy" else new["gates"][arm][mode]
                data = old["historical_replay"][key] if label == "legacy" else gate["metrics"]
                for metric in [
                    *GATE["criteria"],
                    *GATE["joint_metrics"],
                    "residual_lower",
                    "weak_contrast",
                ]:
                    source = data.get(metric, {})
                    reference = source.get("human", source.get("reference"))
                    value = source.get("median", source.get("estimate"))
                    ci = source.get("ci95", [None, None])
                    bounds = source.get("ratio_bounds", [None, None])
                    ratio = source.get("ratio")
                    if metric in GATE["criteria"]:
                        limit = GATE["criteria"][metric]
                        passed = abs(source["gap"]) <= limit
                        rule = "absolute gap <="
                    elif metric in GATE["joint_metrics"]:
                        limit = GATE["maximum_wasserstein_over_real_pair_median"]
                        passed = ratio <= limit if label == "legacy" else source["pass"]
                        rule = "normalized distance <="
                    else:
                        value = gate[metric]
                        limit = 0 if metric == "residual_lower" else GATE["weak_max_contrast_db"]
                        passed = value > limit if metric == "residual_lower" else value <= limit
                        rule = "value >" if metric == "residual_lower" else "value <="
                    out.append(
                        {
                            "cohort": label,
                            "arm": arm,
                            "mode": mode,
                            "metric": metric,
                            "value": value,
                            "lo": ci[0],
                            "hi": ci[1],
                            "reference": reference,
                            "gap": source.get("gap"),
                            "ratio": ratio,
                            "ratio_lo": bounds[0],
                            "ratio_hi": bounds[1],
                            "rule": rule,
                            "limit": limit,
                            "result": "unknown" if passed is None else "pass" if passed else "fail",
                            "gate": "pass" if gate["pass"] else "fail",
                        }
                    )
    table(REPORT / "scorecard.csv", out)


def chart(old, new):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), layout="constrained", sharey=True)
    for ax, stage in zip(axes, ["legacy", "fresh"], strict=True):
        ref = old["historical_replay"]["R_full"]
        x, y = ref[X]["human"], ref[Y]["human"]
        dx, dy = GATE["criteria"][X], GATE["criteria"][Y]
        ax.add_patch(
            Rectangle(
                (x - dx, y - dy),
                2 * dx,
                2 * dy,
                facecolor="#dbede6",
                edgecolor="#648975",
                linestyle="--",
                label="Both tolerances",
            )
        )
        ax.scatter(x, y, c="#252525", marker="*", s=125, label="Saved reference", zorder=4)
        for arm in ["R", "BG2"] if stage == "legacy" else ["R", "BG2", "swap"]:
            m = (
                old["historical_replay"][arm + "_full"]
                if stage == "legacy"
                else new["gates"][arm]["full"]["metrics"]
            )
            key = "median" if stage == "legacy" else "estimate"
            xx, yy = m[X][key], m[Y][key]
            ax.errorbar(
                xx,
                yy,
                xerr=np.abs(np.array(m[X]["ci95"])[:, None] - xx),
                yerr=np.abs(np.array(m[Y]["ci95"])[:, None] - yy),
                fmt="o",
                capsize=3,
                color=COLORS[arm],
                label=NAMES[arm],
            )
        ax.set_title(
            "Historical replay · 5 heads" if stage == "legacy" else "Fresh confirmation · 20 heads"
        )
        ax.set_xlabel("Scalp contrast (dB)")
        ax.grid(alpha=0.17)
        ax.legend(fontsize=8, loc="upper left")
    axes[0].set_ylabel("Residual aligned minus shifted correlation")
    fig.savefig(REPORT / "tradeoff.png", dpi=175)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), layout="constrained")
    for j, (name, base, treatment) in enumerate(
        [("legacy", "R", "BG2"), ("confirmation", "BG2", "swap")]
    ):
        data = {(r["anatomy"], r["arm"]): r for r in rows(name + "_anatomies.csv")}
        ids = sorted({a for a, _ in data})
        for k, metric in enumerate([X, Y]):
            ax = axes[j, k]
            values = [float(data[a, treatment][metric]) - float(data[a, base][metric]) for a in ids]
            ax.axvline(0, c="#444444", lw=1)
            ax.barh(ids, values, color=COLORS[treatment])
            ax.invert_yaxis()
            ax.tick_params(axis="y", labelsize=8)
            ax.grid(axis="x", alpha=0.15)
            ax.set_xlabel("Contrast change (dB)" if not k else "Residual pairing change")
            ax.set_title(NAMES[treatment] + " minus " + NAMES[base])
    fig.savefig(REPORT / "paired_changes.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    check()
    legacy = read(REPORT / "legacy.json")
    confirmation = read(REPORT / "confirmation.json")
    montage()
    scorecard(legacy, confirmation)
    chart(legacy, confirmation)
