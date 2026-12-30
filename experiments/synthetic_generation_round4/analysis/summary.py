"""Format the main factorial results from the saved intervention tables."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit4 import ARMS, MODES, OUT, Y, read, rows


def main():
    raw = rows(OUT / "matched_anatomies.csv")
    effects = rows(OUT / "matched_effects.csv")
    idx = {(r["mode"], r["metric"], r["contrast"]): r for r in effects}
    lines = [
        "# Paired results by virtual anatomy",
        "",
        "Each bracket gives a 95% paired anatomy interval. The sensor manipulation has no gate. All other conditions are evaluated under the inherited criteria.",
        "",
        "| Mode | Arm | Residual pairing | Scalp contrast (dB) | Scalp center / pre power change | Depth center / pre power change |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for mode in MODES:
        groups = {a: [r for r in raw if r["mode"] == mode and r["arm"] == a] for a in ARMS}

        def value(a, key, groups=groups):
            return np.median([float(r[key]) for r in groups[a]])

        for arm in ARMS:
            powers = []
            for modality in ["eeg", "depth"]:
                q = []
                for period in ["center", "pre"]:
                    name = modality + "." + period + "_background"
                    q.append(f"{100 * (value(arm, name) / value('00', name) - 1):+.1f}%")
                powers.append(" / ".join(q))
            lines.append(
                f"| {mode} | {arm} | {value(arm, 'on.' + Y):.5f} | {value(arm, 'on.contrast'):.3f} | {powers[0]} | {powers[1]} |"
            )
    for mode in MODES:
        lines.extend(
            [
                "",
                f"## {mode}",
                "",
                "| Contrast | Injection on | Injection off | On minus off | Positive on | Without largest on |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for contrast in ["10-00", "11-01", "01-00", "11-10", "interaction", "11-00"]:

            def estimate(k, mode=mode, contrast=contrast):
                row = idx[mode, k + Y, contrast]
                return f"{float(row['estimate']):+.5f} [{float(row['lo']):+.5f}, {float(row['hi']):+.5f}]"

            on = idx[mode, "on." + Y, contrast]
            lines.append(
                f"| {contrast} | {estimate('on.')} | {estimate('off.')} | {estimate('net.')} | {on['n_positive']}/20 | {float(on['without_largest']):+.5f} |"
            )
    lines.extend(
        [
            "",
            "## Gate",
            "",
            "| Arm | Montage | Scalar passes | Joint passes | Unknown joint | Residual lower | Weak contrast (dB) | Gate |",
            "|---|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for key, modes in read(OUT / "gates.json").items():
        for mode, g in modes.items():
            scalar = sum(r["pass"] is True for r in list(g["metrics"].values())[:4])
            lines.append(
                f"| {key} | {mode} | {scalar}/4 | {g['joint_known_passes']}/7 | {g['joint_unknown']} | {g['residual_lower']:.5f} | {g['weak_contrast']:.3f} | {'Pass' if g['pass'] else 'Fail'} |"
            )
    (OUT / "results.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
