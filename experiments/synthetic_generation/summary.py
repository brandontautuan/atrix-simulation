"""Report eligible comparisons and verify the saved release. No waveform readers outside the pilot."""

import csv
import json

import numpy as np
from common import HERE, LOCK, REPORT, ROOT, RUN, check, sha, write


def main():
    check()
    results = json.loads((REPORT / "scorecard.json").read_text())
    paired = json.loads((REPORT / "physiology.json").read_text())
    old = json.loads((ROOT / "reports/round3_transfer/gate_result.json").read_text())
    for mode in ["full", "matched"]:
        historic = old["development"][mode]
        observed = paired["arms"]["regional"]["gate"][mode]
        assert (
            observed["passed"] == historic["pass"]
            and observed["joint_passes"] == historic["joint_passes"]
        )
        assert all(
            np.isclose(observed["joint"][k], v, atol=1e-7, rtol=0)
            for k, v in historic["joint_ratios"].items()
        )
    rows = []
    for arm, v in results["arms"].items():
        for key in [
            "peak_uv",
            "width_ms",
            "rise_ms",
            "fall_ms",
            "slow_fraction",
            "contrast_db",
            "weak",
            "peak_s",
        ]:
            stat = v[key]
            rows.append(
                {
                    "arm": arm,
                    "metric": key,
                    "value": stat["mean"],
                    "lower": stat["ci95"][0],
                    "upper": stat["ci95"][1],
                    "n_anatomies": stat["n"],
                    "eligibility": "synthetic only",
                    "donor_minutes": 0,
                }
            )
        for key in ["rms_uv", "slope", "abs_cov_uv2", "abs_corr"]:
            stat = v["full_signal"][key]
            rows.append(
                {
                    "arm": arm,
                    "metric": key,
                    "value": stat["mean"],
                    "lower": stat["ci95"][0],
                    "upper": stat["ci95"][1],
                    "n_anatomies": stat["n"],
                    "eligibility": "synthetic only",
                    "donor_minutes": 0,
                }
            )
    for arm in "BD":
        for metric in ["component recombination", "human realism", "paired physiology"]:
            rows.append(
                {
                    "arm": arm,
                    "metric": metric,
                    "eligibility": {
                        "component recombination": "mock only",
                        "human realism": "blocked",
                        "paired physiology": "inapplicable",
                    }[metric],
                    "donor_minutes": 192 * 4 / 60,
                }
            )
    for arm, record in paired["arms"].items():
        for mode, values in record["results"].items():
            for key in [*LOCK["criteria"], *LOCK["joint_metrics"]]:
                item = values[key]
                rows.append(
                    {
                        "arm": arm,
                        "metric": key,
                        "mode": mode,
                        "value": item["median"],
                        "lower": item["ci95"][0],
                        "upper": item["ci95"][1],
                        "n_anatomies": 5,
                        "eligibility": "saved Koessler aggregate",
                        "human": item["human"],
                        "normalized_distance": item["ratio"],
                        "donor_minutes": 0,
                    }
                )
    with (REPORT / "comparison.csv").open("w") as fp:
        writer = csv.DictWriter(
            fp, fieldnames=sorted(set().union(*(r.keys() for r in rows))), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
    files = [
        *sorted(HERE.glob("*.py")),
        *sorted(p for p in REPORT.iterdir() if p.name != "hashes.json" and p.is_file()),
    ]
    paths = {str(p.relative_to(ROOT)): sha(p) for p in files}
    manifest = json.loads((REPORT / "manifest.json").read_text())
    for row in manifest:
        path = RUN / "pilot" / (row["id"] + ".npz")
        assert sha(path) == row["archive_sha256"]
    with np.load(REPORT / "example.npz", allow_pickle=False) as x:
        for arm in "AC":
            assert (
                np.max(abs(x[arm + "_mixture_uv"] - x[arm + "_event_uv"] - x["background_uv"]))
                < 1e-10
            )
    write(REPORT / "hashes.json", paths)
    print(
        "Verified both original gates, 24 pilot archives and the portable example,",
        len(rows),
        "comparisons",
    )


if __name__ == "__main__":
    main()
