"""Freeze and score the development gate before any independent human signal is read."""

import json
from pathlib import Path

from audit import REPORT, ROOT, sha, write

HERE = Path(__file__).parent
GATE = {
    "candidate": "regional",
    "weak_case": "weak",
    "development": "nm000513:03–06. Earlier pilot/reference and all Round 2 subjects are ineligible for independent testing.",
    "independent": "nm000444/v1.0.7. Require a common clock, verified sample alignment, and blinded review of intracranial peaks with Koessler-compatible zero times.",
    "min_independent_people": 3,
    "criteria": {
        "cross.excess_over_shuffle": 0.01,
        "cross.residual_excess": 0.01,
        "cross.abs_corr": 0.015,
        "spike.scalp_contrast_db": 1.0,
    },
    "joint_metrics": [
        "spike.repeatability_db",
        "spike.peak_uv",
        "spike.width_ms",
        "seeg.abs_corr",
        "seeg.abs_cov_uv2",
        "seeg.theta",
        "eeg.rms_uv",
    ],
    "maximum_wasserstein_over_real_pair_median": 1.5,
    "minimum_joint_metrics": 5,
    "weak_max_contrast_db": 1.0,
    "note": "Project thresholds, fixed after inspecting development results. Require both matched and full checks, meaningful residual pairing and an independent pass. No clinical interpretation.",
}


def evaluate():
    report = json.loads((REPORT / "coupling.json").read_text())
    freeze = {
        **GATE,
        "sha256": {
            str(p.relative_to(ROOT)): sha(p)
            for p in [
                HERE / "mechanisms.py",
                HERE / "coupling.py",
                HERE / "gate.py",
                ROOT / "configs/round2.yaml",
                ROOT / "configs/validation.yaml",
                ROOT / "configs/local.yaml",
                ROOT / "configs/baseline.yaml",
            ]
        },
        "simulator": "41e23238cb2500853dfc04eab663ca3eea53ec7e",
        "development_report_sha256": sha(REPORT / "coupling.json"),
    }
    write(REPORT / "gate_lock.json", freeze)
    out = {}
    for mode in ["full", "matched"]:
        metrics = report["metrics"][mode][GATE["candidate"]]
        panel = report["intervals"][mode]

        def median(arm, key, panel=panel):
            return panel[arm][key]["median"]

        checks = {}
        for k, tol in GATE["criteria"].items():
            human, model = median("human", k), median(GATE["candidate"], k)
            checks[k] = {
                "human": human,
                "model": model,
                "gap": model - human,
                "pass": abs(model - human) <= tol,
            }
        joint = {key: metrics[key]["ratio"] for key in GATE["joint_metrics"]}
        n = sum(
            value is not None and value <= GATE["maximum_wasserstein_over_real_pair_median"]
            for value in joint.values()
        )
        residual = panel[GATE["candidate"]]["cross.residual_excess"]["ci95"][0]
        weak = median(GATE["weak_case"], "spike.scalp_contrast_db")
        out[mode] = {
            "checks": checks,
            "joint_ratios": joint,
            "joint_passes": n,
            "weak_contrast_db": weak,
            "residual_lower_bound": residual,
            "pass": bool(
                all(v["pass"] for v in checks.values())
                and n >= GATE["minimum_joint_metrics"]
                and residual > 0
                and weak <= GATE["weak_max_contrast_db"]
            ),
        }
    screen = json.loads((REPORT / "external_screen.json").read_text())
    assert screen["license"] == "CC-BY-NC-SA-4.0"
    write(
        REPORT / "gate_result.json",
        {
            "development": out,
            "external": "deferred",
            "reason": "The candidate must meet both development checks. Screened files have no documented independently reviewed, Koessler-compatible peak set. No external waveforms used.",
            "external_metadata_sha256": sha(REPORT / "external_screen.json"),
            "alternative": "nm000456 v1.0.1, 13 paired EMU patients. Research-only. Requires blinded manual interictal peak review and clock verification before use; not an existing equivalent benchmark.",
            "paired_training": "gated",
            "external_patient_count": 0,
        },
    )


if __name__ == "__main__":
    evaluate()
