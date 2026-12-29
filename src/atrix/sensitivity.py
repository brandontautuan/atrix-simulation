"""Post-hoc checks on the fixed validation exports. Never fit simulation parameters."""

import json
from pathlib import Path

import numpy as np

from .acquire import digest
from .recording import save_json
from .study_metrics import coupled, spike_metrics


def sensitivity(root: Path):
    folder = root / "human"
    entries = json.loads((folder / "manifest.json").read_text())
    rng = np.random.default_rng(713)
    requested = 14
    keys = [
        "cross.abs_corr",
        "cross.p95_abs_corr",
        "cross.excess_over_shuffle",
        "spike.peak_uv",
        "spike.width_ms",
        "spike.scalp_depth_ratio",
        "spike.scalp_contrast_db",
        "spike.repeatability_db",
    ]
    results = []
    for e in entries:
        if not e["patient"].startswith("nm000513:") or e["partition"] != "evaluation":
            continue
        path = folder / e["path"] / "epochs.npz"
        if digest(path) != e["sha256"]:
            raise ValueError("Invalid portable sample")
        with np.load(path, allow_pickle=False) as f:
            a, b = f["eeg"].astype(float), f["seeg"].astype(float)
        samples = []
        for _ in range(40):
            t = rng.choice(len(b), 32, replace=False)
            channels = rng.choice(b.shape[1], requested, replace=False)
            metrics = {}
            coupled(a[t], b[t][:, channels], metrics, {})
            spike_metrics(a[t], b[t][:, channels], metrics, {})
            samples.append([metrics[key] for key in keys])
        results.append({"patient": e["patient"], "run": e["path"], "values": np.array(samples)})
    patients = sorted({r["patient"] for r in results})
    per_patient = np.array(
        [np.mean([r["values"] for r in results if r["patient"] == p], axis=0) for p in patients]
    )
    reference = json.loads((root / "report/nm000513.json").read_text())["comparison"]
    medians = np.median(per_patient, axis=0)
    summary = {
        key: {
            "full_human": reference[key]["human"],
            "synthetic": reference[key]["synthetic"],
            "subsampled_human": float(np.median(medians[:, i])),
            "subsampled_human_iqr": np.percentile(medians[:, i], [25, 75]).tolist(),
        }
        for i, key in enumerate(keys)
    }
    save_json(
        root / "report/sensitivity.json",
        {
            "seed": 713,
            "draws": 40,
            "depth_channels": requested,
            "epochs": 32,
            "metrics": summary,
            "patients": patients,
            "keys": keys,
            "samples": per_patient.tolist(),
        },
    )
    return summary
