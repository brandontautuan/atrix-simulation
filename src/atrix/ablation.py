"""Simulator-only perturbations. No human data or objective function is used."""

from dataclasses import replace

import numpy as np

from .cli import bundles
from .recording import save_json
from .study_data import bipolar, simulated
from .study_metrics import analyze


def perturbations(root, plan):
    results = []
    for seed in plan["seeds"]:
        originals = simulated(root, {**plan, "seeds": [seed]}, "spikes")
        for (_, pair), record in zip(bundles(root / "spikes" / str(seed)), originals, strict=True):
            if record.run != str(seed) or record.patient != pair.meta["patient"]:
                raise ValueError("Mismatched simulation")
            n = len(record.seeg)
            rng = np.random.default_rng(seed)
            changes = {
                "fixed": np.ones(n),
                "variable_amplitude": rng.lognormal(-0.125, 0.5, size=n),
            }
            for key, scale in changes.items():
                arrays = {}
                for name in ("eeg", "seeg"):
                    truth = pair.truth[name + "_event_uv"]
                    x = getattr(pair, name).data
                    # Scale the same latent event in both modalities; background is fixed.
                    delta = truth * (np.repeat(scale, record.hz) - 1)
                    arrays[name] = (x + delta).reshape(len(x), n, -1).transpose(1, 0, 2)
                depth, _ = bipolar(arrays["seeg"], pair.seeg.names)
                condition = replace(record, eeg=arrays["eeg"], seeg=depth)
                metrics, _, _ = analyze(condition, True)
                results.append(
                    {"patient": record.patient, "seed": seed, "condition": key, "metrics": metrics}
                )
    keys = [
        "spike.peak_uv",
        "spike.scalp_contrast_db",
        "spike.repeatability_db",
        "cross.abs_corr",
        "cross.excess_over_shuffle",
    ]
    summary = {
        k: {
            mode: float(np.median([r["metrics"][k] for r in results if r["condition"] == mode]))
            for mode in ("fixed", "variable_amplitude")
        }
        for k in keys
    }
    save_json(
        root / "report/ablation.json",
        {"log_amplitude_sd": 0.5, "summary": summary, "runs": results},
    )
    return summary
