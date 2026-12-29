"""Preprocessing diagnostics using a fixed training-only sample and unlabeled pools."""

import json

import numpy as np
import pandas as pd
from audit import OUT, REPORT, SCALP, write
from model import noise_control
from scipy import signal


def summarize(x):
    f, p = signal.welch(x, fs=200, nperseg=200, axis=-1)
    p = p.mean(axis=(0, 1))
    total = p[(f >= 1) & (f < 45)].sum()
    sample = x.transpose(1, 0, 2).reshape(6, -1)
    rms = np.sqrt(np.mean(x**2, axis=-1))
    power = np.mean(x**2, axis=1)
    contrast = 10 * np.log10(np.mean(power[:, 95:106], axis=1) / np.mean(power[:, 20:60], axis=1))
    return {
        "n": len(x),
        "median_rms_uv": float(np.median(rms)),
        "rms_by_channel_uv": np.median(rms, axis=0).tolist(),
        "center_to_early_db": float(np.median(contrast)),
        "covariance_uv2": np.cov(sample).tolist(),
        "correlation": np.corrcoef(sample).tolist(),
        "psd_uv2_per_hz": p[1:46].tolist(),
        "bands": {
            name: float(p[(f >= lo) & (f < hi)].sum() / total)
            for name, lo, hi in [
                ("delta", 1, 4),
                ("theta", 4, 8),
                ("alpha", 8, 13),
                ("beta", 13, 30),
                ("low_gamma", 30, 45),
            ]
        },
    }


def main():
    folds = json.loads((REPORT / "folds.json").read_text())
    table = pd.read_csv(REPORT / "trials.csv")
    pieces = []
    indices = {}
    for f in folds:
        s = f["subject"]
        if f["split"] != "original" or f["fold"] != 0:
            continue
        ids = f["train"][:16]
        assert not set(ids) & set(f["test"])
        indices[s] = table[table.subject == s].iloc[ids].trial_id.tolist()
        pieces.append(np.load(OUT / "inputs" / (s + ".npy"))[ids].reshape(-1, 6, 200))
    synthetic = np.load(OUT / "inputs/synthetic.npy")[:480]
    sur = noise_control(synthetic, 713)
    np.testing.assert_allclose(
        abs(np.fft.rfft(sur)), abs(np.fft.rfft(synthetic)), rtol=1e-4, atol=1e-4
    )
    write(
        REPORT / "domain.json",
        {
            "channels": SCALP,
            "human_fold": 0,
            "human_trial_keys": indices,
            "human": summarize(np.concatenate(pieces)),
            "synthetic": summarize(synthetic),
            "surrogate": summarize(sur),
            "augmentation": "None. Surrogate randomizes phases independently.",
            "center_to_early_db": "Center sample 100 +/-5 versus samples 20..59. Human window center is not a spike onset.",
            "frequency_hz": list(range(1, 46)),
        },
    )


if __name__ == "__main__":
    main()
