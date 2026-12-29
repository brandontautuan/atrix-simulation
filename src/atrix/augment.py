"""Conservative training-only augmentation. Never move or synthesize labels."""

from dataclasses import replace

import numpy as np

from .acquire import digest
from .recording import Pair, load
from .simulate import colored


def augment(parent, seed, gain=1.03, noise_fraction=0.02):
    original = load(parent)
    if original.meta["kind"] != "original_real" or original.meta["split"] != "train":
        raise ValueError("Augmentation requires an original training patient")
    if not 0.9 <= gain <= 1.1 or not 0 <= noise_fraction <= 0.05:
        raise ValueError("Use gain in [0.9,1.1] and noise fraction in [0,0.05]")
    rng = np.random.default_rng(seed)
    modified, quality = [], {}
    for name, sig in [("eeg", original.eeg), ("seeg", original.seeg)]:
        x = sig.data
        y = np.empty_like(x)
        cursor = 0
        for trial in original.events:
            start = round(trial["onset"] * sig.hz)
            end = start + round(trial["duration"] * sig.hz)
            if start != cursor or end <= start:
                raise ValueError("Trials must partition the recording")
            cursor = end
            segment = x[:, start:end]
            noise = colored(rng, segment.shape, sig.hz, 1)
            y[:, start:end] = (
                gain * segment + noise * segment.std(axis=1, keepdims=True) * noise_fraction
            )
        if cursor != x.shape[1]:
            raise ValueError("Incomplete trial coverage")
        before = x - x.mean(axis=1, keepdims=True)
        after = y - y.mean(axis=1, keepdims=True)
        corr = (before * after).mean(axis=1) / (before.std(axis=1) * after.std(axis=1))
        ratio = after.std(axis=1) / before.std(axis=1)
        if corr.min() < 0.995 or ratio.min() < 0.89 or ratio.max() > 1.11:
            raise ValueError("Augmentation failed preservation checks")
        quality[name] = {
            "min_correlation": float(corr.min()),
            "rms_ratio_range": [float(ratio.min()), float(ratio.max())],
        }
        modified.append(replace(sig, data=y))
    meta = dict(
        original.meta,
        kind="augmented_real",
        parent_sha256=digest(parent / "signals.npz"),
        parent_metadata_sha256=digest(parent / "metadata.json"),
        seed=seed,
        gain=gain,
        noise_fraction=noise_fraction,
        quality=quality,
    )
    return Pair(*modified, original.events, meta)
