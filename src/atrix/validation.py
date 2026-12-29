"""Patient-level descriptive comparisons. No classifier or inferred clinical labels."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal, stats

from .external import vep
from .recording import save_json

RATE = 200
SCALP = ["F3", "F4", "C3", "C4", "O1", "O2", "A1", "A2"]
BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 45)}
LAGS = np.arange(-20, 21)
WINDOW = np.arange(-40, 41)


def filtered(x, hz):
    if hz < 100:
        raise ValueError("Validation needs at least 100 Hz")
    y = signal.resample_poly(x, RATE, hz, axis=-1)
    sos = signal.butter(3, [1, 45], fs=RATE, btype="bandpass", output="sos")
    return signal.sosfiltfilt(sos, y, axis=-1)


def summarize(x):
    f, psd = signal.welch(x, fs=RATE, nperseg=400, noverlap=200, axis=-1)
    power = psd.mean(axis=(0, 1))
    total = power[(f >= 1) & (f < 45)].sum()
    corr = np.mean([np.abs(np.corrcoef(ep)[np.triu_indices(ep.shape[0], 1)]) for ep in x])
    metrics = {
        "rms_uv": float(np.median(np.sqrt(np.mean(x**2, axis=-1)))),
        "p99_abs_uv": float(np.percentile(np.abs(x), 99)),
        "mean_abs_corr": float(corr),
    }
    for band, (a, b) in BANDS.items():
        metrics[band + "_fraction"] = float(power[(f >= a) & (f < b)].sum() / total)
    return metrics, power


def cross(eeg, seeg):
    # Compare all channel pairs, then aggregate absolute correlation at each lag.
    profiles = []
    for a, b in zip(eeg, seeg, strict=True):
        a = a / a.std(axis=-1, keepdims=True)
        b = b / b.std(axis=-1, keepdims=True)
        curve = []
        for lag in LAGS:
            a1 = a[:, 20 + lag : a.shape[1] - 20 + lag]
            b1 = b[:, 20:-20]
            curve.append(np.abs(a1 @ b1.T / a1.shape[1]).mean())
        profiles.append(curve)
    curve = np.mean(profiles, axis=0)
    return {
        "zero_lag_abs": float(curve[20]),
        "peak_lag_ms": int(LAGS[curve.argmax()] * 5),
        "peak_abs": float(curve.max()),
    }, curve


def candidates(depth):
    # The strongest excursion relative to each channel's median absolute deviation.
    scale = stats.median_abs_deviation(depth, axis=1, scale="normal")
    if np.any(scale == 0):
        raise ValueError("Flat SEEG channel")
    z = np.abs(depth) / scale[:, None]
    peaks, _ = signal.find_peaks(z.max(axis=0), height=4, distance=100)
    return [(int(t), int(z[:, t].argmax())) for t in peaks if 40 <= t < depth.shape[1] - 40]


def triggered(epochs, known=None):
    waves, widths, contrasts, amplitudes = [], [], [], []
    for i, (a, b) in enumerate(epochs):
        if known is None:
            triggers = candidates(b)
        else:
            triggers = [
                (t, int(np.argmax(np.abs(b[:, t])))) for t in known[i] if 40 <= t < b.shape[1] - 40
            ]
        for t, ch in triggers:
            polarity = np.sign(b[ch, t])
            wave = polarity * b[ch, t + WINDOW]
            if wave[40] <= 0:
                continue
            widths.append(
                5 * np.count_nonzero(np.cumprod(wave[40:] >= wave[40] / 2))
                + 5 * np.count_nonzero(np.cumprod(wave[39::-1] >= wave[40] / 2))
            )
            amplitudes.append(wave[40])
            contrasts.append(10 * np.log10(np.mean(wave[35:46] ** 2) / np.mean(wave[:20] ** 2)))
            waves.append([wave / wave[40], np.sqrt(np.mean(a[:, t + WINDOW] ** 2, axis=0))])
    metrics = {"count": len(waves)}
    if waves:
        metrics.update(
            half_height_ms=float(np.median(widths)),
            peak_uv=float(np.median(amplitudes)),
            peak_to_pre_db=float(np.median(contrasts)),
        )
    return metrics, np.mean(waves, axis=0) if waves else None


def analyze(pair):
    synthetic = pair.meta["kind"] == "synthetic"
    if synthetic:
        duration = pair.eeg.data.shape[1] / pair.eeg.hz
        intervals = [
            (start, min(start + 8, duration))
            for start in np.arange(0, duration, 8)
            if min(start + 8, duration) - start >= 4
        ]
        if len({b - a for a, b in intervals}) > 1:
            intervals = intervals[:-1]
    else:
        intervals = [
            (e["onset"], e["onset"] + e["duration"])
            for e in pair.events
            if e["eeg_original"]["Artifact"] == "0"
        ]
    if not intervals:
        raise ValueError("No eligible epochs")
    arrays = {}
    output = {
        "patient": pair.meta["patient"],
        "split": pair.meta["split"],
        "epochs": len(intervals),
        "warnings": pair.meta.get("warnings", []),
        "native_hz": [pair.eeg.hz, pair.seeg.hz],
        "native_channels": [len(pair.eeg.names), len(pair.seeg.names)],
    }
    for key, sig in [("eeg", pair.eeg), ("seeg", pair.seeg)]:
        data = sig.data
        if key == "eeg":
            data = data[[sig.names.index(c) for c in SCALP]]
        if sig.reference != "bipolar":
            data = data - data.mean(axis=0)
        x = np.stack(
            [filtered(data[:, round(a * sig.hz) : round(b * sig.hz)], sig.hz) for a, b in intervals]
        )
        arrays[key] = x
        output[key], arrays[key + "_psd"] = summarize(x)
        if synthetic:
            clean = pair.truth[key + "_clean_uv"]
            noise = pair.truth[key + "_noise_uv"]
            energy = np.sum(noise**2)
            output[key]["clean_to_noise_db"] = (
                float(10 * np.log10(np.sum(clean**2) / energy))
                if energy and np.any(clean)
                else None
            )
    output["cross"], arrays["lag"] = cross(arrays["eeg"], arrays["seeg"])
    epochs = list(zip(arrays["eeg"], arrays["seeg"], strict=True))
    output["excursions"], arrays["eta"] = triggered(epochs)
    if synthetic:
        output["focus_mm"] = pair.meta["config"]["sources"][0]["xyz_mm"]
        output["skull_s_m"] = pair.meta["config"]["head"]["conductivity_s_m"][2]
        peaks = [
            e["peak_sample"] / pair.meta["source_hz"]
            for e in pair.events
            if e["trial_type"] == "spike"
        ]
        known = [[round((t - a) * RATE) for t in peaks if a <= t < b] for a, b in intervals]
        output["known_spikes"], arrays["known_eta"] = triggered(epochs, known)
    return output, arrays


def compare(left, right):
    result = {}
    for group in ("eeg", "seeg", "cross", "excursions"):
        keys = set.intersection(*(set(r[group]) for r in left + right))
        for key in sorted(keys - {"clean_to_noise_db", "count"}):
            a, b = [[r[group][key] for r in sample] for sample in (left, right)]
            result[f"{group}.{key}"] = {
                "synthetic_median": float(np.median(a)),
                "real_median": float(np.median(b)),
                "wasserstein": float(stats.wasserstein_distance(a, b)),
            }
    return result


def plot(groups, path):
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), layout="constrained")
    for name, color, records in groups:
        for i, key in enumerate(("eeg", "seeg")):
            psd = np.array([r[key + "_psd"] for r in records])
            psd = psd[:, 2:91]
            f = np.arange(2, 91) / 2
            axes[0, i].semilogy(f, psd.mean(axis=0), color=color, label=name)
            axes[0, i].fill_between(
                f, *np.percentile(psd, [25, 75], axis=0), alpha=0.18, color=color
            )
            axes[0, i].set(
                xlim=(1, 45), title=key.upper() + " power spectrum", xlabel="Hz", ylabel="µV²/Hz"
            )
        axes[0, 2].plot(
            LAGS * 5, np.mean([r["lag"] for r in records], axis=0), color=color, label=name
        )
        waves = [r["eta"] for r in records if r["eta"] is not None]
        if waves:
            for i in range(2):
                axes[1, i].plot(WINDOW * 5, np.mean(waves, axis=0)[i], color=color, label=name)
        axes[1, 2].scatter(
            [np.sqrt(np.mean(r["eeg"] ** 2)) for r in records],
            [np.sqrt(np.mean(r["seeg"] ** 2)) for r in records],
            color=color,
            label=name,
        )
    axes[0, 2].set(
        title="Cross-modal absolute correlation", xlabel="EEG lag (ms)", ylabel="Mean |r|"
    )
    axes[1, 0].set(
        title="SEEG excursion average", xlabel="Time (ms)", ylabel="Peak-normalized voltage"
    )
    axes[1, 1].set(title="Scalp RMS at depth excursions", xlabel="Time (ms)", ylabel="µV")
    axes[1, 2].set(title="Patient variation", xlabel="EEG RMS (µV)", ylabel="SEEG RMS (µV)")
    for ax in axes.flat:
        ax.grid(alpha=0.18)
        ax.legend(frameon=False)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def report(synthetic, real, output: Path, vep_path=None):
    results = {}
    groups = []
    for name, color, inputs, kind in [
        ("Synthetic", "#007c85", synthetic, "synthetic"),
        ("Human", "#bf5425", real, "original_real"),
    ]:
        metrics, arrays, seen = [], [], set()
        for path, pair in inputs:
            if pair.meta["kind"] != kind or pair.meta["patient"] in seen:
                raise ValueError("Expected distinct patients of the specified origin")
            seen.add(pair.meta["patient"])
            row, data = analyze(pair)
            row["bundle_sha256"] = json.loads((path / "metadata.json").read_text())["sha256"]
            metrics.append(row)
            arrays.append(data)
        if not metrics:
            raise ValueError("Empty group")
        results[name] = metrics
        groups.append((name, color, arrays))
    results["comparison"] = compare(results["Synthetic"], results["Human"])
    for name, _, records in groups:
        curves = [r["eta"] for r in records if r["eta"] is not None]
        if curves:
            results[name + "_eta"] = np.mean(curves, axis=0).tolist()
    known = [r["known_eta"] for r in groups[0][2] if r["known_eta"] is not None]
    if known:
        results["known_spike_eta"] = np.mean(known, axis=0).tolist()
    results["time_ms"] = (WINDOW * 5).tolist()
    results["lag_ms"] = (LAGS * 5).tolist()
    results["lag_curves"] = {
        name: np.mean([r["lag"] for r in records], axis=0).tolist() for name, _, records in groups
    }
    if vep_path:
        depth = filtered(vep(vep_path, False), 1000)
        metrics, wave = triggered([(np.zeros((1, depth.shape[1])), depth)])
        metrics.pop("peak_uv", None)
        results["VEP"] = {
            "subject": "001",
            "reference": "bipolar",
            "excursions": metrics,
            "normalized_eta": wave[0].tolist() if wave is not None else None,
        }
    output.mkdir(parents=True, exist_ok=False)
    save_json(output / "metrics.json", results)
    plot(groups, output / "comparison.png")
    table = [
        "# Descriptive comparison",
        "",
        "Patient medians and one-dimensional Wasserstein distances.",
        "",
        "| Metric | Synthetic | Human | Distance |",
        "|---|---:|---:|---:|",
    ]
    for key, row in results["comparison"].items():
        table.append(
            f"| {key} | {row['synthetic_median']:.4g} | {row['real_median']:.4g} | {row['wasserstein']:.4g} |"
        )
    table.extend(
        [
            "",
            "Excursions are threshold detections. Human trials have no adjudicated spike labels.",
            "",
            "![Signal comparisons](comparison.png)",
            "",
        ]
    )
    (output / "README.md").write_text("\n".join(table))
    print("Saved", output)
