"""Signal metrics on aligned epochs. All voltage measurements use microvolts."""

import numpy as np
from scipy import signal, stats

from .validation import BANDS

FREQ = np.arange(2, 31)
LAGS = np.arange(-20, 21)
TIME = np.arange(-100, 101)
Q = np.arange(1, 100) / 100


def prep(x, hz, already_filtered):
    if not already_filtered:
        band = signal.butter(4, [1.5, 30], fs=hz, btype="bandpass", output="sos")
        x = signal.sosfiltfilt(band, x, axis=-1)
    return signal.resample_poly(x, 200, hz, axis=-1)


def modality(x, key, metrics, profiles):
    # Center independently within each epoch, never across discontinuities.
    x = x - x.mean(axis=-1, keepdims=True)
    flat = x.transpose(1, 0, 2).reshape(x.shape[1], -1)
    covariance = flat @ flat.T / flat.shape[1]
    sd = np.sqrt(np.diag(covariance))
    if np.any(sd == 0):
        raise ValueError("Flat channel after filtering")
    corr = covariance / np.outer(sd, sd)
    tri = np.triu_indices(len(sd), 1)
    eigen = np.linalg.eigvalsh(covariance)
    amp = np.abs(x)
    metrics.update(
        {
            key + ".rms_uv": np.median(np.sqrt(np.mean(x * x, axis=-1))),
            key + ".p99_uv": np.percentile(amp, 99),
            key + ".peak_to_peak_uv": np.median(np.ptp(x, axis=-1)),
            key + ".abs_cov_uv2": np.mean(np.abs(covariance[tri])),
            key + ".abs_corr": np.mean(np.abs(corr[tri])),
            key + ".pc1_fraction": eigen[-1] / eigen.sum(),
            key + ".high_low_db": 10 * np.log10(np.mean(np.diff(x, axis=-1) ** 2) / np.mean(x * x)),
        }
    )
    f, psd = signal.welch(x, fs=200, nperseg=200, noverlap=100, axis=-1)
    power = psd.mean(axis=(0, 1))
    total = power[(f >= 2) & (f < 30)].sum()
    for band, (a, b) in BANDS.items():
        if a < 30:
            metrics[key + "." + band] = power[(f >= max(a, 2)) & (f < b)].sum() / total
    metrics[key + ".slope"] = np.polyfit(np.log(FREQ), np.log(power[FREQ]), 1)[0]
    profiles[key + "_psd"] = power[FREQ]
    profiles[key + "_amplitude"] = np.quantile(amp, Q)
    profiles[key + "_corr"] = np.quantile(corr[tri], Q)
    profiles[key + "_cov"] = np.quantile(covariance[tri], Q)
    return x


def coupled(eeg, depth, metrics, profiles):
    # Pooled within-epoch covariance, with zero-mean channels and a lagged control.
    a = eeg / eeg.std(axis=-1, keepdims=True)
    b = depth / depth.std(axis=-1, keepdims=True)
    pooled = lambda x: x.transpose(1, 0, 2).reshape(x.shape[1], -1)
    a1, b1 = pooled(a), pooled(b)
    r = a1 @ b1.T / a1.shape[1]
    metrics["cross.abs_corr"] = np.mean(np.abs(r))
    metrics["cross.p95_abs_corr"] = np.percentile(abs(r), 95)
    metrics["cross.abs_cov_uv2"] = np.mean(abs(pooled(eeg) @ pooled(depth).T / a1.shape[1]))
    # Shift the depth epochs, preserving the spike-locked ensemble waveform.
    null = a1 @ pooled(np.roll(b, 1, axis=0)).T / a1.shape[1]
    metrics["cross.excess_over_shuffle"] = np.mean(abs(r)) - np.mean(abs(null))
    # Average all channel-pair correlations by lag using FFT convolution.
    # Correlations are signed before taking absolute values to avoid per-epoch bias.
    n = a.shape[-1]
    length = 2 * n
    fa = np.fft.rfft(a, n=length, axis=-1)
    fb = np.fft.rfft(b, n=length, axis=-1)
    spectra = np.einsum("eif,ejf->ijf", fa, fb.conj(), optimize=True)
    lag = np.fft.irfft(spectra, n=length, axis=-1)[..., LAGS]
    curve = np.mean(abs(lag), axis=(0, 1)) / (len(a) * (n - abs(LAGS)))
    profiles["lag"] = curve
    metrics["cross.peak_lag_ms"] = LAGS[curve.argmax()] * 5
    metrics["cross.peak_abs_corr"] = curve.max()


def spike_metrics(eeg, depth, metrics, profiles):
    # t0 is the marked initial component, not necessarily the largest peak in the epoch.
    center = depth.shape[-1] // 2
    index = np.abs(depth[:, :, center]).argmax(axis=1)
    wave = depth[np.arange(len(depth)), index]
    peak = wave[:, center]
    aligned = wave * np.sign(peak[:, None])
    above = aligned >= abs(peak[:, None]) / 2
    right = np.cumprod(above[:, center:], axis=1).sum(axis=1)
    left = np.cumprod(above[:, center - 1 :: -1], axis=1).sum(axis=1)
    width = 5 * (left + right)
    contrast = 10 * np.log10(
        np.mean(wave[:, center - 5 : center + 6] ** 2, axis=1)
        / np.mean(wave[:, center - 80 : center - 40] ** 2, axis=1)
    )
    scalp = np.sqrt(np.mean(eeg**2, axis=1))
    scalp_contrast = 10 * np.log10(
        np.mean(scalp[:, center - 5 : center + 6] ** 2, axis=1)
        / np.mean(scalp[:, center - 80 : center - 40] ** 2, axis=1)
    )
    shape = aligned / abs(peak[:, None])
    metrics.update(
        {
            "spike.peak_uv": np.median(abs(peak)),
            "spike.width_ms": np.median(width),
            "spike.slow_wave_ratio": np.median(-shape[:, center + 8 : center + 40].min(axis=1)),
            "spike.depth_contrast_db": np.median(contrast),
            "spike.scalp_contrast_db": np.median(scalp_contrast),
            "spike.scalp_rms_uv": np.median(scalp[:, center]),
            "spike.scalp_depth_ratio": np.median(scalp[:, center] / abs(peak)),
            "spike.scalp_depth_rank": stats.spearmanr(scalp[:, center], abs(peak)).statistic,
        }
    )
    mean_wave = shape.mean(axis=0)
    metrics["spike.repeatability_db"] = 10 * np.log10(
        np.mean(mean_wave**2) / np.mean((shape - mean_wave) ** 2)
    )
    profiles["depth_eta"] = mean_wave
    profiles["scalp_eta"] = np.mean(scalp, axis=0)
    profiles["peak_distribution"] = np.quantile(abs(peak), Q)
    profiles["width_distribution"] = np.quantile(width, Q)


def analyze(record, spikes, scalp=None):
    metrics, profiles = {}, {}
    depth = prep(record.seeg, record.hz, record.patient.startswith("nm000513:"))
    depth = modality(depth, "seeg", metrics, profiles)
    arrays = {"seeg": depth}
    if record.eeg is not None:
        picked = record.scalp if scalp is None else scalp
        scalp_data = record.eeg[:, [record.scalp.index(c) for c in picked]]
        eeg = prep(scalp_data, record.hz, record.patient.startswith("nm000513:"))
        eeg -= eeg.mean(axis=1, keepdims=True)
        eeg = modality(eeg, "eeg", metrics, profiles)
        arrays["eeg"] = eeg
        coupled(eeg, depth, metrics, profiles)
        if spikes:
            spike_metrics(eeg, depth, metrics, profiles)
    if not np.isfinite(list(metrics.values())).all():
        raise ValueError(f"Nonfinite metric for {record.patient}")
    return {k: float(v) for k, v in metrics.items()}, profiles, arrays
