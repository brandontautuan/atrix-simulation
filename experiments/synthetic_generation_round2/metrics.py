"""Fixed signal statistics. Only synthetic signals enter these routines."""

import numpy as np
from base import BANDS
from scipy import signal
from scipy.spatial.distance import pdist
from scipy.stats import rankdata
from score import descriptor, morphology


def spectrum(x, long=False):
    n = 800 if long else 400
    f, s = signal.welch(x, fs=200, nperseg=n, noverlap=n // 2, axis=-1)
    psd = s.mean(axis=0)
    fit = (f >= 2) & (f <= 30)
    slope = np.polyfit(np.log(f[fit]), np.log(psd[fit]), 1)[0]
    idx = (f >= 0.5) & (f < 45)
    prob = psd[idx] / psd[idx].sum()
    bands = np.array([psd[(f >= lo) & (f < hi)].sum() * f[1] for lo, hi in BANDS])
    return {
        "slope": slope,
        "bands": bands / bands.sum(),
        "power": bands,
        "entropy": -np.sum(prob * np.log(prob)) / np.log(len(prob)),
        "dominant_hz": f[idx][prob.argmax()],
        "psd": psd[f <= 45],
        "cutoff_fraction": psd[(f >= 42) & (f < 45)].sum() / psd[idx].sum(),
    }


def spatial(x, sites):
    cov = np.cov(x, bias=True)
    corr = np.corrcoef(x)
    eig = np.linalg.eigvalsh(cov).clip(min=0)
    prob = eig / eig.sum()
    pos = prob > 0
    tri = np.triu_indices(19, 1)
    dist = pdist(sites)
    return {
        "cov": cov,
        "corr": corr,
        "eigen": eig,
        "rank": np.exp(-np.sum(prob[pos] * np.log(prob[pos]))),
        "abs_cov": np.mean(abs(cov[tri])),
        "abs_corr": np.mean(abs(corr[tri])),
        "distance_r": np.corrcoef(dist, abs(corr[tri]))[0, 1],
        "channel_energy": np.mean(x * x, axis=1),
    }


def describe(blocks, sites):
    x = blocks.transpose(1, 0, 2).reshape(19, -1)
    rms = np.sqrt(np.mean(x**2))
    metrics = {**spectrum(x, True), **spatial(x, sites)}
    power = np.mean(blocks**2, axis=(1, 2))
    # Fixed RMS-relative burst threshold on the envelope of 8–18 Hz content.
    band = signal.butter(3, [8, 18], fs=200, btype="bandpass", output="sos")
    envelope = np.sqrt(np.mean(signal.sosfiltfilt(band, x) ** 2, axis=0))
    flags = envelope > 1.5 * np.sqrt(np.mean(envelope**2))
    runs = np.diff(
        np.flatnonzero(np.diff(np.r_[False, flags, False])).reshape(-1, 2), axis=1
    ).ravel()
    windows = blocks.reshape(len(blocks), 19, -1, 100)
    energy = np.mean(windows**2, axis=(1, 3))
    centered = blocks - blocks.mean(-1, keepdims=True)
    cov = centered @ centered.transpose(0, 2, 1) / blocks.shape[-1]
    variation = np.mean(np.linalg.norm(cov - cov.mean(0), axis=(1, 2))) / np.linalg.norm(
        cov.mean(0)
    )
    # Complex cross spectral matrix and magnitude squared coherence, 2–30 Hz.
    z = signal.stft(x, fs=200, nperseg=800, noverlap=400, boundary=None, padded=False)[2][:, 8:121]
    cross = np.einsum("ift,jft->ijf", z, z.conj(), optimize=True) / z.shape[-1]
    diag = np.real(np.einsum("iif->if", cross))
    coherence = np.mean(abs(cross) ** 2 / (diag[:, None, :] * diag[None, :, :]), axis=-1)
    metrics.update(
        rms=rms,
        quantiles=np.quantile(x, [0.001, 0.01, 0.05, 0.5, 0.95, 0.99, 0.999]),
        ptp=np.median(np.ptp(x, axis=1)),
        line=np.mean(abs(np.diff(blocks, axis=-1))),
        d1=np.std(np.diff(blocks, axis=-1)),
        d2=np.std(np.diff(blocks, n=2, axis=-1)),
        flat=np.mean(np.ptp(blocks, axis=-1) < 1e-10),
        saturation=np.mean(abs(x) >= 500),
        nonfinite=np.mean(~np.isfinite(x)),
        tail=np.max(abs(x)),
        reference=np.max(abs(x.sum(0))),
        occupancy=flags.mean(),
        burst_ms=np.mean(runs) * 5 if len(runs) else 0.0,
        variation=variation,
        energy_cv=energy.std() / energy.mean(),
        block_cv=power.std() / power.mean(),
        coherence=coherence,
        mean_coherence=np.mean(coherence[np.triu_indices(19, 1)]),
        cross_real=cross.mean(-1).real,
        cross_imag=cross.mean(-1).imag,
    )
    return metrics


def event_stats(ev, bg, sites, center):
    m = morphology(ev, bg)
    t = round(m["peak_s"] * 200)
    m["latency_ms"] = (m["peak_s"] - center) * 1000
    m["local_sharpness"] = np.max(abs(np.diff(ev, n=2, axis=-1)))
    m["extent"] = np.mean(abs(ev[:, t]) >= m["peak_uv"] * 0.5)
    m["multi_peaks"] = len(
        signal.find_peaks(abs(ev[np.argmax(abs(ev[:, t]))]), height=m["peak_uv"] * 0.5, distance=8)[
            0
        ]
    )
    m["bands"] = spectrum(ev)["bands"]
    m["descriptor"] = descriptor(m)
    m["full_trace"] = ev[np.argmax(abs(ev[:, t])), ::4] / m["peak_uv"]
    return m


def ranks(x, y):
    # One value per block. No fitted discrimination.
    known = np.array(y, dtype=bool)
    n = known.sum()
    fields = {
        "peak": np.max(abs(x), axis=(1, 2)),
        "line": np.mean(abs(np.diff(x, axis=-1)), axis=(1, 2)),
        "edge": np.mean(np.concatenate([x[:, :, :20], x[:, :, -20:]], axis=-1) ** 2, axis=(1, 2)),
        "energy": np.mean(x**2, axis=(1, 2)),
        "spectral": np.mean(abs(np.fft.rfft(x)[:, :, 16:60]) ** 2, axis=(1, 2)),
    }
    return {
        k: (rankdata(v)[known].sum() - n * (n + 1) / 2) / (n * (len(y) - n))
        for k, v in fields.items()
    }


def estimate(values):
    x = np.asarray(values, dtype=float)
    indices = np.random.default_rng(42).integers(len(x), size=(10000, len(x)))
    return {
        "mean": x.mean(),
        "ci95": np.quantile(x[indices].mean(axis=1), [0.025, 0.975]),
        "values": x,
    }


def near(x):
    y = x.reshape(len(x), -1)
    y = y - y.mean(1, keepdims=True)
    y /= np.linalg.norm(y, axis=1, keepdims=True)
    return np.max(abs(y @ y.T)[np.triu_indices(len(y), 1)])
