"""Off-grid and on-grid tones with a known post-filter response."""

import time

import numpy as np
from base import REPORT, dump, note, rng
from components import process


def run():
    start = time.perf_counter()
    rows = []
    t = np.arange(2000) / 500
    for i in range(32):
        r = rng(0, 0, 501, i)
        f = r.choice(np.arange(4, 85, 3), 5, replace=False) / 2
        if i % 2:
            f += 0.13
        phase = r.uniform(-np.pi, np.pi, len(f))
        amplitudes = r.uniform(0.5, 8, len(f))
        waves = amplitudes[:, None] * np.sin(2 * np.pi * f[:, None] * t + phase[:, None])
        x = np.zeros((19, 2000))
        x[0] = waves.sum(0)
        x[1] = -x[0]
        measured = process(x)[0, 200:600]
        truth = []
        for wave in waves:
            y = x.copy()
            y[0], y[1] = wave, -wave
            truth.append(process(y)[0, 200:600])
        spectra = np.abs(np.fft.rfft(measured)) * 2 / 400
        idx = np.rint(f * 2).astype(int)
        rows.append(
            {
                "id": i,
                "freq_hz": f,
                "amplitude_uv": amplitudes,
                "phase_rad": phase,
                "post_filter_rms": np.sqrt(np.mean(np.array(truth) ** 2, 1)),
                "max_recombine": abs(measured - np.sum(truth, axis=0)).max(),
                "bin_width_hz": 0.5,
                "leakage_fraction": 1 - np.sum(spectra[idx] ** 2) / np.sum(spectra**2),
                "bin_peak_uv": spectra[idx],
            }
        )
    path = REPORT / "frequency.json"
    dump(path, rows)
    note("3-F", "complete", start, [path], samples=len(rows))


if __name__ == "__main__":
    run()
