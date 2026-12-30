"""Jansen–Rit numerical convergence on identical piecewise constant inputs."""

import time

import numpy as np
from base import REPORT, dump, note, rng
from scipy import signal
from scipy.special import expit


def rhs(z, p, A):
    y, e, i, v, w, u = z

    def s(x):
        return 5 * expit(0.56 * (x - 6))

    return np.array(
        [
            v,
            w,
            u,
            A * 100 * s(e - i) - 200 * v - 10000 * y,
            A * 100 * (p + 108 * s(135 * y)) - 200 * w - 10000 * e,
            22 * 50 * 33.75 * s(33.75 * y) - 100 * u - 2500 * i,
        ]
    )


def simulate(drive, A, steps):
    dt = 0.002 / steps
    z = np.zeros((6, drive.shape[1]))
    y = np.empty_like(drive)
    for j, p in enumerate(drive):
        for _ in range(steps):
            a = rhs(z, p, A)
            b = rhs(z + dt * a / 2, p, A)
            c = rhs(z + dt * b / 2, p, A)
            d = rhs(z + dt * c, p, A)
            z += dt * (a + 2 * b + 2 * c + d) / 6
        y[j] = z[1] - z[2]
    return y.T


def grid():
    start = time.perf_counter()
    regimes = [(a, p) for a in [3.0, 3.25, 3.5] for p in [110, 140, 170]]
    drive = rng(0, 0, 91).uniform(-30, 30, (4000, 9)) + [p for a, p in regimes]
    A = np.array([a for a, p in regimes])
    x = simulate(drive, A, 2)[:, 2000:]
    y = simulate(drive, A, 4)[:, 2000:]
    z = simulate(drive[1000:], A, 4)[:, 1000:]
    rows = []
    for k, (gain, rate) in enumerate(regimes):
        wave = y[k]
        error = np.linalg.norm(x[k] - wave) / np.linalg.norm(wave)
        burn = np.linalg.norm(z[k] - wave) / np.linalg.norm(wave)
        rms_error = abs(np.std(x[k]) / np.std(wave) - 1)
        f, s = signal.welch(wave, fs=500, nperseg=1000)
        peak = s[1:].max() / s[1:].sum()
        reasons = []
        if not np.isfinite(wave).all() or np.max(abs(wave)) > 100:
            reasons.append("unstable")
        if np.std(wave) < 1e-6:
            reasons.append("flat")
        if np.mean((wave < -5) | (wave > 17)) > 0.95:
            reasons.append("saturated")
        if peak > 0.95:
            reasons.append("periodic only")
        if max(error, burn) > 0.05 or rms_error > 0.1:
            reasons.append("step or burn-in sensitivity")
        rows.append(
            {
                "gain_mv": gain,
                "drive_hz": rate,
                "relative_wave_error": error,
                "burn_error": burn,
                "rms_error": rms_error,
                "peak_fraction": peak,
                "dominant_hz": f[1:][np.argmax(s[1:])],
                "rms_mv": np.std(wave),
                "reasons": reasons,
                "eligible": not reasons,
            }
        )
    path = REPORT / "mass_grid.json"
    dump(
        path,
        {
            "rows": rows,
            "step_ms": [1, 0.5],
            "burn_s": [2, 4],
            "duration_s": 4,
            "example_mv": y[:, ::4],
            "spectra": signal.welch(y, fs=500, nperseg=1000)[1][:, :91],
        },
    )
    note("2-mass", "complete", start, [path], eligible=sum(r["eligible"] for r in rows))
    print("Mass grid", [(r["gain_mv"], r["drive_hz"], r["reasons"]) for r in rows])


if __name__ == "__main__":
    grid()
