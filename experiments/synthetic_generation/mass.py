"""Small Jansen–Rit background pilot, deterministic RK4 with shared continuous drive."""

import numpy as np
from common import TOL
from scipy.special import expit


# mV, seconds, inverse seconds, and dimensionless connectivity.
def rhs(z, p):
    y0, y1, y2, v0, v1, v2 = z
    a, b, A, B, C = 100.0, 50.0, 3.25, 22.0, 135.0

    def sigmoid(x):
        return 5 * expit(0.56 * (x - 6))

    return np.array(
        [
            v0,
            v1,
            v2,
            A * a * sigmoid(y1 - y2) - 2 * a * v0 - a * a * y0,
            A * a * (p + 0.8 * C * sigmoid(C * y0)) - 2 * a * v1 - a * a * y1,
            B * b * 0.25 * C * sigmoid(0.25 * C * y0) - 2 * b * v2 - b * b * y2,
        ]
    )


def solve(drive, substeps):
    z = np.zeros((6, drive.shape[1]))
    out = np.empty_like(drive)
    dt = 0.002 / substeps
    for i, p in enumerate(drive):
        for _ in range(substeps):
            a = rhs(z, p)
            b = rhs(z + a * dt / 2, p)
            c = rhs(z + b * dt / 2, p)
            d = rhs(z + c * dt, p)
            z += dt * (a + 2 * b + 2 * c + d) / 6
        out[i] = z[1] - z[2]
    return out[1000:].T


def pilot():
    # Three independent columns per draw, 2 s burn-in + 4 s retained.
    rng = np.random.default_rng(8729)
    drive = rng.uniform(110, 170, (3000, 12))
    x, y = solve(drive, 2), solve(drive, 4)
    finite = np.isfinite(y).all(1)
    saturated = np.mean((y < -5) | (y > 17), axis=1) > 0.95
    err = np.linalg.norm(x - y, axis=1) / np.linalg.norm(y, axis=1)
    result = {
        "seed": 8729,
        "n": len(y),
        "invalid": int((~finite).sum()),
        "saturated": int(saturated.sum()),
        "step_ms": [1, 0.5],
        "relative_error": err,
        "stable": bool(np.max(err) < TOL["mass_relative_rms"]),
        "burn_in_s": 2,
        "drive_hz": [110, 170],
        "mapping": "centered y1-y2 mV times 10 nAm/mV",
    }
    return (y - y.mean(1, keepdims=True)) * 10, result
