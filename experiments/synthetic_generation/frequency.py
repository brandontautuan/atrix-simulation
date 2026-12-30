"""Optional structured frequency control. Known on-grid constituents, no fitted predictor."""

import numpy as np
from common import REPORT, write


def main():
    rng = np.random.default_rng(97201)
    t = np.arange(400) / 200
    rows = []
    for i in range(24):
        bins = rng.choice(np.arange(2, 90), rng.integers(2, 9), replace=False)
        phase = rng.uniform(-np.pi, np.pi, len(bins))
        amp = rng.uniform(0.1, 10, len(bins))
        x = (amp[:, None] * np.sin(np.pi * bins[:, None] * t + phase[:, None])).sum(0)
        spectrum = 2 * abs(np.fft.rfft(x)) / len(x)
        recovered = np.flatnonzero(spectrum > 1e-9)
        assert np.array_equal(np.sort(bins), recovered)
        rows.append(
            {
                "draw": i,
                "frequencies_hz": bins / 2,
                "amplitude_uv": amp,
                "phase_rad": phase,
                "max_amplitude_error_uv": np.max(abs(spectrum[bins] - amp)),
            }
        )
    write(
        REPORT / "frequency.json",
        {
            "seed": 97201,
            "sampling_hz": 200,
            "n_samples": 400,
            "scope": "Off-pipeline on-grid sine mixture control",
            "rows": rows,
        },
    )


if __name__ == "__main__":
    main()
