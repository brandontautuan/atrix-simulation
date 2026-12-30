"""Synthetic-only composition on a padded block. No path or user-supplied donor reader."""

from dataclasses import dataclass

import numpy as np
from common import NAMES, TOL
from scipy import signal

HZ = 500
BLOCK = 4 * HZ
N = 400
SOS = signal.butter(4, [0.5, 45], fs=HZ, btype="bandpass", output="sos")


@dataclass(frozen=True)
class Component:
    values: np.ndarray
    origin: str
    names: tuple = NAMES
    units: str = "uV"
    reference: str = "average"
    hz: int = HZ
    time0: int = 0

    def verify(self):
        if self.origin not in ("mock", "synthetic", "event"):
            raise PermissionError("Only generated components are permitted")
        if (self.names, self.units, self.reference, self.hz) != (NAMES, "uV", "average", HZ):
            raise ValueError("Metadata mismatch")
        if not isinstance(self.values, np.ndarray) or self.values.shape != (19, BLOCK):
            raise ValueError("Expected four-second padded signals")
        if (
            not np.isfinite(self.values).all()
            or abs(self.values.sum(0)).max() > TOL["reference_uv"]
        ):
            raise ValueError("Invalid samples or reference")


def compose(background, event):
    if not isinstance(background, Component) or not isinstance(event, Component):
        raise PermissionError("No signal files accepted")
    background.verify()
    event.verify()
    if background.origin not in ("synthetic", "mock") or event.origin != "event":
        raise PermissionError("An event-only component is required")
    if background.time0 != event.time0:
        raise ValueError("Clock mismatch")
    return background.values + event.values


def car(x):
    return x - x.mean(axis=-2, keepdims=True)


def process(x):
    return signal.resample_poly(signal.sosfiltfilt(SOS, car(x), axis=-1), 2, 5, axis=-1)


def phase(x, rng, shared):
    spectrum = np.fft.rfft(x)
    angle = rng.uniform(-np.pi, np.pi, (1 if shared else len(x), spectrum.shape[-1]))
    angle[:, 0] = 0
    if x.shape[-1] % 2 == 0:
        angle[:, -1] = 0
    return np.fft.irfft(spectrum * np.exp(1j * angle), n=x.shape[-1])


def invariants(x, y):
    f, g = map(np.fft.rfft, (x, y))
    scale = np.max(abs(f))
    cross = lambda v: v[:, None, :] * v[None, :, :].conj()
    return {
        "magnitude": np.max(abs(abs(f) - abs(g))) / scale,
        "cross": np.max(abs(cross(f) - cross(g))) / scale**2,
        "dc_nyquist": np.max(abs(f[:, [0, -1]] - g[:, [0, -1]])) / scale,
        "transient_ratio": np.max(abs(y)) / np.max(abs(x)),
    }


def support(center, sigma, tail, delay, amp):
    t = (np.arange(BLOCK) - center) / HZ
    x = np.exp(-0.5 * (t / sigma) ** 2) - tail * np.exp(-0.5 * ((t - delay) / 0.036) ** 2)
    left, right = center - 45, center + 150
    if left < 0 or right > BLOCK:
        raise ValueError("Incomplete temporal support")
    y = np.zeros(BLOCK)
    z = x[left:right] * signal.windows.tukey(right - left, 0.15)
    y[left:right] = amp * z / z.max()
    return y


def crop(rng, center, left, right):
    # Use a common 10 ms lattice to avoid fractional resampling offsets.
    starts = np.arange(0, 1001, 5)
    legal = starts[
        (center - starts >= 100)
        & (center - starts <= 900)
        & (starts <= left)
        & (starts + 1000 >= right)
    ]
    if not len(legal):
        raise ValueError("No common admissible crop")
    return int(rng.choice(legal))


def window(x, start):
    off = start * 2 // 5
    return x[..., off : off + N]
