"""Research fixtures. The same nuisance draws are used for both labels."""

import numpy as np
from base import HZ, N, rng
from components import car, support
from scipy import signal

ART = ["blink", "muscle", "movement", "mains", "pop", "drift", "combo"]
HARD = ["sharp", "burst", "impulse"]


def schedule(a, p):
    r = rng(a, p, 3)
    categories = ["clean", HARD[(a + p) % 3], ART[(a + p) % 7], ART[(a + p + 3) % 7]]
    slots = []
    for j, kind in enumerate(categories):
        center = int(r.integers(750, 1251))
        state = ["awake", "sleep", "sleep", "transition"][j]
        level = [0.5, 1.0, 2.0][(a + p + j) % 3]
        gap = int(r.integers(45, 201)) if p % 4 == 3 and j == 3 else 0
        for on in [True, False]:
            slots.append(
                {
                    "slot": j,
                    "target": on,
                    "center": center,
                    "kind": kind,
                    "state": state,
                    "severity": level,
                    "gap": gap,
                }
            )
    r.shuffle(slots)
    return slots


def sample(kind, sites, r, center, level):
    spatial = sites / np.linalg.norm(sites, axis=1, keepdims=True)
    offset = int(r.integers(-175, 176))
    center += offset
    width = int(r.integers(60, 250))
    start, stop = center - width // 2, center + width // 2
    t = np.arange(stop - start) / HZ
    weights = r.normal(size=19)
    strength = level * 20
    frequency = None
    if kind == "clean":
        return np.zeros((19, N)), {"kind": kind, "start": 0, "stop": 0, "strength": 0}
    if kind == "blink":
        weights = np.maximum(0, spatial[:, 1]) ** 2
        v = np.hanning(len(t))
        strength *= 3
    elif kind == "muscle":
        weights = np.maximum(0, spatial @ r.normal(size=3))
        v = signal.sosfiltfilt(
            signal.butter(3, [28, 105], fs=HZ, btype="bandpass", output="sos"),
            r.standard_normal(len(t)),
        ) * np.hanning(len(t))
    elif kind == "mains":
        start, stop = 0, N
        frequency = int(r.choice([50, 60]))
        v = np.sin(2 * np.pi * frequency * np.arange(N) / HZ + r.uniform(0, 2 * np.pi))
        strength *= 0.25
    elif kind == "movement":
        v = np.tanh((t - t.mean()) / 0.01) * np.hanning(len(t))
        strength *= 2
    elif kind == "drift":
        start, stop = 0, N
        v = np.sin(2 * np.pi * r.uniform(0.15, 0.6) * np.arange(N) / HZ + r.uniform(0, 2 * np.pi))
    elif kind == "pop":
        weights = np.eye(19)[r.integers(19)]
        v = np.exp(-t / 0.07)
        strength *= 4
    elif kind == "sharp":
        weights = spatial @ r.normal(size=3)
        start, stop = center - 45, center + 150
        v = support(center, 0.013, 0.35, 0.075, 1)[start:stop]
    elif kind == "burst":
        frequency = r.uniform(9, 27)
        v = np.sin(2 * np.pi * frequency * t) * np.hanning(len(t))
    elif kind == "impulse":
        weights = np.eye(19)[r.integers(19)]
        start, stop = center, center + 1
        v = np.ones(1)
        strength *= 3
    else:
        raise ValueError(kind)
    x = np.zeros((19, N))
    x[:, start:stop] = strength * weights[:, None] * v / np.max(abs(v))
    return car(x), {
        "kind": kind,
        "start": start,
        "stop": stop,
        "strength": strength,
        "weights": weights,
        "hz": frequency,
    }


def artifact(a, p, sites, b):
    r = rng(a, p, 40, b["slot"])
    kinds = ["blink", "muscle", "pop"] if b["kind"] == "combo" else [b["kind"]]
    elements = [sample(k, sites, r, b["center"], b["severity"]) for k in kinds]
    return sum(x for x, _ in elements), [item for _, item in elements]
