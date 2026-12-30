"""Matched acquisition and artifact stress controls, segregated from the nominal data."""

import time

import numpy as np
from base import NAMES, REPORT, check, dump, note, rng, table
from components import car, process
from engine import anatomy, build, integrity
from metrics import ranks
from nuisance import ART, HARD, sample
from scipy import signal


def sensitivity(a):
    d = build(a, 1, ["BG2"])
    result = integrity(d)
    meta = d["meta"]
    source = d["data"]["BG2"]
    native = source["native"] + d["event_native"]["C"]
    x = process(native)
    picks = [NAMES.index(k) for k in ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "O1", "O2"]]
    subset = car(x[:, picks])
    target = signal.resample_poly(
        signal.sosfiltfilt(
            signal.butter(4, [0.5, 45], fs=500, btype="bandpass", output="sos"),
            car(native[:, picks]),
            axis=-1,
        ),
        2,
        5,
        axis=-1,
    )
    assert np.max(abs(subset - target)) < 1e-9
    reordered = x[:, ::-1][:, ::-1]
    assert np.array_equal(reordered, x)
    # Fz reference and CAR round-trip on the same full montage.
    fz = x - x[:, NAMES.index("Fz") : NAMES.index("Fz") + 1]
    assert np.max(abs(car(fz) - x)) < 1e-9
    alternate = signal.resample_poly(
        signal.sosfiltfilt(
            signal.butter(4, [1, 40], fs=500, btype="bandpass", output="sos"), car(native), axis=-1
        ),
        1,
        2,
        axis=-1,
    )
    alternate = signal.resample_poly(alternate, 4, 5, axis=-1)
    peak = lambda z: abs(z).reshape(len(z), -1).argmax(1) % z.shape[-1]
    phys = d["event_native"]["C"]
    alt_event = signal.resample_poly(
        signal.sosfiltfilt(
            signal.butter(4, [1, 40], fs=500, btype="bandpass", output="sos"), car(phys), axis=-1
        ),
        1,
        2,
        axis=-1,
    )
    alt_event = signal.resample_poly(alt_event, 4, 5, axis=-1)
    on = [b["target"] for b in meta["blocks"]]
    offset = np.abs(peak(alt_event[on]) - peak(process(phys)[on])) * 5
    y = source["arrays"]["C"]
    mask = np.ones(y.shape, dtype=bool)
    mask[:, a % 19] = False
    dropout = np.where(mask, y, 0)
    clipped = np.clip(y, -25, 25)
    gain = y.copy()
    gain[:, a % 19] *= 1.5
    noisy = car(y + rng(a, 1, 303).normal(0, 5, y.shape))
    return {
        "anatomy": a,
        "reference_rms": np.sqrt(np.mean(fz**2)),
        "car_rms": np.sqrt(np.mean(x**2)),
        "subset_rms": np.sqrt(np.mean(subset**2)),
        "subset_names": [NAMES[k] for k in picks],
        "dropout_channel": NAMES[a % 19],
        "valid_fraction": mask.mean(),
        "dropout_flat": np.ptp(dropout[:, a % 19]) == 0,
        "clip_fraction": np.mean(abs(y) > 25),
        "clip_nonlinearity_uv": np.max(
            abs(
                clipped
                - np.clip(source["arrays"]["background"], -25, 25)
                - source["arrays"]["C_event"]
            )
        ),
        "gain_rms": np.sqrt(np.mean(gain**2)),
        "noise_rms": np.sqrt(np.mean(noisy**2)),
        "resampling_relative": np.linalg.norm(x - alternate) / np.linalg.norm(x),
        "max_timing_ms": offset.max(),
        "recombine": result["max_error_uv"],
        "edge_rank": ranks(y, on)["edge"],
    }


def fixtures():
    rows = []
    head = anatomy(0)[0]
    for kind in [*ART, *HARD]:
        for j, level in enumerate([0.5, 1.0, 2.0]):
            for k in range(8):
                r = rng(0, j, 411, k)
                names = ["blink", "muscle", "pop"] if kind == "combo" else [kind]
                parts = [sample(name, head[1], r, 1000, level) for name in names]
                x = sum(v[0] for v in parts)
                y = process(x)
                native = np.sqrt(np.mean(x * x))
                ratio = np.sqrt(np.mean(y * y)) / native
                edge = max(abs(y[:, :100]).max(), abs(y[:, -100:]).max())
                rows.append(
                    {
                        "kind": kind,
                        "level": level,
                        "trial": k,
                        "native_rms": native,
                        "processed_rms": np.sqrt(np.mean(y * y)),
                        "retained": ratio,
                        "edge_uv": edge,
                        "max_uv": abs(y).max(),
                        "line_hz": parts[0][1]["hz"] if kind == "mains" else None,
                    }
                )
    return rows


def main():
    check()
    start = time.perf_counter()
    data = fixtures()
    table(REPORT / "artifact_stress.csv", data)
    rows = [sensitivity(a) for a in range(300, 350)]
    clusters = []
    for a in range(300, 312):
        for gap in [45, 190]:
            d = build(a, 1, ["BG2"], gap)
            info = integrity(d)
            block = next(b for b in d["meta"]["blocks"] if b["slot"] == 3 and b["target"])
            assert len(block["event_ids"]) == 2
            clusters.append(
                {
                    "anatomy": a,
                    "gap_ms": gap * 2,
                    "event_ids": block["event_ids"],
                    "support": block["support"],
                    "recombine": info["max_error_uv"],
                    "peak_uv": np.max(abs(d["data"]["BG2"]["arrays"]["C_event"][block["index"]])),
                }
            )
    # 180 Hz out-of-band fixture must not alias into the admitted band.
    n = np.arange(2000)
    tone = np.sin(2 * np.pi * 180 * n / 500)
    y = process(np.vstack([tone, -tone, np.zeros((17, 2000))]))
    ratio = np.sqrt(np.mean(y[0, 200:-200] ** 2)) / np.sqrt(np.mean(tone**2))
    # A finite, abruptly terminated tone excites the slow filter modes. Keep the failed
    # fixture, then isolate aliasing with a smooth taper and the identical pipeline.
    z = tone * signal.windows.tukey(len(tone), 0.5)
    padded = process(np.vstack([z, -z, np.zeros((17, 2000))]))
    tapered = np.sqrt(np.mean(padded[0, 200:600] ** 2)) / np.sqrt(np.mean(z[500:1500] ** 2))
    alias_20hz = 2 * abs(np.fft.rfft(y[0, 200:600]))[40] / 400
    assert tapered < 0.001 and alias_20hz < 0.001
    dump(
        REPORT / "stress.json",
        {
            "acquisition": rows,
            "clusters": clusters,
            "untapered_rms_ratio": ratio,
            "tapered_rms_ratio": tapered,
            "alias_20hz_amplitude": alias_20hz,
        },
    )
    note(
        "3",
        "complete",
        start,
        [REPORT / "stress.json", REPORT / "artifact_stress.csv"],
        fixtures=len(data),
        stress_anatomies=len(rows),
        clusters=len(clusters),
    )
    print("Stress completed", len(rows), len(clusters), ratio)


if __name__ == "__main__":
    main()
