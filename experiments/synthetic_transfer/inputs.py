"""Verify scalp-only provenance and build maintenance windows with no outside-trial filtering."""

import json
import sys
import tempfile
from pathlib import Path
from shutil import copyfile

import mne
import numpy as np
import pandas as pd
from audit import COHORT, DATA, HEAD, OUT, REPORT, ROOT, SCALP, sha, write
from scipy import signal

sys.path.insert(0, str(ROOT / "src"))
from atrix.round2 import configured
from atrix.simulate import simulate
from atrix.study import protocol, study_configs


def pick(x, names):
    if len(set(names)) != len(names) or not set(SCALP).issubset(names) or x.shape[-2] != len(names):
        raise ValueError("Missing, repeated or inconsistent scalp channels")
    return x[..., [names.index(c) for c in SCALP], :]


def preprocess(x, rate):
    if x.shape[-1] != rate or x.shape[-2] != 6 or rate < 200:
        raise ValueError("Require one native second and six scalp channels")
    x = x - x.mean(axis=-2, keepdims=True)
    x = x - x.mean(axis=-1, keepdims=True)
    sos = signal.butter(4, 45, fs=rate, output="sos")
    y = signal.sosfiltfilt(sos, x, axis=-1)
    if rate != 200:
        y = signal.resample_poly(y, 200, rate, axis=-1)
    if not np.isfinite(y).all() or y.shape[-1] != 200 or np.any(y.std(-1) == 0):
        raise ValueError("Invalid signal")
    return y.astype(np.float32)


def maintenance(x, rate):
    # Slice first, including for high-rate recordings. No sample at or after 6 s is read.
    if x.shape[-1] != 8 * rate:
        raise ValueError("Wrong trial duration")
    return preprocess(
        x[..., 4 * rate : 6 * rate].reshape(-1, 6, 2, rate).transpose(0, 2, 1, 3), rate
    )


def read_edf(path):
    try:
        return mne.io.read_raw_edf(path, units="uV", preload=True, verbose="error"), False
    except ValueError as e:
        if "second must be in" not in str(e):
            raise
        with tempfile.TemporaryDirectory() as tmp:
            fixed = Path(tmp) / path.name
            copyfile(path, fixed)
            with fixed.open("r+b") as f:
                f.seek(182)
                f.write(b"59")
            return mne.io.read_raw_edf(fixed, units="uV", preload=True, verbose="error"), True


def real():
    trials = pd.read_csv(REPORT / "trials.csv")
    manifest = json.loads((DATA / "results/round3/manifest.json").read_text())
    description = json.loads((DATA / "dataset_description.json").read_text())
    assert description["DatasetDOI"].endswith("1.0.1") and description["License"] == "CC0"
    dest = OUT / "inputs"
    dest.mkdir(parents=True, exist_ok=True)
    lineage = {}
    for s in COHORT:
        person = "sub-" + s
        table = trials[trials.subject == person]
        cache = np.load(DATA / f"cache/round3/{person}.npz", allow_pickle=False)
        info = json.loads(str(cache["key"]))
        assert info["channels"] == manifest["people"][person]["channels"]
        windows = []
        for session, g in table.groupby("session", sort=False):
            folder = DATA / person / session / "eeg"
            f = next(folder.glob("*_eeg.edf"))
            stem = f.name.removesuffix("_eeg.edf")
            files = [
                f,
                folder / (stem + "_eeg.json"),
                folder / (stem + "_channels.tsv"),
                folder / (stem + "_events.tsv"),
            ]
            meta = json.loads(files[1].read_text())
            channels = pd.read_csv(files[2], sep="\t")
            ev = pd.read_csv(files[3], sep="\t")
            raw, repaired = read_edf(f)
            rate = int(raw.info["sfreq"])
            assert rate == meta["SamplingFrequency"] == info["sessions"][session]["fs"]
            assert raw.ch_names == channels.name.tolist()
            assert channels.type.eq("EEG").all() and channels.units.isin(["μV", "µV", "uV"]).all()
            assert channels.sampling_frequency.eq(rate).all()
            assert {"A1", "A2"}.issubset(raw.ch_names)
            assert info["sessions"][session]["reference"] == "(A1 + A2) / 2"
            assert set(raw.ch_names) - {"A1", "A2"} == set(info["channels"])
            assert meta["EEGReference"] and raw.n_times == len(ev) * 8 * rate
            selected = ev[(ev.Artifact == 0) & (ev.Correct == 1) & ev.SetSize.isin([4, 6, 8])]
            assert np.array_equal(selected.nTrial, g.nTrial) and np.array_equal(
                selected.SetSize, g.label
            )
            assert np.array_equal(selected.begSample - 1, (selected.nTrial - 1) * rate * 8)
            assert np.array_equal(selected.endSample, selected.nTrial * rate * 8)
            x = (
                pick(raw.get_data() * 1e6, raw.ch_names)
                .reshape(6, len(ev), 8 * rate)
                .transpose(1, 0, 2)
            )
            windows.append(maintenance(x[selected.nTrial.to_numpy() - 1], rate))
            lineage[person + "/" + session] = {
                "files": {str(p.relative_to(DATA)): sha(p) for p in files},
                "hz": rate,
                "reference": meta["EEGReference"],
                "channels": raw.ch_names,
                "header_repaired_in_copy": repaired,
                "eligible": len(g),
                "total": len(ev),
            }
        x = np.concatenate(windows)
        assert x.shape == (len(table), 2, 6, 200)
        np.save(dest / (person + ".npy"), x)
        print(person, x.shape, flush=True)
    write(
        REPORT / "human_inputs.json",
        {
            "dataset": "ds004752 v1.0.1",
            "license": "CC0",
            "channels": SCALP,
            "reference": "six-channel common average",
            "windows_s": [[4, 5], [5, 6]],
            "excluded": ["sub-10", "incorrect", "artifact", "non-target set sizes"],
            "sessions": lineage,
            "simulator_prior_background": [
                "01",
                "02",
                "03",
                "04",
                "05",
                "06",
                "07",
                "08",
                "09",
                "12",
            ],
            "prior_decoder": COHORT + ["10"],
            "independent_human_holdout": False,
            "source_description_sha256": sha(DATA / "dataset_description.json"),
        },
    )


def synth():
    import yaml

    path = ROOT / "configs/validation.yaml"
    plan = protocol(path)
    settings = yaml.safe_load((ROOT / "configs/round2.yaml").read_text())["experiments"][
        "propagation"
    ]
    dest = OUT / "inputs"
    dest.mkdir(parents=True, exist_ok=True)
    arrays, records = [], []
    for seed in [
        41001,
        42001,
        43001,
        44001,
        45001,
        46001,
        47001,
        48001,
        49001,
        50001,
        51001,
        52001,
    ]:
        for c in study_configs(plan, path, seed, True):
            pair = simulate(configured(c, settings))
            if seed <= 43001:
                saved = (
                    ROOT
                    / "runs/round2/experiments/propagation/bundles/spikes"
                    / str(seed)
                    / c["subject"]
                )
                with np.load(saved / "signals.npz", allow_pickle=False) as original:
                    np.testing.assert_array_equal(pair.eeg.data, original["eeg"])
                    np.testing.assert_array_equal(pair.seeg.data, original["seeg"])
            a = pick(pair.eeg.data, pair.eeg.names).reshape(6, 32, 512).transpose(1, 0, 2)
            arrays.append(preprocess(a, 512))
            records.append(
                {
                    "config": pair.meta["config"],
                    "partition": "small" if seed <= 43001 else "large_only",
                    "first": len(arrays) * 32 - 32,
                    "n": 32,
                    "reference": pair.eeg.reference,
                    "wave_sha256": __import__("hashlib").sha256(a.tobytes()).hexdigest(),
                }
            )
        print("synthetic", seed, flush=True)
    arr = np.concatenate(arrays)
    assert arr.shape == (1920, 6, 200)
    np.save(dest / "synthetic.npy", arr)
    diagnostics = []
    for i, base in enumerate(study_configs(plan, path, 61001, True)):
        if i >= 2:
            break
        base["subject"] = f"Hold{i + 1}"
        base["sources"][0]["xyz_mm"] = [-28 - 9 * i, -25, -18]
        base["head"]["radius_mm"] = 94 + i * 2
        base["head"]["conductivity_s_m"][2] = 0.007 + i * 0.002
        pair = simulate(configured(base, settings))
        x = pick(pair.eeg.data, pair.eeg.names).reshape(6, 32, 512).transpose(1, 0, 2)
        diagnostics.append(preprocess(x, 512))
        records.append(
            {
                "config": pair.meta["config"],
                "partition": "diagnostic",
                "n": 32,
                "reference": pair.eeg.reference,
            }
        )
    np.save(dest / "diagnostic.npy", np.concatenate(diagnostics))
    write(
        REPORT / "synthetic_inputs.json",
        {
            "source": HEAD,
            "generator": "propagation",
            "units": "uV",
            "records": records,
            "labels": None,
            "native_hz": 512,
            "target_hz": 200,
            "channels": SCALP,
            "synthetic_diagnostic_only": True,
        },
    )


if __name__ == "__main__":
    {"real": real, "synthetic": synth}[sys.argv[1]]()
