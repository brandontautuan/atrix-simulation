"""Read verified NEMAR recordings and preserve acquisition-specific trial structure."""

import json
import re
from dataclasses import dataclass

import mne
import numpy as np
from scipy import signal

from . import nemar
from .cli import bundles
from .real import read_run
from .recording import rows


@dataclass
class Epochs:
    patient: str
    run: str
    hz: int
    eeg: np.ndarray | None
    seeg: np.ndarray
    scalp: list
    depth: list
    info: dict


def canonical(name):
    name = name.upper()
    name = name.removeprefix("S")
    return re.sub(r"0(?=[1-9]$)", "", name).replace("Z", "z").replace("FP", "Fp")


def bipolar(x, names):
    # Only consecutive contact numbers on the same shaft. Do not bridge a bad contact.
    mapping = {}
    for i, name in enumerate(names):
        match = re.fullmatch(r"(.+?)(\d+)", name)
        if match:
            mapping[match[1], int(match[2])] = i
    pairs = [
        (i, mapping[shaft, n + 1]) for (shaft, n), i in mapping.items() if (shaft, n + 1) in mapping
    ]
    if len(pairs) < 2:
        raise ValueError("Insufficient adjacent depth contacts")
    a, b = np.array(pairs).T
    return x[:, a] - x[:, b], [names[i] + "-" + names[j] for i, j in pairs]


def verified(root, dataset):
    index = nemar.manifest(root, dataset)
    folder = root / dataset
    entries = {}
    for file in sorted(folder.rglob("*")):
        if not file.is_file() or file.name == "manifest.json":
            continue
        key = str(file.relative_to(folder))
        if not nemar.verify(file, index[key]):
            raise ValueError(f"Unverified file {key}")
        entries[key] = {k: index[key][k] for k in ("size", "checksum", "checksum_algorithm")}
    desc = json.loads((folder / "dataset_description.json").read_text())
    if desc["Version"] != nemar.VERSIONS[dataset][1:] or desc["License"] != "CC-BY-4.0":
        raise ValueError("Unexpected NEMAR version or license")
    return {
        "version": desc["Version"],
        "license": desc["License"],
        "doi": desc["DatasetDOI"],
        "title": desc["Name"],
        "authors": desc["Authors"],
        "available_files": len(index),
        "available_bytes": sum(x["size"] for x in index.values()),
        "verified_files": entries,
    }


def read_nemar(folder, dataset, scalp_names):
    is_spike = dataset == "nm000513"
    for side in sorted(folder.glob("sub-*/**/*_ieeg.json")):
        info = json.loads(side.read_text())
        hz = int(info["SamplingFrequency"])
        prefix = side.name.removesuffix("_ieeg.json")
        table = rows(side.parent / (prefix + "_channels.tsv"))
        events_file = side.parent / (prefix + "_events.tsv")
        events = rows(events_file) if events_file.exists() else []
        raw = (
            mne.io.read_raw_edf(side.with_suffix(".edf"), verbose=False)
            if dataset == "nm000454"
            else mne.io.read_raw_brainvision(side.with_suffix(".vhdr"), verbose=False)
        )
        if (
            raw.info["sfreq"] != hz
            or [c["name"] for c in table] != raw.ch_names
            or abs(raw.n_times / hz - info["RecordingDuration"]) > 1 / hz
            or set(raw._orig_units.values()) != {"µV"}
        ):
            raise ValueError(f"Header mismatch for {side}")
        for kind in ("EEG", "SEEG"):
            picked = [c for c in table if c["type"] == kind]
            if len(picked) != info[kind + "ChannelCount"] or any(
                c["units"] != "µV" or float(c["sampling_frequency"]) != hz for c in picked
            ):
                raise ValueError("Channel metadata mismatch")
        if is_spike:
            if (
                len(events) * hz != raw.n_times
                or hz != 512
                or any(
                    int(e["sample"]) != i * hz
                    or float(e["onset"]) != i
                    or float(e["duration"]) != 1
                    or float(e["t0_onset"]) != 0.5
                    or e["trial_type"] != "IIS"
                    for i, e in enumerate(events)
                )
            ):
                raise ValueError("Unexpected spike timeline")
            if not np.array_equal(raw.annotations.onset, np.arange(1, len(events))):
                raise ValueError("BrainVision segment boundaries disagree")
        elif dataset == "nm000454" and (
            len(events) != 1
            or events[0]["trial_type"] != "interictal"
            or float(events[0]["onset"]) != 0
        ):
            raise ValueError("Unexpected Penn epoch")
        native = raw.get_data() * 1e6
        if not np.isfinite(native).all():
            raise ValueError("Nonfinite samples")
        length = hz if is_spike else 4 * hz
        count = raw.n_times // length
        x = native[:, : count * length].reshape(len(table), count, length).transpose(1, 0, 2)
        excluded = {c["name"] for c in table if c["status"] == "bad"}
        keep = np.ones(count, dtype=bool)
        for event in events:
            if event["trial_type"] == "artifact":
                start = float(event["onset"]) * hz / length
                stop = start + float(event["duration"]) * hz / length
                keep[int(np.floor(start)) : int(np.ceil(stop))] = False
        x = x[keep]
        if not len(x):
            print("No artifact-free windows:", prefix)
            continue
        # Remove flat, saturated or grossly unstable channels in continuous recordings.
        if not is_spike:
            rms = x.std(axis=-1)
            excluded.update(
                c["name"]
                for i, c in enumerate(table)
                if np.median(rms[:, i]) < 0.1 or np.max(rms[:, i]) > 2000
            )
        depth_idx = [
            i for i, c in enumerate(table) if c["type"] == "SEEG" and c["name"] not in excluded
        ]
        scalp_idx = [
            i
            for i, c in enumerate(table)
            if c["type"] == "EEG"
            and c["name"] not in excluded
            and canonical(c["name"]) in scalp_names
        ]
        depth = [raw.ch_names[i] for i in depth_idx]
        scalp = [canonical(raw.ch_names[i]) for i in scalp_idx]
        seeg = x[:, depth_idx]
        if not is_spike:
            try:
                seeg, depth = bipolar(seeg, depth)
            except ValueError as error:
                print("Excluded", prefix, error)
                continue
        eeg = x[:, scalp_idx] if len(scalp_idx) >= 3 else None
        if eeg is None:
            scalp = []
        meta = {
            "native_hz": hz,
            "source_channels": len(table),
            "samples": int(raw.n_times),
            "epochs": len(x),
            "kept_windows": np.flatnonzero(keep).tolist(),
            "excluded": sorted(excluded),
            "original_eeg_count": info["EEGChannelCount"],
            "original_seeg_count": info["SEEGChannelCount"],
            "event_rows": len(events),
            "source_reference": info["iEEGReference"],
            "duration_s": raw.n_times / hz,
            "source_path": str(side.relative_to(folder)),
            "events": events,
        }
        yield Epochs(
            dataset + ":" + prefix.split("_")[0][4:], prefix, hz, eeg, seeg, scalp, depth, meta
        )


def openneuro(root, subjects):
    for s in subjects:
        p = read_run(root, s, "01", 8)
        keep = [i for i, e in enumerate(p.events) if e["eeg_original"]["Artifact"] == "0"]
        a, b = p.eeg, p.seeg
        eeg = a.data.reshape(len(a.names), 8, -1).transpose(1, 0, 2)[keep]
        x = b.data.reshape(len(b.names), 8, -1).transpose(1, 0, 2)[keep]
        depth, names = bipolar(x, b.names)
        depth = signal.resample_poly(depth, a.hz, b.hz, axis=-1)
        yield Epochs(
            p.meta["patient"],
            p.meta["run"],
            a.hz,
            eeg,
            depth,
            ["T8" if name == "T4" else name for name in a.names],
            names,
            {
                "native_hz": [a.hz, b.hz],
                "original_scalp_names": a.names,
                "epochs": len(keep),
                "source_files": p.meta["source_files"],
                "warnings": p.meta["warnings"],
                "events": p.events,
                "kept_trials": keep,
            },
        )


def simulated(root, plan, mode):
    for seed in plan["seeds"]:
        for path, pair in bundles(root / mode / str(seed)):
            a, b = pair.eeg, pair.seeg
            hz = a.hz
            length = hz if mode == "spikes" else 4 * hz

            def reshape(x, length=length):
                return x.reshape(len(x), -1, length).transpose(1, 0, 2)

            depth, names = bipolar(reshape(b.data), b.names)
            eeg = reshape(a.data)
            if mode == "spikes":
                peaks = [e["peak_sample"] for e in pair.events if e.get("region", e["source"]) == 0]
                if peaks != list(range(hz // 2, a.data.shape[1], hz)):
                    raise ValueError("Misaligned source event")
            snr = {
                k: float(
                    10
                    * np.log10(
                        np.sum(pair.truth[k + "_clean_uv"] ** 2)
                        / np.sum(pair.truth[k + "_noise_uv"] ** 2)
                    )
                )
                for k in ("eeg", "seeg")
            }
            yield Epochs(
                pair.meta["patient"],
                str(seed),
                hz,
                eeg,
                depth,
                a.names,
                names,
                {
                    "seed": pair.meta["seed"],
                    "native_snr_db": snr,
                    "epochs": len(eeg),
                    "config": pair.meta["config"],
                    "events": pair.events,
                    "bundle": str(path.relative_to(root)),
                    "source_sha256": json.loads((path / "metadata.json").read_text())["sha256"],
                },
            )
