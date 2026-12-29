"""Read ds004752 trial epochs without changing the original reference or time base."""

import json
from pathlib import Path

import mne
import numpy as np

from .acquire import REVISION, digest
from .recording import Pair, Signal, rows, split_for


def read_run(root: Path, subject, session, limit=None):
    folder = root / f"sub-{subject}" / f"ses-{session}"
    prefix = f"sub-{subject}_ses-{session}_task-verbalWM_run-01"
    hashes = json.loads((folder / "hashes.json").read_text())
    for path, sha in hashes.items():
        if digest(root / path) != sha:
            raise ValueError(f"File changed: {path}")
    signals, annotations, warnings = [], [], []
    for kind, channel_type, ref in [
        ("eeg", "EEG", "EEGReference"),
        ("ieeg", "SEEG", "iEEGReference"),
    ]:
        stem = folder / kind / (prefix + "_")

        def path(suffix, stem=stem):
            return stem.with_name(stem.name + suffix)

        info = json.loads(path(kind + ".json").read_text())
        channels = rows(path("channels.tsv"))
        raw = mne.io.read_raw_edf(path(kind + ".edf"), verbose=False)
        hz = int(info["SamplingFrequency"])
        if (
            raw.info["sfreq"] != hz
            or [c["name"] for c in channels] != raw.ch_names
            or any(
                c["type"] not in ({channel_type, "ECOG"} if kind == "ieeg" else {channel_type})
                or c["units"] not in ("μV", "µV", "uV")
                or float(c["sampling_frequency"]) != hz
                for c in channels
            )
        ):
            raise ValueError("EDF and channel table disagree")
        picks = [i for i, c in enumerate(channels) if c["type"] == channel_type]
        names = [raw.ch_names[i] for i in picks]
        if len(picks) != len(channels):
            warnings.append(f"Excluded {len(channels) - len(picks)} ECoG channels")
        if info[channel_type + "ChannelCount"] != len(picks):
            warnings.append(
                f"{kind} JSON count {info[channel_type + 'ChannelCount']} vs EDF/table {len(picks)}"
            )
        # Blank physical dimensions are numeric µV according to channels.tsv.
        units = set(raw._orig_units.values())
        if units == {"n/a"}:
            factor = 1
            warnings.append(f"{kind} blank EDF units; used channels.tsv µV")
        elif units <= {"µV", "μV", "uV"}:
            factor = 1e6
        else:
            raise ValueError(f"Unexpected EDF units {units}")
        table = rows(path("events.tsv"))
        epoch = int(info["EpochLength"] * hz)
        if raw.n_times != epoch * len(table):
            raise ValueError("Unexpected EDF length")
        if limit is not None and limit < 1:
            raise ValueError("Trial limit must be positive")
        for i, event in enumerate(table):
            if (
                int(event["begSample"]) != 1 + i * epoch
                or int(event["endSample"]) != (i + 1) * epoch
                or not np.isclose(float(event["onset"]) * hz, 1 + i * epoch)
                or float(event["duration"]) * hz != epoch
            ):
                raise ValueError("Trial boundaries disagree with EDF")
        annotations.append(table[:limit])
        xyz, frame = None, None
        if kind == "ieeg":
            electrodes = {e["name"]: e for e in rows(path("electrodes.tsv"))}
            xyz = [
                [None if electrodes[n][k] == "n/a" else float(electrodes[n][k]) for k in "xyz"]
                for n in names
            ]
            frame = "MNI"
        data = raw.get_data(picks=picks, stop=len(table[:limit]) * epoch) * factor
        signals.append(Signal(data, hz, names, info[ref], xyz, frame))
    events = []
    for a, b in zip(*annotations, strict=True):
        fields = (
            "nTrial",
            "SetSize",
            "ProbeLetter",
            "Match",
            "Correct",
            "ResponseTime",
            "Artifact",
        )
        if any(a[k] != b[k] for k in fields):
            raise ValueError("Paired trial labels differ")
        events.append(
            {
                "onset": (int(a["begSample"]) - 1) / signals[0].hz,
                "duration": float(a["duration"]),
                "trial_type": "verbalWM",
                "eeg_original": a,
                "ieeg_original": b,
            }
        )
    patient = "ds004752:" + subject
    meta = {
        "kind": "original_real",
        "patient": patient,
        "split": split_for(patient),
        "run": prefix,
        "revision": REVISION,
        "source_files": hashes,
        "license": "CC0",
        "citation": "https://doi.org/10.7554/eLife.78677",
        "warnings": warnings,
        "trial_limit": limit,
    }
    pair = Pair(*signals, events, meta)
    pair.check()
    return pair
