"""One patient, one paired recording. Voltages in µV, locations in mm."""

import csv
import hashlib
import json
import re
from dataclasses import dataclass, field

import numpy as np

from .acquire import digest


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")


def split_for(patient):
    # IDs include the dataset namespace but exclude session, run and augmentation.
    bucket = int(hashlib.sha256(patient.encode()).hexdigest()[:8], 16) % 10
    return "train" if bucket < 7 else "validation" if bucket < 9 else "test"


@dataclass
class Signal:
    data: np.ndarray
    hz: int
    names: list[str]
    reference: str
    xyz: list | None = None
    frame: str | None = None

    def check(self):
        if self.hz <= 0 or self.data.ndim != 2 or self.data.shape[0] != len(self.names):
            raise ValueError("Invalid signal dimensions")
        if len(set(self.names)) != len(self.names) or len(self.names) < 2:
            raise ValueError("Expected distinct channels")
        if not np.isfinite(self.data).all() or np.any(self.data.std(axis=1) == 0):
            raise ValueError("Nonfinite or constant channel")
        if self.xyz is not None and (
            np.shape(self.xyz) != (len(self.names), 3)
            or not np.isfinite([v for row in self.xyz for v in row if v is not None]).all()
        ):
            raise ValueError("Invalid electrode positions")


@dataclass
class Pair:
    eeg: Signal
    seeg: Signal
    events: list[dict]
    meta: dict
    truth: dict = field(default_factory=dict)

    def check(self):
        self.eeg.check()
        self.seeg.check()
        if self.eeg.data.shape[1] * self.seeg.hz != self.seeg.data.shape[1] * self.eeg.hz:
            raise ValueError("Paired durations do not agree")
        if self.meta["split"] != split_for(self.meta["patient"]):
            raise ValueError("Patient split mismatch")
        if self.meta["kind"] not in ("synthetic", "original_real", "augmented_real"):
            raise ValueError("Unknown provenance")
        if self.meta["kind"] == "synthetic" and not self.truth:
            raise ValueError("Missing ground truth")
        if self.meta["kind"] == "augmented_real" and not self.meta.get("parent_sha256"):
            raise ValueError("Missing parent")
        if not self.events:
            raise ValueError("No events")
        duration = self.eeg.data.shape[1] / self.eeg.hz
        for e in self.events:
            if not (
                0 <= e["onset"] < duration and 0 <= e["duration"] <= duration - e["onset"] + 1e-9
            ):
                raise ValueError("Event outside recording")
        if any(not np.isfinite(x).all() for x in self.truth.values()):
            raise ValueError("Invalid ground truth")

    def save(self, folder):
        self.check()
        folder.mkdir(parents=True, exist_ok=False)
        arrays = {"eeg": self.eeg.data, "seeg": self.seeg.data, **self.truth}
        np.savez_compressed(folder / "signals.npz", **arrays)
        channels = {}
        for key, sig in [("eeg", self.eeg), ("seeg", self.seeg)]:
            channels[key] = {
                "names": sig.names,
                "hz": sig.hz,
                "reference": sig.reference,
                "xyz": sig.xyz,
                "frame": sig.frame,
            }
        save_json(
            folder / "metadata.json",
            {
                "schema": 1,
                "units": "uV",
                "axes": "channel,time",
                "channels": channels,
                "events": self.events,
                "provenance": self.meta,
                "sha256": digest(folder / "signals.npz"),
            },
        )


def load(folder):
    md = json.loads((folder / "metadata.json").read_text())
    archive = folder / "signals.npz"
    if md["schema"] != 1 or md["units"] != "uV" or digest(archive) != md["sha256"]:
        raise ValueError(f"Invalid bundle {folder}")
    with np.load(archive, allow_pickle=False) as arrays:
        signals = [Signal(arrays[k], **md["channels"][k]) for k in ("eeg", "seeg")]
        truth = {k: arrays[k] for k in arrays.files if k not in ("eeg", "seeg")}
    pair = Pair(*signals, md["events"], md["provenance"], truth)
    pair.check()
    return pair


def identifier(value):
    if not re.fullmatch("[a-zA-Z0-9]+", value):
        raise ValueError("Use alphanumeric identifiers")
    return value
