"""BrainVision exchange, BIDS layout and portable NumPy bundles."""

import csv
import tempfile
from pathlib import Path

from pybv import write_brainvision

from .acquire import digest
from .recording import identifier, save_json


def tsv(path, headers, entries):
    with path.open("w", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(headers)
        writer.writerows(entries)


def modality(folder, subject, task, kind, sig, pair):
    folder.mkdir(parents=True)
    prefix = f"sub-{subject}_task-{task}"
    stem = prefix + "_" + kind
    eeg = kind == "eeg"
    channel_type = "EEG" if eeg else "SEEG"
    side = "EEG" if eeg else "iEEG"
    markers = []
    trials = []
    fields = (
        ["source", "peak_sample", "amplitude_nam"]
        if pair.meta["kind"] == "synthetic"
        else ["nTrial", "SetSize", "ProbeLetter", "Match", "Correct", "ResponseTime", "Artifact"]
    )
    for event in pair.events:
        onset = event["onset"]
        duration = event["duration"]
        label = event["trial_type"]
        markers.append(
            {
                "onset": round(onset * sig.hz),
                "duration": max(1, round(duration * sig.hz)),
                "description": label,
                "type": "Comment",
            }
        )
        extra = event if pair.meta["kind"] == "synthetic" else event[kind + "_original"]
        trials.append([onset, duration, label, *[extra.get(k, "n/a") for k in fields]])
    write_brainvision(
        data=sig.data * 1e-6,
        sfreq=sig.hz,
        ch_names=sig.names,
        fname_base=stem,
        folder_out=folder,
        events=markers,
    )
    header = folder / f"{stem}.vhdr"
    header.write_bytes(header.read_bytes().rstrip(b"\r\n") + b"\n")
    tsv(folder / f"{prefix}_events.tsv", ["onset", "duration", "trial_type", *fields], trials)
    descriptions = {"trial_type": {"Description": "Neural event, artifact or task trial"}}
    if pair.meta["kind"] == "synthetic":
        descriptions.update(
            source={"Description": "Zero-based dipole index"},
            peak_sample={
                "Description": "Peak on zero-based source clock at "
                + str(pair.meta["source_hz"])
                + " Hz"
            },
            amplitude_nam={"Description": "Signed dipole moment in nA m"},
        )
    else:
        descriptions.update(
            {k: {"Description": "Original ds004752 trial field " + k} for k in fields}
        )
    save_json(folder / f"{prefix}_events.json", descriptions)
    tsv(
        folder / f"{prefix}_channels.tsv",
        ["name", "type", "units", "low_cutoff", "high_cutoff", "sampling_frequency"],
        [[n, channel_type, "µV", "n/a", "n/a", sig.hz] for n in sig.names],
    )
    synthetic = pair.meta["kind"] == "synthetic"
    info = {
        "TaskName": task,
        "SamplingFrequency": sig.hz,
        "PowerLineFrequency": pair.meta["config"]["noise"]["line_hz"] if synthetic else 50,
        "SoftwareFilters": "n/a",
        side + "Reference": sig.reference,
        channel_type + "ChannelCount": len(sig.names),
        "RecordingDuration": sig.data.shape[1] / sig.hz,
        "RecordingType": "continuous" if synthetic else "epoched",
    }
    if eeg:
        info["EEGPlacementScheme"] = (
            "10-20" if not synthetic or "scalp_mm" not in pair.meta["config"]["head"] else "custom"
        )
    if not synthetic:
        info["EpochLength"] = pair.events[0]["duration"]
    if not eeg:
        info["iEEGGround"] = "n/a"
    save_json(folder / f"{stem}.json", info)
    if sig.xyz is not None:
        coords = sig.xyz
        names = sig.names
        if synthetic:
            head = pair.meta["config"]["head"]
            if eeg:
                names = list(head.get("scalp_mm", head.get("scalp")))
                coords = pair.truth["scalp_xyz_mm"]
            else:
                names = list(head["contacts_mm"])
                coords = pair.truth["contact_xyz_mm"]
        headers = ["name", "x", "y", "z"]
        if not eeg:
            headers.append("size")
        tsv(
            folder / f"sub-{subject}_electrodes.tsv",
            headers,
            [
                [name, *["n/a" if v is None else v for v in xyz], *([] if eeg else ["n/a"])]
                for name, xyz in zip(names, coords, strict=True)
            ],
        )
        description = (
            "Right anterior superior axes centered on the simulated sphere"
            if synthetic
            else "MNI coordinates as supplied in ds004752"
        )
        save_json(
            folder / f"sub-{subject}_coordsystem.json",
            {
                side + "CoordinateSystem": "Other",
                side + "CoordinateUnits": "mm",
                side + "CoordinateSystemDescription": description,
            },
        )


def export(pairs, destination: Path):
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        root = Path(tmp) / "output"
        bids = root / "bids"
        bids.mkdir(parents=True)
        manifest = []
        seen = set()
        kinds = set()
        for pair in pairs:
            patient = pair.meta["patient"]
            subject = identifier(patient.split(":")[-1])
            if subject in seen:
                raise ValueError("One run per patient in each export")
            seen.add(subject)
            kind = pair.meta["kind"]
            kinds.add(kind)
            if len(kinds) > 1:
                raise ValueError("Export each provenance class separately")
            task = "simulation" if kind == "synthetic" else "verbalWM"
            bundle = Path("numpy") / pair.meta["split"] / f"sub-{subject}"
            pair.save(root / bundle)
            manifest.append(
                {
                    "patient": patient,
                    "split": pair.meta["split"],
                    "kind": kind,
                    "path": str(bundle),
                    "sha256": digest(root / bundle / "signals.npz"),
                    "metadata_sha256": digest(root / bundle / "metadata.json"),
                }
            )
            for key, sig in [("eeg", pair.eeg), ("ieeg", pair.seeg)]:
                modality(bids / f"sub-{subject}" / key, subject, task, key, sig, pair)
        if not manifest:
            raise ValueError("Empty dataset")
        save_json(root / "manifest.json", manifest)
        save_json(
            bids / "dataset_description.json",
            {
                "Name": "Atrix paired " + kind,
                "BIDSVersion": "1.10.0",
                "DatasetType": "raw",
                "Authors": ["Atrix"],
                "HowToAcknowledge": "See ../manifest.json and NumPy metadata for provenance.",
            },
        )
        tsv(
            bids / "participants.tsv",
            ["participant_id", "origin", "split"],
            [["sub-" + m["patient"].split(":")[-1], m["kind"], m["split"]] for m in manifest],
        )
        save_json(
            bids / "participants.json",
            {
                "origin": {"Description": "Recording provenance"},
                "split": {"Description": "Patient-level partition"},
            },
        )
        (bids / "README").write_text(
            "Paired scalp EEG and depth recordings. Sampling rates are in the sidecars and onset times use seconds from the first sample. The two modalities share a time origin. See the adjacent NumPy bundles for full event labels, recording provenance, and simulation parameters.\n"
        )
        root.rename(destination)
    print(f"Exported {len(manifest)} pairs to {destination}")
