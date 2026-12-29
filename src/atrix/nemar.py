"""Versioned NEMAR acquisition. Verify the release's git blobs and annex payloads."""

import hashlib
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from .acquire import digest, download

VERSIONS = {"nm000513": "v1.0.1", "nm000454": "v1.0.2", "nm000438": "v1.0.8"}

MANIFEST_SHA = {
    "nm000513": "760f8e15adec69c4f253d3da10525b24d8c01c59005507b64effaced5952068b",
    "nm000454": "fa00edc854ad7c962105852a49adc5c9f66fd8d3e595c590e354ab3b6a841ca8",
    "nm000438": "ad709999728a7abed164f17841b44b5c22393acbc8d7e554129a268ff0766df1",
}


def base(dataset):
    return f"https://data.nemar.org/{dataset}/{VERSIONS[dataset]}"


def manifest(root, dataset):
    path = root / dataset / "manifest.json"
    download(base(dataset) + "/manifest.json", path, MANIFEST_SHA[dataset])
    return {entry["path"]: entry for entry in json.loads(path.read_text())}


def verify(path, entry):
    if not path.exists() or path.stat().st_size != entry["size"]:
        return False
    if entry["checksum_algorithm"] == "sha256":
        return digest(path) == entry["checksum"]
    if entry["checksum_algorithm"] == "git":
        blob = f"blob {entry['size']}\0".encode() + path.read_bytes()
        return hashlib.sha1(blob).hexdigest() == entry["checksum"]
    raise ValueError("Unknown checksum algorithm")


def fetch(root, dataset, paths):
    index = manifest(root, dataset)

    def one(name):
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError(name)
        dest = root / dataset / name
        entry = index[name]
        if verify(dest, entry):
            return
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            part = Path(tmp) / "payload"
            for attempt in range(3):
                try:
                    download(base(dataset) + "/" + name, part)
                    break
                except requests.RequestException:
                    if attempt == 2:
                        raise
            if not verify(part, entry):
                raise ValueError(f"Checksum mismatch: {name}")
            part.replace(dest)

    with ThreadPoolExecutor(5) as pool:
        list(pool.map(one, sorted(set(paths))))
    print(dataset, len(set(paths)), "files verified")


def penn(root, dataset, limit=8):
    index = manifest(root, dataset)
    continuous = dataset == "nm000438"
    files = [
        p
        for p in index
        if p.startswith("sub-")
        and (
            p.endswith("_ieeg.eeg") and index[p]["size"] > 50_000_000
            if continuous
            else p.endswith("_ieeg.edf") and "_task-interictal" in p
        )
    ]
    # Select one complete recording per subject without inspecting signal values.
    selected = {}
    for path in sorted(files, key=lambda p: (index[p]["size"], p)):
        selected.setdefault(path.split("/")[0], path)
    paths = ["dataset_description.json", "README.md"]
    for path in list(selected.values())[:limit]:
        prefix = path.split("_ieeg.")[0]
        folder = str(Path(path).parent)
        paths += [
            p
            for p in index
            if p.startswith(prefix + "_")
            or (p.startswith(folder + "/") and p.endswith(("_electrodes.tsv", "_coordsystem.json")))
        ]
    fetch(root, dataset, paths)


def koessler(root, pilot=False):
    dataset = "nm000513"
    paths = ["dataset_description.json", "README.md", "participants.tsv"]
    paths += [p for p in manifest(root, dataset) if p.startswith("sub-07/" if pilot else "sub-")]
    fetch(root, dataset, paths)
