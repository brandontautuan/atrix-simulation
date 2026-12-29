"""Small, verified reference samples. No archive extraction into arbitrary paths."""

import hashlib
import json
import tempfile
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import mne
import numpy as np
import requests
from scipy.io import loadmat

from .acquire import digest, download

VEP_BASE = "https://data-proxy.ebrains.eu/api/v1/buckets/d-c1702a5b-bc8f-486e-a0ee-4758a707ff00/VirtualEpilepticCohort"
ZENODO = "https://zenodo.org/api/records/13913999/files/Dataset.zip/content"
ZENODO_SIZE = 7521652160
MAT = {
    "0 db1.mat": "0fdaa627e2173cb3327acefafdebb0829c486f1a3f2473abfb70523c1f35c6a6",
    "0 db10.mat": "6902575b24b34f6965f57c268ac44ffa918f9501e183fc84c60484f235237dbd",
}
MENDELEY = {
    "epochs.zip": (
        "9fa1f4a4-d694-403d-aa68-48333f59794d",
        "612fa75cfd4a0eb38cf8eb1bb26b769d44336b4f5add0f56741d4ab5615b6e21",
    ),
    "electrodes.docx": (
        "6167c8a0-507b-4252-a468-b229b1acdd5e",
        "55cb71c5b81709eaed92782203efaf2f5743336ef80b7b3897a385d6aee67dcc",
    ),
}


def mendeley(root):
    for name, (key, sha) in MENDELEY.items():
        url = f"https://data.mendeley.com/public-files/datasets/8wz3wvm9y5/files/{key}/file_downloaded"
        download(url, root / name, sha)
    with ZipFile(root / "epochs.zip") as archive:
        mats = [f for f in archive.namelist() if f.lower().endswith(".mat")]
        if not mats or archive.testzip():
            raise ValueError("Invalid epoch archive")
        print(f"{len(mats)} MATLAB files. First file variables:")
        from scipy.io import whosmat

        print(whosmat(BytesIO(archive.read(mats[0]))))


def get_range(start, end):
    with requests.get(
        ZENODO, headers={"Range": f"bytes={start}-{end}"}, stream=True, timeout=(15, 90)
    ) as response:
        response.raise_for_status()
        if response.headers.get("Content-Range") != f"bytes {start}-{end}/{ZENODO_SIZE}":
            raise ValueError("Expected a partial response for the pinned Zenodo archive")
        return response.content


def zenodo(root):
    root.mkdir(parents=True, exist_ok=True)
    # The first two members and ZIP64 central directory occupy disjoint ranges.
    with tempfile.TemporaryFile() as sparse:
        sparse.write(get_range(0, 5000000))
        sparse.seek(ZENODO_SIZE - 500000)
        sparse.write(get_range(ZENODO_SIZE - 500000, ZENODO_SIZE - 1))
        with ZipFile(sparse) as archive:
            for name, sha in MAT.items():
                content = archive.read("Dataset/2 sources/additive noise/" + name)
                if hashlib.sha256(content).hexdigest() != sha:
                    raise ValueError("Unexpected Zenodo MAT checksum")
                (root / name).write_bytes(content)
    for name in MAT:
        record = loadmat(root / name)
        for key, shape in [("EEG", (29, 10001)), ("EMG", (1, 10001))]:
            x = record[key]
            if x.shape != shape or not np.isfinite(x).all() or not x.std():
                raise ValueError("Invalid simulated array")
        print(name, "EEG 29 x 10001, EMG 1 x 10001")


def vep(root, fetch=True):
    files = json.loads(Path(__file__).with_name("vep-files.json").read_text())
    for path, sha in files.items():
        if fetch:
            download(f"{VEP_BASE}/{path}", root / path, sha)
        if digest(root / path) != sha:
            raise ValueError(f"Unexpected VEP checksum for {path}")
    raw = mne.io.read_raw_brainvision(next(root.rglob("*.vhdr")), verbose=False)
    x = raw.get_data() * 1e6
    with np.load(next(root.rglob("*.npz")), allow_pickle=False) as archive:
        sources = archive["source_signal"]
        time = archive["time_steps"]
    if (
        x.shape != (86, 10000)
        or raw.info["sfreq"] != 1000
        or sources.shape != (10000, 162)
        or not np.allclose(np.diff(time), 1)
        or not np.isfinite(x).all()
        or not np.isfinite(sources).all()
        or not x.std()
        or not sources.std()
    ):
        raise ValueError("Invalid VEP recording")
    from .recording import rows

    channels = rows(next(root.rglob("*channels.tsv")))
    if [c["name"] for c in channels] != raw.ch_names or any(c["type"] != "SEEG" for c in channels):
        raise ValueError("VEP channel table mismatch")
    print(f"VEP {x.shape}, 1000 Hz, {len(raw.annotations)} markers, sources {sources.shape}")
    return x
