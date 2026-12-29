"""Fetch pinned OpenNeuro runs and verify content against git-annex keys."""

import hashlib
import json
import re
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

REVISION = "234fd4c04dea66ab9b0fd5ddbf4ec51f56b6ad02"
GITHUB = f"https://raw.githubusercontent.com/OpenNeuroDatasets/ds004752/{REVISION}"
S3 = "https://s3.amazonaws.com/openneuro.org/ds004752"
VEP = "https://github.com/BalanceKey/virtual_epilepsy_patient_cohort.git"
COMMIT = "a99c88354015f4c961d49a92c076ed0b675c740b"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def download(url, path, expected=None):
    if path.exists() and expected and digest(path) == expected:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        part = Path(tmp) / "data"
        with requests.get(url, stream=True, timeout=(15, 90)) as response:
            response.raise_for_status()
            with part.open("wb") as out:
                for chunk in response.iter_content(1024 * 1024):
                    out.write(chunk)
        if expected and digest(part) != expected:
            raise ValueError(f"SHA256 mismatch for {url}")
        part.replace(path)


def fetch_run(root, subject, session):
    prefix = f"sub-{subject}_ses-{session}_task-verbalWM_run-01"
    folder = Path(f"sub-{subject}/ses-{session}")
    files = [Path("dataset_description.json")]
    for kind in ("eeg", "ieeg"):
        suffixes = [kind + ".edf", kind + ".json", "channels.tsv", "events.tsv", "events.json"]
        if kind == "ieeg":
            suffixes += ["electrodes.tsv", "electrodes.json"]
        files.extend(folder / kind / f"{prefix}_{suffix}" for suffix in suffixes)

    def fetch(path):
        url = f"{GITHUB}/{path}"
        target = root / path
        if path.suffix == ".edf":
            pointer = requests.get(url, timeout=30)
            pointer.raise_for_status()
            match = re.search(r"SHA256E-s(\d+)--([0-9a-f]{64})\.edf", pointer.text)
            if not match:
                raise ValueError(f"Missing annex key for {path}")
            download(f"{S3}/{path}", target, match[2])
            if target.stat().st_size != int(match[1]):
                raise ValueError(f"Incorrect size for {path}")
        else:
            download(url, target)
        return str(path), digest(target)

    with ThreadPoolExecutor(5) as pool:
        hashes = dict(pool.map(fetch, files))
    description = json.loads((root / files[0]).read_text())
    if description["License"] != "CC0" or not description["DatasetDOI"].endswith("1.0.1"):
        raise ValueError("Unexpected dataset version or license")
    (root / folder / "hashes.json").write_text(json.dumps(hashes, indent=2))
    print(f"Verified {prefix} ({len(files)} files)")


def fetch_code(target):
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        checkout = Path(tmp) / "vep"
        subprocess.run(["git", "clone", "--no-checkout", VEP, checkout], check=True)
        subprocess.run(["git", "-C", checkout, "checkout", "--detach", COMMIT], check=True)
        checkout.rename(target)
