"""Screen only publisher metadata. Never download or fit on Michigan signals."""

import csv
import hashlib
import io
import json
import re
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from audit import REPORT, ROOT, write

URL = "https://data.nemar.org/nm000444/v1.0.7/"


def download(url):
    with urllib.request.urlopen(url, timeout=40) as response:
        return response.read()


def screen():
    prior = json.loads((ROOT / "reports/round2/external.json").read_text())
    manifest = download(URL + "manifest.json")
    assert hashlib.sha256(manifest).hexdigest() == prior["manifest_sha256"]
    entries = {row["path"]: row for row in json.loads(manifest)}

    def read(path):
        row = entries[path]
        assert row["checksum_algorithm"] == "git"
        data = download(URL + path)
        check = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        if check != row["checksum"]:
            raise ValueError(path)
        return data.decode("utf-8-sig")

    release = json.loads(read("dataset_description.json"))
    assert release["License"] == "CC-BY-NC-SA-4.0"

    def check(item):
        subject, detail = item
        base = detail["path"].removesuffix("channels.tsv")
        channels = list(csv.DictReader(io.StringIO(read(base + "channels.tsv")), delimiter="\t"))
        if not any(c["type"] == "SEEG" for c in channels):
            return subject, {"reason": "No SEEG in screened file"}
        header = read(base + "ieeg.vhdr")
        sidecar = json.loads(read(base + "ieeg.json"))
        desc = json.loads(read(base + "events.json"))
        events = list(csv.DictReader(io.StringIO(read(base + "events.tsv")), delimiter="\t"))
        counts = Counter()
        for event in events:
            row = " ".join(str(x) for x in event.values()).lower()
            if "xlspike" in row:
                counts["xlspike"] += 1
            elif re.search("spike|interictal|ied", row):
                counts["other_spike_terms"] += 1
            if re.search("reviewed|validated|confirmed|expert|adjudicat", row):
                counts["review_terms"] += 1
        sampling = float(re.search(r"SamplingInterval=([\d.]+)", header)[1])
        eeg = [c["name"] for c in channels if c["type"] == "EEG"]
        return subject, {
            "file": base,
            "git_blobs": {
                key: entries[base + key]["checksum"]
                for key in ["channels.tsv", "ieeg.vhdr", "ieeg.json", "events.json", "events.tsv"]
            },
            "events": len(events),
            "event_counts": counts,
            "columns": list(events[0]),
            "event_definitions": desc,
            "common_header_hz": 1e6 / sampling,
            "sidecar_hz": sidecar["SamplingFrequency"],
            "reference": sidecar.get("iEEGReference"),
            "scalp": eeg,
            "seeg": sum(c["type"] == "SEEG" for c in channels),
            "all_six": {"F3", "F4", "C3", "C4", "O1", "O2"}.issubset(eeg),
            "timing": "Common file clock only. No signal-level confirmation.",
        }

    with ThreadPoolExecutor(max_workers=4) as workers:
        samples = dict(workers.map(check, prior["subjects"].items()))
    write(
        REPORT / "external_screen.json",
        {
            "license": release["License"],
            "source": URL,
            "authors": release["Authors"],
            "manifest_sha256": prior["manifest_sha256"],
            "subjects": samples,
            "scope": "Research only. One recording per subject, metadata only. No signals or notes.",
        },
    )


if __name__ == "__main__":
    screen()
