"""Full virtual corpus. Each signal is generated, audited and hashed once per scheduled parent."""

import hashlib
import json
import os
import resource
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from base import (
    CONFIG,
    HERE,
    NAMES,
    REPORT,
    RUN,
    SEED,
    P,
    check,
    dump,
    note,
    partition,
    series,
    sha,
)
from engine import build, fingerprint, integrity
from score import morphology


def engine_hash():
    return hashlib.sha256(
        "".join(
            sha(HERE / (k + ".py"))
            for k in ["base", "engine", "backgrounds", "nuisance", "mass_grid"]
        ).encode()
    ).hexdigest()


def pack(x):
    return json.dumps(
        x, allow_nan=False, separators=(",", ":"), default=lambda v: v.tolist()
    ).encode()


def store(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    tmp.write_bytes(pack(value))
    if json.loads(tmp.read_text())["anatomy"] != value["anatomy"]:
        raise ValueError("Incomplete shard")
    digest = sha(tmp)
    os.replace(tmp, path)
    marker = path.with_suffix(".sha256")
    stage = marker.with_suffix(".pending")
    stage.write_text(digest)
    os.replace(stage, marker)
    return digest


def accept(path, a, config):
    marker = path.with_suffix(".sha256")
    if not marker.is_file() or not path.is_file():
        return None
    digest = sha(path)
    if digest != marker.read_text():
        raise ValueError(f"Corrupt shard {a}")
    d = json.loads(path.read_text())
    if (d["anatomy"], d["split"], d["config"], d["generator"]) != (
        a,
        partition(a),
        CONFIG,
        engine_hash(),
    ):
        raise ValueError("Shard identity mismatch")
    if d["background"] != config:
        raise ValueError("Changed family")
    ids = [series(a, p) for p in range(P["lineage"]["parents_per_anatomy"][partition(a)])]
    if [r["id"] for r in d["parents"]] != ids:
        raise ValueError("Truncated or repeated parents")
    return digest


def parent(a, p, family):
    data = build(a, p, [family])
    meta = data["meta"]
    x = data["data"][family]["arrays"]
    audit = integrity(data, full=True)
    starts = [b["start"] for b in meta["blocks"]]
    windows = []
    for i, b in enumerate(meta["blocks"]):
        r = {
            "id": b["id"],
            "slot": b["slot"],
            "label": int(b["target"]),
            "state": b["state"],
            "artifact": b["kind"],
            "severity": b["severity"],
            "start": starts[i],
            "center": b["center"],
            "support": b["support"],
            "events": b["event_ids"],
            "gap": b["gap"],
            "peak": b["actual_peaks"],
            "hashes": [hashlib.sha256(x[k][i].tobytes()).hexdigest() for k in ["A", "C"]],
            "rms": float(np.sqrt(np.mean(x["background"][i] ** 2))),
        }
        if b["target"]:
            c = morphology(x["C_event"][i], x["background"][i])
            r.update(
                channel=c["channel"],
                peak_uv=c["peak_uv"],
                contrast_db=c["contrast_db"],
                width_ms=c["width_ms"],
                polarity=c["polarity"],
                weak=c["weak"],
                recruitment=[len(e["schedule"]) for e in b["events"]],
                amplitude_nam=[e["schedule"][0]["amplitude_nam"] for e in b["events"]],
                sigma_ms=[e["schedule"][0]["sigma_s"] * 1000 for e in b["events"]],
            )
        windows.append(r)
    digest = fingerprint(x)
    record = {
        "id": meta["id"],
        "seed": meta["seed"],
        "signal": digest,
        "windows": windows,
        "timing": data["time"],
        "summary": audit,
    }
    return record, meta


def shard(task):
    a, family = task
    path = RUN / "corpus" / f"V{a:03d}.json"
    old = accept(path, a, family)
    if old:
        return {
            "path": path.name,
            "sha256": old,
            "anatomy": a,
            "split": partition(a),
            "resumed": True,
        }
    start = time.perf_counter()
    records = []
    count = P["lineage"]["parents_per_anatomy"][partition(a)]
    for p in range(count):
        record, meta = parent(a, p, family)
        records.append(record)
        if p == 0:
            geometry = meta["geometry"]
        assert geometry == meta["geometry"]
    value = {
        "anatomy": a,
        "split": partition(a),
        "schema": "sg2.1",
        "config": CONFIG,
        "background": family,
        "generator": engine_hash(),
        "geometry": geometry,
        "radius": meta["head"]["radius_mm"],
        "skull": meta["head"]["conductivity_s_m"][2],
        "contacts": len(meta["contacts"]),
        "focus": meta["xyz"][0],
        "orientation": meta["directions"][0],
        "rejections": meta["rejections"],
        "parents": records,
        "seconds": time.perf_counter() - start,
    }
    digest = store(path, value)
    assert accept(path, a, family) == digest
    return {
        "path": path.name,
        "sha256": digest,
        "anatomy": a,
        "split": partition(a),
        "resumed": False,
    }


def produce(resume=True):
    check()
    start = time.perf_counter()
    family = json.loads((REPORT / "selection.json").read_text())["selected"]
    assert (REPORT / "test_metrics.json").exists() and (REPORT / "profile.json").exists()
    root = RUN / "corpus"
    root.mkdir(parents=True, exist_ok=True)
    if not resume and list(root.glob("V*.json")):
        raise FileExistsError("Use --resume")
    manifest = {
        "schema": "sg2.1",
        "config": CONFIG,
        "generator": engine_hash(),
        "family": family,
        "channels": NAMES,
        "seed": SEED,
        "anatomies": [],
    }
    paths = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for offset in range(0, 400, 10):
            if shutil.disk_usage(root).free < 1024**3:
                raise OSError("Low disk, resume from checkpoints")
            tasks = [(a, family) for a in range(offset, offset + 10)]
            for row in pool.map(shard, tasks):
                manifest["anatomies"].append(row)
                paths.append(root / row["path"])
            if len(paths) % 10 == 0 or len(paths) == 400:
                checkpoint = RUN / "manifest.json"
                dump(checkpoint, manifest)
                note(
                    "6-shard",
                    "complete",
                    start,
                    paths[-10:],
                    count=len(paths),
                    peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                )
                print("Checkpoint", len(paths), round(time.perf_counter() - start, 1), flush=True)
    dump(RUN / "manifest.json", manifest)
    note(
        "6",
        "complete",
        start,
        [RUN / "manifest.json"],
        parents=12800,
        anatomies=400,
        disk_bytes=sum(p.stat().st_size for p in paths),
        peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def read_manifest(path):
    path = Path(path).resolve()
    if path not in (RUN / "manifest.json", RUN / "export/manifest/manifest.json"):
        raise PermissionError("Only the generated synthetic manifest is supported")
    d = json.loads(path.read_text())
    assert d["config"] == CONFIG and d["generator"] == engine_hash()
    assert d["schema"] == "sg2.1" and tuple(d["channels"]) == NAMES and d["seed"] == SEED
    for row in d["anatomies"]:
        a = row["anatomy"]
        assert row["path"] == f"V{a:03d}.json"
        assert accept(path.parent / "corpus" / row["path"], a, d["family"]) == row["sha256"]
    return d


def replay(manifest, a, p):
    m = read_manifest(manifest)
    row = next(r for r in m["anatomies"] if r["anatomy"] == a)
    shard_data = json.loads((Path(manifest).parent / "corpus" / row["path"]).read_text())
    record = shard_data["parents"][p]
    result = build(a, p, [m["family"]])
    check_ = integrity(result)
    assert fingerprint(result["data"][m["family"]]["arrays"]) == record["signal"]
    assert result["meta"]["geometry"] == shard_data["geometry"]
    return result, check_


if __name__ == "__main__":
    produce()
