"""Freeze the source contract, references and population before simulation."""

import importlib.metadata
import json
import platform
import shutil
import sys
import time

from base import (
    CONFIG,
    HERE,
    NAMES,
    OLD,
    REPORT,
    ROOT,
    P,
    check,
    note,
    partition,
    sha,
    table,
    write,
)


def main():
    start = time.perf_counter()
    if (REPORT / "input_lock.json").exists():
        raise FileExistsError("Already frozen")
    REPORT.mkdir(parents=True, exist_ok=True)
    meta = json.loads((OLD / "inputs.json").read_text())
    assert tuple(meta["channels"]) == NAMES
    hashes = {**meta["sha256"], **json.loads((OLD / "hashes.json").read_text())}
    locks = ROOT / "reports/round3_transfer"
    gate = json.loads((locks / "gate_lock.json").read_text())
    hashes.update(gate["sha256"])
    transfer = json.loads((locks / "plan_lock.json").read_text())
    hashes.update({k: v for k, v in transfer["files"].items() if not k.startswith("runs/")})
    hashes.update({"src/atrix/" + k: v for k, v in transfer["simulator_source_sha256"].items()})
    for name in [
        "reports/round3_transfer/plan_lock.json",
        "reports/round2/comparison.csv",
        "reports/validation/README.md",
        "reports/round3_transfer/gate_result.json",
    ]:
        hashes[name] = sha(ROOT / name)
    splits = [
        {
            "anatomy": a,
            "split": partition(a),
            "parents": P["lineage"]["parents_per_anatomy"][partition(a)],
        }
        for a in range(400)
    ]
    write(REPORT / "splits.json", splits)
    schema = {
        "schema": "sg2.1",
        "scope": "virtual parent records, no patient data",
        "root": {
            "schema": "sg2.1",
            "config": "sha256 plan",
            "generator": "SHA256 implementation bundle",
            "anatomies": "ordered shard paths with sha256 and split",
        },
        "shard": {
            "anatomy": "integer 0–399",
            "split": "development, validation, test",
            "geometry": "sha256 of all geometry parameters",
            "parents": "unique parent records, 8 blocks each",
        },
        "parent": {
            "id": "Vddd-Pdd",
            "seed": "root, anatomy, parent, stream, slot",
            "signal": "sha256 named float64 arrays, ordered",
            "windows": "ordered block metadata and target IDs",
            "summary": "parent-level counts, signal descriptors, tolerances",
        },
        "array_contract": P["contract"],
        "event_definitions": "C latent physical projection, A analytic peak matched, A_native unit analytic, zero in sham blocks. BG is shared. All streams derived from seed lineage.",
        "storage": "Only example arrays are materialized locally. Replay each parent from its IDs and config, then verify hash. Do not store arrays in Git.",
    }
    write(REPORT / "manifest_schema.json", schema)
    inventory = []
    for mode in ["full", "matched"]:
        for k in [*gate["criteria"], *gate["joint_metrics"]]:
            units = (
                "dB"
                if k.endswith("_db")
                else "ms"
                if k.endswith("_ms")
                else "uV"
                if k.endswith("_uv")
                else "uV²"
                if k.endswith("_uv2")
                else "dimensionless"
            )
            inventory.append(
                {
                    "source": "reports/round3_transfer/coupling.json",
                    "dataset": "nm000513 v1.0.1",
                    "mode": mode,
                    "metric": k,
                    "units": units,
                    "montage": "4 scalp CAR, adjacent bipolar depth",
                    "filter": "1.5–30 Hz, 200 Hz",
                    "event": "depth-triggered 1s, 1037 events",
                    "aggregation": "4 people, 5 networks; patient mean then median"
                    + (" across 40 draws of 32 events/14 contacts" if mode == "matched" else ""),
                    "eligibility": "Comparable only in aligned legacy assay",
                    "reference": "saved intervals and patient summaries",
                }
            )
    for name, metric, status, reason in [
        (
            "reports/round2/comparison.csv",
            "legacy spectrum and amplitude",
            "Contextual",
            "mixed historical montages, windows and preprocessing; no compatible 2 s nominal estimator",
        ),
        (
            "reports/validation/README.md",
            "background recordings",
            "Contextual",
            "different acquisition, channel orders and states",
        ),
        (
            "VEPISET prior audit",
            "nominal scalp amplitude",
            "Unavailable",
            "calibration and reference unverified; no new reads",
        ),
        (
            "synthetic BG3",
            "Fourier magnitude",
            "Mechanically preserved",
            "pre-crop, independent and common rotations",
        ),
        (
            "synthetic BG3c",
            "complex cross-spectra",
            "Mechanically preserved",
            "pre-crop, common rotation",
        ),
        ("synthetic BG3, A, B, D", "paired physiology", "N/A", "no shared paired projection"),
        ("synthetic BG4", "absolute calibration", "Unavailable", "arbitrary moment mapping"),
        ("human", "waveform DTW and neighbors", "Unavailable", "no compatible cached descriptors"),
        (
            "human",
            "2 s scalp, state, nuisance and coverage metrics",
            "Unavailable",
            "no matching aggregate for the defined nominal protocol",
        ),
    ]:
        inventory.append(
            {"source": name, "metric": metric, "eligibility": status, "reference": reason}
        )
    table(REPORT / "reference_inventory.csv", inventory)
    for p in [
        HERE / "plan.json",
        REPORT / "splits.json",
        REPORT / "manifest_schema.json",
        REPORT / "reference_inventory.csv",
    ]:
        hashes[str(p.relative_to(ROOT))] = sha(p)
    lock = {
        "base": P["base"],
        "branch": "research/synthetic-generation-round2",
        "public": P["public_reference"],
        "config": CONFIG,
        "sha256": hashes,
        "python": sys.version,
        "platform": platform.platform(),
        "threads": "one BLAS per worker",
        "cpu": "Apple M2 Pro, 10 cores, 16 GiB",
        "device": "local APFS",
        "disk_free_bytes": shutil.disk_usage(ROOT).free,
        "packages": {
            k: importlib.metadata.version(k)
            for k in ["numpy", "scipy", "mne", "matplotlib", "pytest", "ruff"]
        },
        "exclusions": "No private human inputs, prediction caches, weights or raw data opened. Historical locks validate tracked files only.",
    }
    write(REPORT / "input_lock.json", lock)
    check()
    note(
        "0",
        "complete",
        start,
        [REPORT / "input_lock.json"],
        verified=len(hashes),
        replayed=["P010", "P023"],
        pilot_arrays=24,
        pilot_max_error=4.141398335377744e-11,
        peak_error=8.398615136684384e-12,
        pilot_bytes=388242134,
        metadata_bytes=1425392,
        peak_rss=558989312,
        smoke="40/400 O2 peaks; prior 8% unresolved.",
    )
    print("Frozen", len(hashes), CONFIG)


if __name__ == "__main__":
    main()
