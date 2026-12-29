"""Repeat the fixed benchmark on paired, controlled simulator variants."""

import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import yaml

from .acquire import digest
from .recording import save_json
from .simulate import simulate
from .study import protocol, study_configs
from .study_data import from_pair
from .study_report import average, compare, describe, seed_variability, serialize
from .study_summary import DATASETS


def configured(base, settings):
    c = deepcopy(base)
    ensemble = {
        k: settings[k]
        for k in ("location_mm", "orientation_deg", "propagation", "patch")
        if k in settings
    }
    if ensemble:
        c["ensemble"] = ensemble
    if "amplitude_nam" in settings:
        for e in c["events"]:
            e["amplitude_nam"] = settings["amplitude_nam"]
    if "physiology" in settings:
        p = settings["physiology"]
        c["background"].update(
            rms_nam=p["distributed_rms_nam"],
            exponent=p["exponent"],
            alpha_fraction=p["alpha_fraction"],
            shared_fraction=p["shared_fraction"],
        )
        for s in c["local_sources"]:
            s["rms_nam"] *= p["local_rms_multiplier"]
        c["noise"]["color_fraction"] = p["sensor_color_fraction"]
    return c


def controls(baseline):
    # A scalar per modality, fitted to the two reference patients only.
    reference = average([r for r in baseline["human_runs"] if r["role"] == "reference"])
    return {
        key: float(
            np.median([r["metrics"][key + ".rms_uv"] for r in reference])
            / baseline["comparison"][key + ".rms_uv"]["synthetic"]
        )
        for key in ("eeg", "seeg")
    }


def scale(record, gain):
    return replace(record, eeg=record.eeg * gain["eeg"], seeg=record.seeg * gain["seeg"])


def run(config, baseline, output, arms=None):
    spec = yaml.safe_load(config.read_text())
    path = config.parent / spec["benchmark"]
    plan = protocol(path)
    historical = {
        ds: json.loads((baseline / "report" / (ds + ".json")).read_text()) for ds in DATASETS
    }
    if json.loads((baseline / "report/inventory.json").read_text()) != json.loads(
        Path("reports/validation/inventory.json").read_text()
    ):
        raise ValueError("Real dataset inventory changed")
    if yaml.safe_load((baseline / "report/protocol.yaml").read_text()) != plan:
        raise ValueError("Baseline protocol changed")
    for ds in DATASETS:
        if historical[ds] != json.loads(Path("reports/validation", ds + ".json").read_text()):
            raise ValueError(f"Baseline mismatch for {ds}")
    output.mkdir(parents=True, exist_ok=True)
    for name in arms or spec["experiments"]:
        settings = spec["experiments"][name]
        target = output / name
        target.mkdir(exist_ok=False)
        gain = controls(historical["nm000513"]) if settings.get("gain_control") else None
        results = {}
        # Keep background-only trials identical unless the background model changed.
        modes = ["spikes", "background"] if gain or "physiology" in settings else ["spikes"]
        for mode in modes:
            spikes = mode == "spikes"
            subjects = []
            for seed in plan["seeds"]:
                for base in study_configs(plan, path, seed, spikes):
                    cfg = configured(base, settings)
                    pair = simulate(cfg)
                    record = from_pair(pair, mode, seed)
                    if gain:
                        record = scale(record, gain)
                    subjects.append(record)
                    if not gain:
                        pair.save(
                            target
                            / "bundles"
                            / mode
                            / str(seed)
                            / pair.meta["patient"].split(":")[-1]
                        )
            for ds, previous in historical.items():
                if (ds == "nm000513") != spikes:
                    continue
                montages = {
                    r["patient"]: r["channels"]["eeg"]
                    for r in previous["human_runs"]
                    if r["role"] == "evaluation" and r["channels"]["eeg"]
                }
                rows = []
                for rec in subjects:
                    for patient, channels in montages.items():
                        row, _ = describe(rec, spikes, channels)
                        row["matched_patient"] = patient
                        row["native_snr_db"] = rec.info["native_snr_db"]
                        rows.append(row)
                virtual = average(rows)
                results[ds] = {
                    "comparison": compare(previous["human_patients"], virtual),
                    "synthetic_patients": [serialize(r) for r in virtual],
                    "seed_variability": seed_variability(rows),
                    "native_snr_db": {
                        k: float(np.median([r["native_snr_db"][k] for r in rows]))
                        for k in ("eeg", "seeg")
                    },
                }
        for ds, previous in historical.items():
            if ds not in results:
                results[ds] = {"comparison": previous["comparison"], "unchanged_background": True}
        result = {
            "arm": name,
            "settings": settings,
            "gains": gain,
            "baseline_sha256": {
                ds: digest(baseline / "report" / (ds + ".json")) for ds in DATASETS
            },
            "datasets": results,
        }
        save_json(target / "result.json", result)
        m = results["nm000513"]["comparison"]
        print(
            name,
            *(
                f"{k}={m[k]['synthetic']:.4f}"
                for k in [
                    "cross.abs_corr",
                    "spike.scalp_contrast_db",
                    "spike.peak_uv",
                    "spike.repeatability_db",
                ]
            ),
            flush=True,
        )
