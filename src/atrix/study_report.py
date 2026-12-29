"""Compare human and virtual patients with real-to-real variability as a reference."""

import shutil
from collections import defaultdict
from itertools import combinations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wasserstein_distance

from . import nemar
from .acquire import digest
from .recording import save_json
from .study_data import openneuro, read_nemar, simulated, verified
from .study_metrics import FREQ, LAGS, Q, analyze


def mean_dict(rows):
    return {
        k: np.mean([r[k] for r in rows], axis=0) for k in set.intersection(*(set(r) for r in rows))
    }


def average(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["patient"]].append(row)
    return [
        {
            "patient": patient,
            "metrics": mean_dict([r["metrics"] for r in records]),
            "profiles": mean_dict([r["profiles"] for r in records]),
        }
        for patient, records in sorted(groups.items())
    ]


def compare(human, synthetic):
    # Equal patient weighting. A second network or seed is not a new patient.
    results = {}
    for key in sorted(set.union(*(set(r["metrics"]) for r in human))):
        a, b = [
            [r["metrics"][key] for r in group if key in r["metrics"]]
            for group in (human, synthetic)
        ]
        if len(a) < 2 or not b:
            continue
        rr = np.median([abs(x - y) for x, y in combinations(a, 2)])
        sr = np.median([abs(x - y) for x in a for y in b])
        distance = wasserstein_distance(a, b)
        results[key] = {
            "human": float(np.median(a)),
            "synthetic": float(np.median(b)),
            "human_count": len(a),
            "synthetic_count": len(b),
            "real_pair_median": float(rr),
            "synthetic_real_pair_median": float(sr),
            "wasserstein": float(distance),
            "ratio": float(distance / rr) if rr > 0 else None,
        }
    return dict(sorted(results.items(), key=lambda k: -(k[1]["ratio"] or 0)))


def describe(record, spikes, scalp=None):
    metrics, profiles, arrays = analyze(record, spikes, scalp)
    return {
        "patient": record.patient,
        "run": record.run,
        "metrics": metrics,
        "profiles": profiles,
        "channels": {"eeg": scalp or record.scalp, "seeg": record.depth},
    }, arrays


def write_record(folder, row, record, arrays, partition):
    key = record.patient.replace(":", "-") + "-" + record.run
    dest = folder / partition / key
    dest.mkdir(parents=True)
    signal_path = dest / "epochs.npz"
    np.savez_compressed(signal_path, **{k: v.astype(np.float32) for k, v in arrays.items()})
    meta = {
        "patient": record.patient,
        "run": record.run,
        "partition": partition,
        "origin": "original_real",
        "units": "uV",
        "axes": "epoch,channel,time",
        "hz": 200,
        "channels": row["channels"],
        "original": record.info,
        "reference": {"eeg": "average", "seeg": "adjacent bipolar"},
        "sha256": digest(signal_path),
    }
    save_json(dest / "metadata.json", meta)
    return {
        "path": str(dest.relative_to(folder)),
        "patient": record.patient,
        "partition": partition,
        "sha256": meta["sha256"],
        "metadata_sha256": digest(dest / "metadata.json"),
    }


def plot(human, synthetic, path, spikes):
    fig, ax = plt.subplots(2, 3, figsize=(13, 7.5), layout="constrained")
    for label, c, group in [("Human", "#b74e27", human), ("Synthetic", "#007885", synthetic)]:
        for axis, key in zip(ax[0, :2], ["eeg", "seeg"], strict=True):
            curves = np.array(
                [r["profiles"][key + "_psd"] for r in group if key + "_psd" in r["profiles"]]
            )
            if not curves.size:
                continue
            axis.semilogy(FREQ, np.median(curves, axis=0), color=c, label=label)
            axis.fill_between(FREQ, *np.percentile(curves, [25, 75], axis=0), color=c, alpha=0.16)
            axis.set(title=key.upper() + " spectrum", xlabel="Hz", ylabel="µV²/Hz")

        def curve(axis, key, t, title, y, group=group, label=label, c=c):
            waves = [r["profiles"][key] for r in group if key in r["profiles"]]
            if waves:
                axis.plot(t, np.median(waves, axis=0), color=c, label=label)
                axis.set(
                    title=title,
                    xlabel="Percentile" if key.endswith("amplitude") else "ms",
                    ylabel=y,
                )

        curve(ax[0, 2], "lag", LAGS * 5, "Cross-modal lag", "Mean |r|")
        if spikes:
            curve(
                ax[1, 0],
                "depth_eta",
                np.arange(-100, 100) * 5,
                "Depth waveform at t0",
                "Peak-normalized",
            )
            curve(ax[1, 1], "scalp_eta", np.arange(-100, 100) * 5, "Scalp RMS at t0", "µV")
        else:
            curve(ax[1, 0], "seeg_amplitude", Q * 100, "Depth amplitude", "|µV|")
            curve(ax[1, 1], "eeg_amplitude", Q * 100, "Scalp amplitude", "|µV|")
        points = [r["metrics"] for r in group if "eeg.rms_uv" in r["metrics"]]
        ax[1, 2].scatter(
            [p["eeg.rms_uv"] for p in points],
            [p["seeg.rms_uv"] for p in points],
            color=c,
            label=label,
        )
    ax[1, 2].set(title="Patient variation", xlabel="EEG RMS (µV)", ylabel="SEEG RMS (µV)")
    for axis in ax.flat:
        axis.grid(alpha=0.2)
        if axis.has_data():
            axis.legend(frameon=False)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def serialize(row):
    return {
        **row,
        "metrics": {k: float(v) for k, v in row["metrics"].items()},
        "profiles": {k: v.tolist() for k, v in row["profiles"].items()},
    }


def seed_variability(rows):
    # One value per subject and seed after averaging the matched scalp montages.
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["patient"], row["run"]].append(row["metrics"])
    per_seed = [
        {"patient": p, "seed": s, "metrics": {k: float(v) for k, v in mean_dict(r).items()}}
        for (p, s), r in sorted(grouped.items())
    ]
    summary = {}
    for key in per_seed[0]["metrics"]:
        values = np.array(
            [
                [r["metrics"][key] for r in per_seed if r["patient"] == patient]
                for patient in sorted({r["patient"] for r in per_seed})
            ]
        )
        summary[key] = {
            "within_subject_sd": float(np.mean(values.std(axis=1, ddof=1))),
            "between_subject_sd": float(values.mean(axis=1).std(ddof=1)),
        }
    return {"by_seed": per_seed, "variation": summary}


def evaluate(plan, path, data, output):
    report = output / "report"
    report.mkdir(parents=True, exist_ok=False)
    shutil.copy(path, report / "protocol.yaml")
    inventory = {ds: verified(data, ds) for ds in nemar.VERSIONS}
    portable = output / "human"
    manifest = []
    for ds in ["nm000513", "nm000454", "nm000438", "ds004752"]:
        spikes = ds == "nm000513"
        records = (
            read_nemar(data / ds, ds, plan["scalp"])
            if ds in nemar.VERSIONS
            else openneuro(data / ds, plan["openneuro"])
        )
        runs = []
        montages = {}
        for rec in records:
            role = "evaluation"
            if spikes:
                role = next(
                    group
                    for group, ids in plan["koessler"].items()
                    if rec.patient.split(":")[-1] in ids
                )
            row, arrays = describe(rec, spikes)
            row.update(role=role, epochs=len(rec.seeg), native_hz=rec.info["native_hz"])
            manifest.append(write_record(portable, row, rec, arrays, role))
            runs.append(row)
            if role == "evaluation" and rec.scalp:
                montages[rec.patient] = rec.scalp
            print(rec.patient, rec.run, role, len(rec.seeg), flush=True)
        evaluated = [r for r in runs if r["role"] == "evaluation"]
        human = average(evaluated)
        sims = []
        for rec in simulated(output, plan, "spikes" if spikes else "background"):
            for montage in montages.values():
                row, _ = describe(rec, spikes, montage)
                row["native_snr_db"] = rec.info["native_snr_db"]
                sims.append(row)
        virtual = average(sims)
        result = {
            "human_runs": [serialize(r) for r in runs],
            "human_patients": [serialize(r) for r in human],
            "synthetic_patients": [serialize(r) for r in virtual],
            "synthetic_runs": [serialize(r) for r in sims],
            "seed_variability": seed_variability(sims),
            "comparison": compare(human, virtual),
        }
        save_json(report / (ds + ".json"), result)
        plot(human, virtual, report / (ds + ".png"), spikes)
        print(ds, len(human), "evaluation patients", flush=True)
        if ds == "ds004752":
            inventory[ds] = {
                "version": "1.0.1",
                "license": "CC0",
                "doi": "10.18112/openneuro.ds004752.v1.0.1",
                "subjects": plan["openneuro"],
                "source_files": {
                    rec.patient: rec.info["source_files"]
                    for rec in openneuro(data / ds, plan["openneuro"])
                },
            }
        inventory[ds].update(
            analyzed_runs=len(runs),
            evaluation_patients=len(human),
            analyzed_epochs=sum(r["epochs"] for r in runs),
            paired_evaluation_patients=len(montages),
        )
        if ds == "nm000438":
            inventory[ds]["exclusions"] = {"PennEPI00138": "Insufficient adjacent usable contacts"}
        save_json(report / "inventory.json", inventory)
        save_json(portable / "manifest.json", manifest)
    from .sensitivity import sensitivity

    sensitivity(output)
    from .ablation import perturbations

    perturbations(output, plan)
    from .study_summary import summarize

    summarize(report)
    print("Saved", report)
