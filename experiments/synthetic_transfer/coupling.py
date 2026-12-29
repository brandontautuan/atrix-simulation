"""Network-specific diagnostics and paired anatomy experiment on development data."""

import json

import numpy as np
import yaml
from audit import OUT, REPORT, ROOT, sha, write
from mechanisms import shafts, variant

from atrix.recording import load
from atrix.round2 import configured
from atrix.study import protocol, study_configs
from atrix.study_data import from_pair, simulated
from atrix.study_metrics import analyze, coupled, modality, spike_metrics
from atrix.study_report import average, compare, mean_dict

BASE = ROOT / "runs/round2/baseline"
HUMAN = BASE / "human"
OLD = ROOT / "reports/validation/nm000513.json"
PATH = ROOT / "configs/validation.yaml"
PLAN = protocol(PATH)
SETTINGS = yaml.safe_load((ROOT / "configs/round2.yaml").read_text())["experiments"]
CACHE = OUT / "coupling"
MEASURES = [
    "cross.abs_corr",
    "cross.shifted",
    "cross.deranged",
    "cross.derangement_loss",
    "cross.residual",
    "cross.residual_shifted",
    "cross.residual_deranged",
    "cross.template_scalp_fraction",
    "cross.template_depth_fraction",
    "cross.excess_over_shuffle",
    "cross.residual_excess",
    "cross.template_only",
    "cross.peak_lag_ms",
    "spike.scalp_contrast_db",
    "spike.repeatability_db",
    "spike.peak_uv",
    "spike.width_ms",
    "seeg.abs_corr",
    "seeg.abs_cov_uv2",
    "seeg.theta",
    "eeg.rms_uv",
]
ARMS = [
    "original",
    "propagation",
    "background",
    "folded_patch",
    "phase",
    "pulse",
    "regional",
    "shafts",
    "weak",
    "mixed",
]


def normalized(x):
    x = x - x.mean(-1, keepdims=True)
    return x / np.maximum(x.std(-1, keepdims=True), 1e-10)


def corr(a, b):
    a = a.transpose(1, 0, 2).reshape(a.shape[1], -1)
    b = b.transpose(1, 0, 2).reshape(b.shape[1], -1)
    return np.abs(a @ b.T / a.shape[1]).mean()


def derangements(n, seed):
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    for _ in range(12):
        perm = rng.permutation(n)
        while np.any(idx == perm):
            perm = rng.permutation(n)
        yield perm


def paired(a, b, seed=904):
    """Compute within-network statistics. Templates cross-fit, never fitted on their test epochs."""
    x, y = normalized(a), normalized(b)
    intact = corr(x, y)
    shifted = corr(x, np.roll(y, 1, axis=0))
    shuffled = np.mean([corr(x, y[p]) for p in derangements(len(y), seed)])
    result = {
        "cross.abs_corr": intact,
        "cross.shifted": shifted,
        "cross.excess_over_shuffle": intact - shifted,
        "cross.deranged": shuffled,
        "cross.derangement_loss": intact - shuffled,
    }
    residual = []
    for parity in (0, 1):
        test = np.arange(len(x)) % 2 == parity
        ta, tb = a[~test].mean(0), b[~test].mean(0)
        rx, ry = normalized(a[test] - ta), normalized(b[test] - tb)
        r = corr(rx, ry)
        null = corr(rx, np.roll(ry, 1, axis=0))
        residual.append(
            {
                "cross.template_only": corr(normalized(ta[None]), normalized(tb[None])),
                "cross.residual": r,
                "cross.residual_shifted": null,
                "cross.residual_excess": r - null,
                "cross.residual_deranged": np.mean(
                    [corr(rx, ry[p]) for p in derangements(len(ry), seed + 1)]
                ),
                "cross.template_scalp_fraction": np.sum(ta**2)
                / np.mean(np.sum(a[test] ** 2, axis=(1, 2))),
                "cross.template_depth_fraction": np.sum(tb**2)
                / np.mean(np.sum(b[test] ** 2, axis=(1, 2))),
            }
        )
    result.update(mean_dict(residual))
    return {k: float(v) for k, v in result.items()}


def native_stats(a, b):
    metrics = paired(a, b)
    spike_metrics(a, b, metrics, {})
    modality(b, "seeg", metrics, {})
    modality(a, "eeg", metrics, {})
    coupled(a, b, metrics, {})
    return {key: float(value) for key, value in metrics.items()}


def human():
    original = json.loads(OLD.read_text())
    saved = {(row["patient"], row["run"]): row for row in original["human_runs"]}
    entries = json.loads((HUMAN / "manifest.json").read_text())
    rows, montages = [], {}
    rng = np.random.default_rng(713)
    for e in entries:
        if e["partition"] != "evaluation" or not e["patient"].startswith("nm000513:"):
            continue
        name = e["path"].split("nm000513-")[1][3:]
        row = saved[e["patient"], name]
        montages[e["patient"]] = row["channels"]["eeg"]
        path = HUMAN / e["path"] / "epochs.npz"
        assert sha(path) == e["sha256"]
        with np.load(path) as f:
            a, b = f["eeg"].astype(float), f["seeg"].astype(float)
        full = paired(a, b)
        for key in ["cross.abs_corr", "cross.excess_over_shuffle"]:
            np.testing.assert_allclose(full[key], row["metrics"][key], atol=1e-7)
        matched = []
        for _ in range(40):
            t = rng.choice(len(b), 32, replace=False)
            ch = rng.choice(b.shape[1], 14, replace=False)
            matched.append(native_stats(a[t], b[t][:, ch]))
        for match, metrics in [
            ("full", {**row["metrics"], **full}),
            ("matched", mean_dict(matched)),
        ]:
            rows.append(
                {
                    "patient": e["patient"],
                    "run": name,
                    "arm": "human",
                    "mode": match,
                    "metrics": metrics,
                    "epochs": len(a),
                    "contacts": b.shape[1],
                    "sha256": e["sha256"],
                }
            )
            if match == "matched":
                rows[-1]["draws"] = matched
        print(name, "checked", flush=True)
    return rows, montages


def phase(x, seed):
    rng = np.random.default_rng(seed)
    f = np.fft.rfft(x, axis=-1)
    theta = rng.uniform(-np.pi, np.pi, f.shape)
    theta[..., 0] = theta[..., -1] = 0.0
    return np.fft.irfft(f * np.exp(1j * theta), n=x.shape[-1], axis=-1)


def calc(record, arm, montages):
    result = []
    for patient, channels in montages.items():
        metrics, _, arrays = analyze(record, True, channels)
        a, b = arrays["eeg"], arrays["seeg"]
        if arm == "phase":
            a = phase(a, int(record.run))
            a -= a.mean(axis=1, keepdims=True)
            metrics = native_stats(a, b)

        else:
            metrics.update(paired(a, b))
        for mode in ("full", "matched"):
            data = metrics
            if mode == "matched" and b.shape[1] != 14:
                rng = np.random.default_rng(int(record.run))
                sub = [
                    native_stats(a, b[:, rng.choice(b.shape[1], 14, replace=False)])
                    for _ in range(40)
                ]
                data = {k: float(np.median([v[k] for v in sub])) for k in sub[0]}
            result.append(
                {
                    "patient": record.patient,
                    "run": record.run,
                    "montage": patient,
                    "arm": arm,
                    "mode": mode,
                    "metrics": data,
                    "contacts": b.shape[1],
                    "epochs": len(a),
                }
            )
    return result


def generate(arm):
    if arm == "original":
        yield from simulated(BASE, PLAN, "spikes")
        return
    for seed in PLAN["seeds"]:
        for c in study_configs(PLAN, PATH, seed, True):
            if arm in ("propagation", "phase", "background", "folded_patch"):
                folder = (
                    ROOT / "runs/round2/experiments" / ("propagation" if arm == "phase" else arm)
                )
                pair = load(folder / "bundles/spikes" / str(seed) / c["subject"])
            else:
                if arm in ("weak", "mixed"):
                    settings = SETTINGS["folded_recruitment"]
                    if arm == "mixed":
                        settings = {**settings, "patch": {**settings["patch"], "probability": 0.5}}
                    c = configured(c, settings)
                else:
                    c = configured(c, SETTINGS["propagation"])
                if arm == "shafts":
                    c = shafts(c)
                pair = variant(c, regional=arm != "pulse")
            yield from_pair(pair, "spikes", seed)


def table(arm, montages):
    suffix = "_v2" if arm in ("phase", "shafts") else ""
    path = CACHE / (arm + suffix + ".json")
    if path.exists():
        return json.loads(path.read_text())
    rows = []
    for record in generate(arm):
        rows.extend(calc(record, arm, montages))
    write(path, rows)
    print(arm, len(rows), flush=True)
    return rows


def summarize(rows):
    # Average networks within each person. The historic count-matched estimate
    # takes the median across people first, then the median across the 40 draws.
    matched_draws = {}
    for person in sorted({r["patient"] for r in rows if r["arm"] == "human"}):
        records = [r for r in rows if r["patient"] == person and r["mode"] == "matched"]
        if "draws" in records[0]:
            for key in records[0]["metrics"]:
                values = np.array([[d[key] for d in r["draws"]] for r in records])
                matched_draws.setdefault(key, []).append(values.mean(axis=0))
                for r in records:
                    r["metrics"][key] = float(np.median(values.mean(axis=0)))
            for r in records:
                del r["draws"]
    for row in rows:
        row["profiles"] = {}
    stats = {}
    intervals = {}
    for mode in ["full", "matched"]:
        cohort = {
            arm: average([r for r in rows if r["arm"] == arm and r["mode"] == mode])
            for arm in ["human", *ARMS]
        }
        stats[mode] = {}
        intervals[mode] = {}
        for arm, group in cohort.items():
            stats[mode][arm] = compare(cohort["human"], group)
            intervals[mode][arm] = {}
            for key in MEASURES:
                if key not in group[0]["metrics"]:
                    continue
                vals = np.array([x["metrics"][key] for x in group])
                rng = np.random.default_rng(42)
                idx = rng.integers(len(vals), size=(10000, len(vals)))
                draws = np.median(vals[idx], axis=1)
                median = float(np.median(vals))
                if mode == "matched" and arm == "human":
                    samples = np.array(matched_draws[key])
                    median = float(np.median(np.median(samples, axis=0)))
                    draws = np.median(np.median(samples[idx], axis=1), axis=1)
                intervals[mode][arm][key] = {
                    "median": median,
                    "values": vals.tolist(),
                    "ci95": np.percentile(draws, [2.5, 97.5]).tolist(),
                    "patients": [r["patient"] for r in group],
                }
                if arm not in ["human", "propagation"]:
                    orig = np.array([x["metrics"][key] for x in cohort["propagation"]])
                    delta = np.median((vals - orig)[idx], axis=1)
                    intervals[mode][arm][key]["paired_delta_ci95"] = np.percentile(
                        delta, [2.5, 97.5]
                    ).tolist()
    prior = json.loads(OLD.read_text())["comparison"]
    for arm in ["original", "propagation", "folded_patch", "background"]:
        historical = (
            prior
            if arm == "original"
            else json.loads((ROOT / "reports/round2" / (arm + ".json")).read_text())["datasets"][
                "nm000513"
            ]["comparison"]
        )
        for key in [
            "cross.abs_corr",
            "cross.excess_over_shuffle",
            "spike.scalp_contrast_db",
            "seeg.abs_corr",
            "seeg.abs_cov_uv2",
            "seeg.theta",
        ]:
            np.testing.assert_allclose(
                stats["full"][arm][key]["synthetic"], historical[key]["synthetic"], atol=1e-7
            )
    for row in rows:
        del row["profiles"]
    old = json.loads((ROOT / "reports/validation/sensitivity.json").read_text())["metrics"]
    for key in ["cross.abs_corr", "cross.excess_over_shuffle", "spike.scalp_contrast_db"]:
        np.testing.assert_allclose(
            intervals["matched"]["human"][key]["median"], old[key]["subsampled_human"], atol=1e-7
        )
    write(
        REPORT / "coupling.json",
        {
            "metrics": stats,
            "intervals": intervals,
            "runs": rows,
            "versions": {
                "simulator": "41e2323",
                "dataset": "nm000513/v1.0.1",
                "license": "CC BY 4.0",
            },
            "seeds": PLAN["seeds"],
            "bootstrap": 42,
            "matched_channels": 14,
            "matched_epochs": 32,
            "human_matched_draws": {k: np.array(v).tolist() for k, v in matched_draws.items()},
            "note": "All human networks used for development. No external scores.",
        },
    )


def execute():
    path = CACHE / "human_medians.json"
    if path.exists():
        rows, montages = json.loads(path.read_text())
    else:
        rows, montages = human()
        write(path, [rows, montages])
    for arm in ARMS:
        rows.extend(table(arm, montages))
    summarize(rows)


if __name__ == "__main__":
    execute()
