"""Replay the frozen paired assay on verified synthetic inputs only."""

import csv
import json
import sys
from types import ModuleType

import numpy as np
from common import LOCK, OLD, PLAN, REPORT, ROOT, RUN, check, sha, write

from atrix.ensemble import patch_partner
from atrix.forward import gains, reference
from atrix.recording import load
from atrix.simulate import simulate
from atrix.study_data import from_pair
from atrix.study_metrics import analyze


# Bind only the utility symbols needed by the pinned numerical helpers.
# These scripts never use a patient file, including at import.
def helpers():
    shim = ModuleType("audit")
    shim.ROOT, shim.OUT, shim.REPORT, shim.sha = ROOT, RUN, REPORT, sha

    def denied(*args):
        raise PermissionError("Historical write disabled")

    shim.write = denied
    sys.modules["audit"] = shim
    sys.path.insert(0, str(ROOT / "experiments/synthetic_transfer"))
    import coupling

    return coupling


def montage_names():
    meta = json.loads((ROOT / "reports/validation/nm000513.json").read_text())
    montages = {}
    for row in meta["human_runs"]:
        if row["patient"] in {"nm000513:" + s for s in PLAN["replay"]["montages"]}:
            names = row["channels"]["eeg"]
            assert montages.setdefault(row["patient"], names) == names
    assert len(montages) == 4
    return montages


def synthetic_bundle(root, arm, seed, subject):
    if arm == "original":
        folder = root / "baseline/spikes" / str(seed)
        entry = next(
            r
            for r in json.loads((folder / "manifest.json").read_text())
            if r["patient"] == "synthetic:" + subject
        )
        assert entry["kind"] == "synthetic" and entry["path"] in [
            f"numpy/{s}/sub-{subject}" for s in ("train", "test", "validation")
        ]
    else:
        folder = root / "experiments"
        path = f"{arm}/bundles/spikes/{seed}/{subject}"
        entries = json.loads((ROOT / "reports/round2/bundles.json").read_text())
        entry = next(
            r for r in entries if r["path"] == path and r["patient"] == "synthetic:" + subject
        )
    path = folder / entry["path"]
    meta = path / "metadata.json"
    assert sha(meta) == entry["metadata_sha256"]
    md = json.loads(meta.read_text())
    assert (
        md["provenance"]["kind"] == "synthetic"
        and md["provenance"]["patient"] == "synthetic:" + subject
    )
    assert md["sha256"] == entry["sha256"]
    return load(path)


def opposing(pair, settings):
    """Add co-driven opposing banks as explicit latent dipoles in both projections."""
    truth = pair.truth
    seed = pair.meta["seed"]
    head = pair.meta["config"]["head"]
    xyz, axes, signals = [], [], []
    for event in pair.events:
        i = event["source"]
        rng = np.random.default_rng([seed, event["trial"], event["region"], 861])
        if rng.random() >= settings["active_fraction"]:
            continue
        point, axis = patch_partner(
            truth["source_xyz_mm"][i],
            truth["directions"][i],
            truth["contact_xyz_mm"],
            head["radius_mm"],
            {
                "normals": "opposed",
                "spacing_mm": settings["spacing_mm"],
                "normal_jitter_deg": settings["cone_deg"],
            },
            rng,
        )
        xyz.append(point)
        axes.append(axis)
        signals.append(truth["event_nam"][i] * settings["moment_ratio"])
    if not signals:
        return
    a, b = gains(
        pair.eeg.names,
        truth["scalp_xyz_mm"],
        truth["contact_xyz_mm"],
        np.array(xyz),
        np.array(axes),
        head["conductivity_s_m"],
    )
    for name, lead in [("eeg", a), ("seeg", b)]:
        sensor = getattr(pair, name)
        add = reference(lead, sensor.names, "average") @ np.array(signals)
        sensor.data += add
        truth[name + "_clean_uv"] += add
        truth[name + "_event_uv"] += add
    truth["source_xyz_mm"] = np.vstack([truth["source_xyz_mm"], xyz])
    truth["directions"] = np.vstack([truth["directions"], axes])
    for key in ["event_nam", "source_nam"]:
        truth[key] = np.vstack([truth[key], signals])
    truth["background_nam"] = np.vstack([truth["background_nam"], np.zeros_like(signals)])


def records(c, arm, root):
    settings = PLAN["visibility"]["new"].get(arm)
    for seed in c.PLAN["seeds"]:
        for config in c.study_configs(c.PLAN, c.PATH, seed, True):
            sub = config["subject"]
            if arm in ("original", "propagation", "background", "folded_patch", "phase") and root:
                pair = synthetic_bundle(root, "propagation" if arm == "phase" else arm, seed, sub)
            elif arm == "original":
                pair = simulate(config)
            elif arm in ("phase", "propagation", "background", "folded_patch"):
                pair = simulate(
                    c.configured(config, c.SETTINGS["propagation" if arm == "phase" else arm])
                )
            else:
                option = c.SETTINGS["propagation"]
                if arm in ("weak", "mixed"):
                    option = c.SETTINGS["folded_recruitment"]
                    if arm == "mixed":
                        option = {**option, "patch": {**option["patch"], "probability": 0.5}}
                config = c.configured(config, option)
                if arm == "shafts":
                    config = c.shafts(config)
                pair = c.variant(config, regional=arm != "pulse")
                if settings:
                    opposing(pair, settings)
            yield from_pair(pair, "spikes", seed)


def paired_draws(c, record, channels, rng, arm):
    _, _, data = analyze(record, True, channels)
    x, y = data["eeg"], data["seeg"]
    if arm == "phase":
        x = c.phase(x, int(record.run))
        x -= x.mean(axis=1, keepdims=True)
    out = []
    for _ in range(40):
        rows = rng.choice(len(x), 32, replace=False)
        contacts = rng.choice(y.shape[1], 14, replace=False)
        # The assay requires equal weighting of all epochs, then all anatomies.
        out.append(c.native_stats(x[rows], y[rows][:, contacts]))
    return out


def summarize(c, rows, draws, reference_data, arm):
    output = {}
    for mode in ["full", "matched", "matched713"]:
        refmode = "full" if mode == "full" else "matched"
        historic = reference_data["intervals"][refmode]["human"]
        human = reference_data["metrics"][refmode]["human"]
        groups = c.average([{**row, "profiles": {}} for row in rows if row["mode"] == refmode])
        keys = sorted(
            set(c.MEASURES)
            | set(LOCK["joint_metrics"])
            | {
                "eeg.abs_corr",
                "eeg.abs_cov_uv2",
                "eeg.theta",
                "eeg.alpha",
                "eeg.beta",
                "eeg.delta",
                "eeg.slope",
                "eeg.p99_uv",
            }
        )
        vals = {}
        for key in keys:
            if key not in historic and key not in human:
                continue
            if mode == "matched713":
                a = np.array(
                    [
                        np.mean([[v[key] for v in d] for d in draws[g["patient"]]], axis=0)
                        for g in groups
                    ]
                )
                samples = np.median(a, axis=1)
            else:
                samples = np.array([g["metrics"][key] for g in groups])
                a = samples[:, None]
            indices = np.random.default_rng(42).integers(5, size=(10000, 5))
            extract = lambda x: np.median(np.median(x, axis=-2), axis=-1)
            median = extract(a)
            ci = np.quantile(extract(a[indices]), [0.025, 0.975])
            h = historic.get(key, human.get(key))
            norm = human[key]["real_pair_median"]
            from scipy.stats import wasserstein_distance

            hv = [
                r["metrics"][key]
                for r in reference_data["runs"]
                if r["mode"] == refmode and r["arm"] == "human"
            ]
            patients = [
                r for r in reference_data["runs"] if r["mode"] == refmode and r["arm"] == "human"
            ]
            per_person = [
                np.mean([v for v, r in zip(hv, patients) if r["patient"] == p])
                for p in sorted({r["patient"] for r in patients})
            ]
            if len(per_person) != 4:
                raise ValueError("Missing aggregate")
            w = wasserstein_distance(per_person, samples)
            vals[key] = {
                "median": median,
                "ci95": ci,
                "values": samples,
                "human": h.get("median", h.get("human")),
                "human_ci95": h.get("ci95"),
                "human_real_pair": norm,
                "ratio": w / norm if norm > 1e-10 else None,
                "wasserstein": w,
                "eligibility": "cached aggregate",
            }
        output[mode] = vals
    return output


def verify(data, old, arm):
    delta = []
    for mode in ["full", "matched"]:
        for k, v in old["intervals"][mode][arm].items():
            x = data[mode][k]
            for key in ["values", "ci95", "median"]:
                delta.append(np.max(np.abs(np.array(x[key]) - v[key])))
        for k in LOCK["joint_metrics"]:
            delta.append(abs(data[mode][k]["ratio"] - old["metrics"][mode][arm][k]["ratio"]))
    if max(delta) > PLAN["replay"]["tolerance"]:
        raise ValueError(f"{arm} replay mismatch: {max(delta)}")
    return max(delta)


def gate(data, weak):
    checks = {
        k: abs(data[k]["median"] - data[k]["human"]) <= limit
        for k, limit in LOCK["criteria"].items()
    }
    ratios = {k: data[k]["ratio"] for k in LOCK["joint_metrics"]}
    n = sum(
        v is not None and v <= LOCK["maximum_wasserstein_over_real_pair_median"]
        for v in ratios.values()
    )
    residual = data["cross.residual_excess"]["ci95"][0]
    complete = all(v is not None for v in ratios.values()) and all(
        data[k]["human_ci95"] for k in checks
    )
    return {
        "checks": checks,
        "joint": ratios,
        "joint_passes": n,
        "residual_lower": residual,
        "weak_contrast": weak,
        "passed": bool(
            complete
            and all(checks.values())
            and n >= LOCK["minimum_joint_metrics"]
            and residual > 0
            and weak <= LOCK["weak_max_contrast_db"]
        ),
        "complete": complete,
    }


def main():
    check()
    c = helpers()
    old = json.loads((OLD / "coupling.json").read_text())
    root = ROOT.parent / "atrix-simulation/runs/round2"
    if not (root / "baseline/spikes").exists():
        root = None
    montages = montage_names()
    spec = PLAN["visibility"]
    arms = [*spec["prior"], spec["control"], *spec["new"]]
    data = {}
    for arm in arms:
        rows = []
        draws = {}
        rng = np.random.default_rng(713)
        for record in records(c, arm, root):
            rows.extend(c.calc(record, arm, montages))
            for channels in montages.values():
                draws.setdefault(record.patient, []).append(
                    paired_draws(c, record, channels, rng, arm)
                )
        result = summarize(c, rows, draws, old, arm)
        data[arm] = {
            "results": result,
            "origin": "synthetic bundle"
            if root and arm in ("original", "propagation", "background", "folded_patch", "phase")
            else "regenerated",
        }
        if arm not in spec["new"]:
            data[arm]["replay_max_delta"] = verify(result, old, arm)
        print(arm, round(result["full"]["spike.scalp_contrast_db"]["median"], 3), flush=True)
        write(RUN / "paired_partial.json", data)
    table = []
    for name, entry in data.items():
        entry["gate"] = {}
        for mode, metrics in entry["results"].items():
            weak = data["weak"]["results"][mode]["spike.scalp_contrast_db"]["median"]
            outcome = gate(metrics, weak)
            entry["gate"][mode] = outcome
            row = dict(
                arm=name,
                mode=mode,
                origin=entry["origin"],
                **{k: metrics[k]["median"] for k in LOCK["criteria"]},
                joint=outcome["joint_passes"],
                passed=outcome["passed"],
            )
            table.append(row)
    eligible = [arm for arm in spec["new"] if all(g["passed"] for g in data[arm]["gate"].values())]

    def gap(arm, key):
        x = data[arm]["results"]["full"][key]
        return abs(x["median"] - x["human"])

    selected = min(
        eligible,
        key=lambda arm: (gap(arm, "spike.scalp_contrast_db"), gap(arm, "cross.residual_excess")),
        default="regional",
    )
    print("Selected", selected)
    write(
        REPORT / "physiology.json",
        {
            "arms": data,
            "selected": selected,
            "passed": bool(eligible),
            "independent": "deferred",
            "budget": 12,
            "legacy_controls": 9,
        },
    )
    with (REPORT / "paired.csv").open("w") as fp:
        writer = csv.DictWriter(fp, fieldnames=table[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)


if __name__ == "__main__":
    main()
