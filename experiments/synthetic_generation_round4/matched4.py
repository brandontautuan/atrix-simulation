"""Exact Round 3 endpoints and matched synthetic diagnostics."""

import time
from collections import defaultdict

import numpy as np
from audit4 import (
    ARMS,
    OUT,
    PRIOR,
    RUN,
    X,
    Y,
    dump,
    fingerprint,
    read,
    rows,
    table,
    validate,
)
from candidate import assess, change, geometry
from estimators import power, trial_stats
from legacy import (
    analytic,
    components,
    core,
    evaluate,
    matched_draws,
    project,
    source_fields,
)
from packets4 import bank, quartet

from atrix.study_data import bipolar, from_pair
from atrix.study_metrics import analyze, prep


def cov(x):
    flat = x.transpose(1, 0, 2).reshape(x.shape[1], -1)
    return np.mean(abs((flat @ flat.T / flat.shape[1])[~np.eye(len(flat), dtype=bool)]))


def paired(x, y, g, h, indices):
    values = {}
    for key, first, second in [("on", x + g, y + h), ("off", g, h)]:
        values.update({key + "." + k: v for k, v in trial_stats(first, second).items()})
        for name, w in [("eeg", first), ("depth", second)]:
            values[key + "." + name + ".cov"] = cov(w)
            for t, sl in [("center", slice(95, 106)), ("pre", slice(20, 60))]:
                values[key + "." + name + "." + t + "_all"] = np.mean(w[:, :, sl] ** 2)
    for name, e, b in [("eeg", x, g), ("depth", y, h)]:
        part, _ = power(e + b, e, b, name == "depth", indices)
        values.update({name + "." + k: np.mean(v) for k, v in part.items()})
    values["on.contrast"] = np.median(power(x + g, x, g)[1])
    values["off.contrast"] = np.median(power(g, np.zeros_like(g), g)[1])
    return values


def packet_scores(pair, packet, indices, m):
    t = pair.truth
    out = {}
    for name, key in [("eeg", "eeg"), ("depth", "seeg")]:
        w = (t[key + "_gain_uv_per_nam"][:, :11] @ packet).reshape(-1, 32, 512).transpose(1, 0, 2)
        if name == "eeg":
            w = w[:, [pair.eeg.names.index(ch) for ch in m]]
            w -= w.mean(1, keepdims=True)
        else:
            w = bipolar(w, pair.seeg.names)[0]
        w = prep(w, 512, False)
        w -= w.mean(-1, keepdims=True)
        out[name + ".packet_cov"] = cov(w)
        for k, sl in [("center", slice(95, 106)), ("pre", slice(20, 60))]:
            z = w[:, :, sl] ** 2
            out[name + "." + k + "_packet"] = np.mean(z)
            out[name + "." + k + "_packet_peak_share"] = np.max(z.mean((0, 2))) / np.sum(
                z.mean((0, 2))
            )
            if name == "depth":
                out[name + "." + k + "_packet_selected"] = np.mean(z[np.arange(32), indices])
                out[name + "." + k + "_packet_selected_share"] = np.sum(
                    z[np.arange(32), indices]
                ) / np.sum(z)
    return out


def source_banks(pair, fields, seed):
    from backgrounds import dynamics

    info = dynamics(seed, 0, np.ones(16384), np.zeros((35, 16384)), 512)["BG2"]["parameters"]
    bg = bank(info["bursts"], 512, False)
    reg = bank(pair.meta["packets"], 512, True)
    return bg, reg


def replay_endpoints(result, prior):
    for name, arm in [("R", "R"), ("native00", "BG2"), ("native11", "swap"), ("weak", "weak")]:
        target = prior[arm]
        for k, v in result[name].items():
            if target.get(k):
                assert np.isclose(v, float(target[k]), atol=1e-7, rtol=0), (name, k, v, target[k])


def one(c, i, previous):
    start = time.perf_counter()
    config, meta = geometry(c, i)
    case = read(PRIOR / "confirmation.json")["cases"][i]
    assert meta["geometry_hash"] == case["geometry_hash"] and meta["seed"] == case["seed"]
    seed = config["seed"]
    pair, fields = source_fields(c, config)
    base = fields["BG2-noburst"]
    ref = (fields["BG2"] - base)[:11]
    reg = pair.truth["packets_nam"][:11]
    old, rate = change(fields, pair)
    assert rate == case["source_energy_scale"]
    bg, regional = source_banks(pair, fields, seed)
    analytic_event = analytic(pair, seed)
    weak = c.variant(c.configured(config, c.SETTINGS["folded_recruitment"]), regional=True)
    groups = defaultdict(list)
    traces = {}
    hashes = []
    for j, m in enumerate(canonical_montages()):
        fixed = analyze(from_pair(pair, "spikes", seed), True, m)[2]["seeg"]
        indices = np.argmax(abs(fixed[:, :, 100]), axis=1)
        groups["weak"].append(analyze(from_pair(weak, "spikes", seed), True, m)[0])
        groups["R"].append({**evaluate(c, pair, seed, "R", m, analytic_event, indices)[0]})
        baseline = None
        for mode, code, packet, meta4 in quartet(bg, regional, ref, reg, 512):
            key = mode + code
            f = base.copy()
            f[:11] += packet
            if code == "00":
                assert np.array_equal(f, fields["BG2"])
            if code == "11" and mode != "clock":
                assert np.array_equal(f, old)
            q = project(pair, f)
            scores, diag, a, b = evaluate(c, q, seed, key, m, analytic_event, indices)
            groups[key].append({**scores, **diag})
            if mode in ["native", "energy"] and (mode == "native" or code in ["10", "01"]):
                traces.setdefault(key, []).append({"anatomy": config["subject"], "arrays": (a, b)})
            comp = components(q, m)
            x, g = comp["eeg"]
            y, h = comp["seeg"]
            data = paired(x, y, g, h, indices)
            data.update(packet_scores(pair, packet, indices, m))
            data["on.A_contrast"] = diag["A.contrast_db"]
            data["on.deranged"] = scores["cross.deranged"]
            data["off.deranged"] = c.paired(g, h)["cross.deranged"]
            data.update({k: val for k, val in meta4.items() if not k.endswith("hash")})
            assert np.isclose(data["on." + Y], scores[Y], atol=1e-11)
            if code == "00":
                baseline = data["depth.center_background"]
            gain = np.sqrt(baseline / data["depth.center_background"])
            control = paired(x, y, g, h * gain, indices)
            control["gain"] = gain
            assert np.isclose(control["depth.center_background"], baseline, rtol=1e-12)
            assert control["on.contrast"] == data["on.contrast"]
            assert control["on.eeg.cov"] == data["on.eeg.cov"]
            groups[key + "-diag"].append(data)
            groups[key + "-sensor"].append(control)
            hashes.append(
                {
                    "anatomy": config["subject"],
                    "montage": j,
                    "mode": mode,
                    "arm": code,
                    **{k: v for k, v in meta4.items() if k.endswith("hash")},
                    "background_base": fingerprint(base),
                    "event_eeg": fingerprint(x),
                    "event_depth": fingerprint(y),
                    "noise_eeg": fingerprint(pair.truth["eeg_noise_uv"]),
                    "noise_depth": fingerprint(pair.truth["seeg_noise_uv"]),
                    "bg_eeg": fingerprint(g),
                    "bg_depth": fingerprint(h),
                    "scalp": fingerprint(a),
                    "diagnostic_scalp": fingerprint(a),
                    "depth": fingerprint(b),
                    "diagnostic_depth": fingerprint(y + h * gain),
                }
            )
        for key in ["native00", "native11"]:
            assert groups[key][-1]["eeg.center_event"] == groups["native00"][-1]["eeg.center_event"]
    values = {
        k: {name: np.mean([r[name] for r in group]) for name in group[0]}
        for k, group in groups.items()
    }
    replay_endpoints(values, previous)
    for key in ["native00", "native11"]:
        assert values[key][Y] == float(previous["BG2" if key == "native00" else "swap"][Y])
    for j in range(4):
        sample = [r for r in hashes if r["montage"] == j]
        for col in ["event_eeg", "event_depth", "background_base", "noise_depth", "noise_eeg"]:
            assert len({r[col] for r in sample}) == 1
        for mode in ["native", "energy", "clock"]:
            d = {r["arm"]: r for r in sample if r["mode"] == mode}
            for a, b in [("00", "01"), ("10", "11")]:
                assert all(d[a][k] == d[b][k] for k in ["pulse_hash", "timing_hash"])
    for key, items in traces.items():
        draw = matched_draws(c, items)
        values[key + "-draw"] = {k: v[0] for k, v in draw.items()}
    result = {
        "id": config["subject"],
        "values": values,
        "hashes": hashes,
        "seconds": time.perf_counter() - start,
    }
    return result


def canonical_montages():
    from shared import PLAN

    return PLAN["montages"]


def main():
    validate()
    start = time.perf_counter()
    c = core()
    prior = rows(PRIOR / "confirmation_anatomies.csv")
    outputs = []
    for i in range(20):
        name = f"V{700 + i}"
        path = RUN / (name + ".json")
        if path.is_file():
            r = read(path)
            assert r["lock"] == fingerprint(
                np.frombuffer((OUT / "lock.json").read_bytes(), dtype=np.uint8)
            )
        else:
            r = one(c, i, {v["arm"]: v for v in prior if v["anatomy"] == name})
            r["lock"] = fingerprint(np.frombuffer((OUT / "lock.json").read_bytes(), dtype=np.uint8))
            dump(path, r)
        outputs.append(r)
        print(name, round(r["seconds"], 2), flush=True)
    table(OUT / "hashes.csv", [x for r in outputs for x in r["hashes"]])
    values = {
        key: {
            k: np.array([r["values"][key][k] for r in outputs]) for k in outputs[0]["values"][key]
        }
        for key in outputs[0]["values"]
    }
    weak = np.median(values["weak"][X])
    gates = {}
    previous = read(PRIOR / "confirmation.json")["gates"]
    for mode in ["native", "energy", "clock"]:
        for code in ARMS:
            key = mode + code
            raw = values[key]
            gates[key] = {m: assess(key, raw, weak, m) for m in ["full", "matched"]}
            if mode != "clock":
                drawkey = ("native" + code if code in ("00", "11") else key) + "-draw"
                gates[key]["matched713"] = assess(key, values[drawkey], weak, "matched713")
    for name, arm in [("native00", "BG2"), ("native11", "swap")]:
        for m, g in gates[name].items():
            old = previous[arm][m]
            for k, v in g["metrics"].items():
                assert np.isclose(v["estimate"], old["metrics"][k]["estimate"], atol=1e-7, rtol=0)
                assert v["pass"] == old["metrics"][k]["pass"]
            assert g["pass"] == old["pass"]
    results = []
    for mode in ["native", "energy", "clock", "depth"]:
        for code in ARMS:
            key = ("energy" if mode == "depth" else mode) + code
            group = values[key + ("-sensor" if mode == "depth" else "-diag")]
            for i, r in enumerate(outputs):
                results.append(
                    {
                        "anatomy": r["id"],
                        "mode": mode,
                        "arm": code,
                        **{k: v[i] for k, v in group.items()},
                    }
                )
    table(OUT / "matched_anatomies.csv", results)
    dump(OUT / "gates.json", gates)
    dump(
        OUT / "execution.json",
        {
            "seconds": time.perf_counter() - start,
            "cases": len(outputs),
            "replay": "All 20 endpoint anatomies verified. Full and count matched gates checked.",
            "checkpoint_seconds": sum(r["seconds"] for r in outputs),
        },
    )


if __name__ == "__main__":
    main()
