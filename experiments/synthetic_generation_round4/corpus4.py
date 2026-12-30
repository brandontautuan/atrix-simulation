"""Supplementary factorial with actual development sham blocks, clusters and artifacts."""

import time

import numpy as np
from audit4 import OUT, PORT, RUN, dump, fingerprint, read, sha, table, validate
from cohort import centered
from estimators import align_native, trial_stats
from packets4 import bank, quartet

from atrix.study_data import bipolar


def regional(a, p):
    from base import rng

    bursts = []
    for second in range(32):
        r = rng(a, p, 701, second)
        for j in r.choice(11, r.integers(2, 6), replace=False):
            bursts.append(
                {
                    "trial": second,
                    "source": j,
                    "hz": r.uniform(9, 18),
                    "phase": r.uniform(-np.pi, np.pi),
                    "center_s": r.uniform(0.2, 0.8),
                    "sigma_s": r.uniform(0.09, 0.2),
                    "amplitude_nam": r.uniform(35, 100),
                }
            )
    return bank(bursts, 500, True)


def parent(a, p, shard):
    from backgrounds import source_fields
    from components import car, process
    from engine import anatomy, slices
    from verify import replay

    d, _ = replay(a, p, shard)
    head, lead, _, _ = anatomy(a)
    blocks = d["meta"]["blocks"]
    names = d["meta"]["depth_names"]
    bg = d["data"]["BG2"]
    x = bg["arrays"]
    _, family = source_fields(a, p, head, blocks)
    base = family["BG2-noburst"]["activity"]
    ref = (family["BG2"]["activity"] - base)[:11]
    orig = bank(bg["latent"]["parameters"]["bursts"], 500, False)
    replacement = regional(a, p)
    from packets4 import assemble

    reg = assemble(replacement, [j.source for j in replacement], 500)[0]
    markers = np.array([b["center"] for b in blocks])
    starts = [b["start"] for b in blocks]
    sel = np.array([i for i, b in enumerate(blocks) if b["target"]])
    neg = np.array(
        [
            next(
                j
                for j, n in enumerate(blocks)
                if not n["target"] and n["slot"] == blocks[i]["slot"]
            )
            for i in sel
        ]
    )
    event = centered(align_native(d["event_native"]["C"], markers))
    depth = bipolar(centered(align_native(d["event_native"]["depth"], markers)), names)[0]
    assert not np.any(event[neg]) and not np.any(depth[neg])
    cluster = np.array([bool(blocks[i]["gap"]) for i in sel])
    peaks = np.array([blocks[i]["actual_peaks"]["C"] for i in sel])
    window = np.arange(-10, 11)[None, :] + peaks[:, None]

    def local(w):
        return np.mean(np.take_along_axis(w[sel], window[:, None, :], axis=2) ** 2, axis=(1, 2))

    ev = local(x["C_event"])
    weak = 10 * np.log10(1 + ev / local(x["background"])) <= 1
    masks = {
        "all": np.ones(len(sel), bool),
        "weak": weak,
        "strong": ~weak,
        "cluster": cluster,
        "isolated": ~cluster,
    }
    results = {}
    hashes = []
    for mode, code, pack, meta in quartet(orig, replacement, ref, reg, 500):
        if mode == "clock":
            continue
        activity = base.copy()
        activity[:11] += pack
        if code == "00":
            assert np.array_equal(activity, bg["latent"]["source"])
        g = car(lead[0] @ activity) + bg["latent"]["noise"]
        h = car(lead[1] @ activity) + bg["latent"]["depth_noise"]
        g = g.reshape(19, 8, 2000).transpose(1, 0, 2) + d["artifact_native"]
        h = h.reshape(len(names), 8, 2000).transpose(1, 0, 2)
        if code == "00":
            assert np.array_equal(g, bg["native"])
        crop = slices(process(g), starts)
        assert (
            np.max(abs(slices(process(g + d["event_native"]["C"]), starts) - crop - x["C_event"]))
            < 1e-9
        )
        gs = centered(align_native(g, markers))
        hs = bipolar(centered(align_native(h, markers)), names)[0]
        contrast = 10 * np.log10(1 + ev / local(crop))
        results[mode, code] = [
            gs[sel] + event[sel],
            hs[sel] + depth[sel],
            gs[sel],
            hs[sel],
            gs[neg],
            hs[neg],
            contrast,
        ]
        hashes.append(
            {
                "parent": d["meta"]["id"],
                "mode": mode,
                "arm": code,
                "source": meta["source_hash"],
                "schedule": meta["timing_hash"],
                "assignment": meta["assignment_hash"],
                "artifact": fingerprint(d["artifact_native"]),
                "event": fingerprint(event),
                "depth_event": fingerprint(depth),
                "scalp_background": fingerprint(g),
                "depth_background": fingerprint(h),
                "noise": fingerprint(bg["latent"]["noise"]),
                "depth_noise": fingerprint(bg["latent"]["depth_noise"]),
                "crop": fingerprint(crop),
            }
        )
    return results, masks, hashes


def one(a):
    shard = read(PORT / "manifest/corpus" / f"V{a:03d}.json")
    parents = [parent(a, p, shard) for p in range(8)]
    groups = {k: np.concatenate([r[1][k] for r in parents]) for k in parents[0][1]}
    rows = []
    for mode, code in parents[0][0]:
        arrays = [np.concatenate([r[0][mode, code][i] for r in parents]) for i in range(7)]
        for name, mask in groups.items():
            if mask.sum() < 4:
                continue
            result = {
                "anatomy": f"V{a:03d}",
                "mode": mode,
                "arm": code,
                "stratum": name,
                "n": mask.sum(),
            }
            for condition, i in [("on", 0), ("off", 2), ("sham", 4)]:
                g, h = [x[mask] for x in arrays[i : i + 2]]
                result.update({condition + "." + k: v for k, v in trial_stats(g, h).items()})
                result[condition + ".depth_center_all"] = np.mean(h[:, :, 95:106] ** 2)
                result[condition + ".depth_pre_all"] = np.mean(h[:, :, 20:60] ** 2)
                result[condition + ".eeg_center_all"] = np.mean(g[:, :, 95:106] ** 2)
                result[condition + ".eeg_pre_all"] = np.mean(g[:, :, 20:60] ** 2)
            result["on.contrast"] = np.mean(arrays[6][mask])
            rows.append(result)
    return {
        "rows": rows,
        "hashes": [h for r in parents for h in r[2]],
        "lock": sha(OUT / "lock.json"),
    }


def main():
    validate()
    start = time.perf_counter()
    results = []
    for i in range(24):
        path = RUN / f"V{i:03d}.json"
        r = read(path) if path.is_file() else one(i)
        assert r["lock"] == sha(OUT / "lock.json")
        if not path.exists():
            dump(path, r)
        results.append(r)
        print("Corpus", i, flush=True)
    table(OUT / "corpus_anatomies.csv", [x for r in results for x in r["rows"]])
    table(OUT / "corpus_hashes.csv", [x for r in results for x in r["hashes"]])
    dump(
        OUT / "corpus_run.json",
        {"seconds": time.perf_counter() - start, "anatomies": len(results), "parents": 192},
    )


if __name__ == "__main__":
    main()
