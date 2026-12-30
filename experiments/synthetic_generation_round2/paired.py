"""Matched background transfer into the frozen legacy event assay, no candidate search."""

import json
import time
from copy import deepcopy

import numpy as np
from backgrounds import dynamics
from base import OLD, REPORT, ROOT, check, dump, note
from physiology import gate, helpers, montage_names, paired_draws, summarize

from atrix.study_data import from_pair


def main():
    check()
    start = time.perf_counter()
    c = helpers()
    reference = json.loads((ROOT / "reports/round3_transfer/coupling.json").read_text())
    history = json.loads((OLD / "physiology.json").read_text())
    montages = montage_names()
    output = {}
    rows = {k: [] for k in ["BG1", "BG2"]}
    draws = {k: {} for k in rows}
    rng = {k: np.random.default_rng(713) for k in rows}
    for seed in c.PLAN["seeds"]:
        for config in c.study_configs(c.PLAN, c.PATH, seed, True):
            pair = c.variant(c.configured(config, c.SETTINGS["propagation"]), regional=True)
            t = pair.truth
            hz = config["source_hz"]
            n = hz * 32
            # Eleven persistent regional and 24 distributed columns. Leave event-only dipoles untouched.
            ix = np.r_[np.arange(11), np.arange(len(t["source_nam"]) - 24, len(t["source_nam"]))]
            assert not np.any(t["event_nam"][ix])
            sources = dynamics(config["seed"], 0, np.ones(n), np.zeros((35, n)), hz)
            for family, group in rows.items():
                q = deepcopy(pair)
                v = q.truth
                v["background_nam"][:] = 0
                v["background_nam"][ix] = sources[family]["activity"]
                v["source_nam"] = v["background_nam"] + v["event_nam"]
                for name in ["eeg", "seeg"]:
                    lead = v[name + "_gain_uv_per_nam"]
                    assert np.array_equal(lead @ v["event_nam"], t[name + "_event_uv"])
                    v[name + "_clean_uv"] = lead @ v["source_nam"]
                    getattr(q, name).data = v[name + "_clean_uv"] + v[name + "_noise_uv"]
                record = from_pair(q, "spikes", seed)
                group.extend(c.calc(record, family, montages))
                for channels in montages.values():
                    draws[family].setdefault(record.patient, []).append(
                        paired_draws(c, record, channels, rng[family], family)
                    )
            print("Paired", seed, config["subject"], flush=True)
    for family, group in rows.items():
        stats = summarize(c, group, draws[family], reference, family)
        outcome = {
            m: gate(x, history["arms"]["weak"]["results"][m]["spike.scalp_contrast_db"]["median"])
            for m, x in stats.items()
        }
        output[family] = {
            "metrics": stats,
            "historical_thresholds": outcome,
            "weak_control": "historical reference, not a fresh weak-visibility condition",
            "scope": "development only, no independent pass",
        }
    path = REPORT / "paired.json"
    dump(path, output)
    note("2-paired", "complete", start, [path], families=list(output))


if __name__ == "__main__":
    main()
