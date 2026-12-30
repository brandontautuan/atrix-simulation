"""Compute missing clock11 sensitivity. Clock11 has BG2 waveforms so it cannot reuse native11."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.permutations import draws
from audit4 import GATE, OUT, PRIOR, dump, read, sha, validate
from candidate import assess, geometry
from estimators import trial_stats
from legacy import core, project, source_fields
from matched4 import canonical_montages, source_banks
from packets4 import quartet

from atrix.study_data import from_pair
from atrix.study_metrics import analyze


def main():
    validate()
    assert sha(Path(__file__)) == read(OUT / "clock_lock.json")["code"]
    c = core()
    results = []
    keys = [*GATE["criteria"], *GATE["joint_metrics"]]
    for i in range(20):
        config, _ = geometry(c, i)
        pair, fields = source_fields(c, config)
        seed = config["seed"]
        base = fields["BG2-noburst"]
        bg, reg = source_banks(pair, fields, seed)
        ref = (fields["BG2"] - base)[:11]
        packet = next(
            z
            for m, a, z, _ in quartet(bg, reg, ref, pair.truth["packets_nam"][:11], 512)
            if m == "clock" and a == "11"
        )
        q = base.copy()
        q[:11] += packet
        assert not np.array_equal(q, fields["BG2"])
        record = from_pair(project(pair, q), "spikes", seed)
        samples = []
        for m, index in zip(canonical_montages(), draws(i), strict=True):
            raw, _, data = analyze(record, True, m)
            x, y = data["eeg"], data["seeg"]
            scores = []
            for t, ch in index:
                shuffled = trial_stats(x[t], y[t][:, ch])
                vec = [shuffled[k] if k in shuffled else raw[k] for k in keys]
                if not scores:
                    exact = c.native_stats(x[t], y[t][:, ch])
                    assert np.allclose(vec, [exact[k] for k in keys], rtol=1e-10, atol=1e-10)
                scores.append(vec)
            samples.append(scores)
        results.append(np.mean(samples, axis=0))
    vals = {k: np.array(results)[:, :, i] for i, k in enumerate(keys)}
    weak = read(PRIOR / "confirmation.json")["gates"]["BG2"]["full"]["weak_contrast"]
    dump(OUT / "clock11.json", assess("clock11", vals, weak, "matched713"))


if __name__ == "__main__":
    main()
