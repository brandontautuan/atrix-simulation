"""Describe the projection of the existing packets. No new source policies or fits."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit4 import OUT, RUN, read, table, validate
from candidate import geometry
from legacy import core, source_fields
from matched4 import canonical_montages, source_banks
from packets4 import quartet

from atrix.study_data import bipolar, from_pair
from atrix.study_metrics import analyze, prep


def projection(x, lead, index, sl):
    # Energy per independent source, followed by diagonal and cross-source contributions.
    z = x[:, :, sl]
    weights = lead[index]
    diag = np.mean((z * weights[:, :, None]) ** 2, axis=(0, 2))
    measured = np.mean(np.einsum("ij,ijt->it", weights, z) ** 2)
    local = np.mean(z**2, axis=(0, 2))
    geometry = np.mean(weights**2, axis=0)
    independent = geometry @ local
    return {
        "source_energy": np.sum(local),
        "diag": diag.sum(),
        "independent": independent,
        "alignment": diag.sum() - independent,
        "interference": measured - diag.sum(),
        "total": measured,
        "largest_share": np.max(diag) / diag.sum(),
    }


def head(c, i):
    config, _ = geometry(c, i)
    pair, fields = source_fields(c, config)
    record = from_pair(pair, "spikes", config["seed"])
    fixed = analyze(record, True, canonical_montages()[0])[2]["seeg"]
    index = np.argmax(abs(fixed[:, :, 100]), axis=1)
    lead = bipolar(pair.truth["seeg_gain_uv_per_nam"][None, :, :11], pair.seeg.names)[0][0]
    bg, reg = source_banks(pair, fields, config["seed"])
    ref = (fields["BG2"] - fields["BG2-noburst"])[:11]
    out = []
    for mode, arm, z, _ in quartet(bg, reg, ref, pair.truth["packets_nam"][:11], 512):
        if mode == "native":
            continue
        x = prep(z.reshape(11, 32, 512).transpose(1, 0, 2), 512, False)
        x -= x.mean(-1, keepdims=True)
        for period, sl in [("center", slice(95, 106)), ("pre", slice(20, 60))]:
            scores = projection(x, lead, index, sl)
            out.append(
                {"anatomy": config["subject"], "mode": mode, "arm": arm, "period": period, **scores}
            )
    return out


def main():
    validate()
    c = core()
    rows = [r for i in range(20) for r in head(c, i)]
    for r in rows:
        path = RUN / (r["anatomy"] + ".json")
        if path.exists():
            target = read(path)["values"][r["mode"] + r["arm"] + "-diag"][
                "depth." + r["period"] + "_packet_selected"
            ]
            assert np.isclose(r["total"], target, rtol=1e-10, atol=1e-10)
    table(OUT / "projection.csv", rows)


if __name__ == "__main__":
    main()
