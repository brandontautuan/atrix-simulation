"""Read-only reproduction of the historical working-memory folds and scores."""

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("ATRIX_WM", Path.home() / "Documents/test"))
OUT = ROOT / "runs/transfer"
REPORT = ROOT / "reports/round3_transfer"
COHORT = [f"{s:02}" for s in range(1, 16) if s != 10]
HEAD = "41e23238cb2500853dfc04eab663ca3eea53ec7e"
DECODER = "23308e5c1d905091be00f21a7f112abeb6062d34"
SCALP = ["F3", "F4", "C3", "C4", "O1", "O2"]


def sha(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")


def historical():
    sys.path.insert(0, str(DATA / "results/round3"))
    import round3 as r

    r.check_lock()
    pred = pd.read_csv(DATA / "results/tuning/predictions.csv")
    pred = pred[(pred.split == "original") & (pred.posterror_removed == 0)]
    trials = pd.read_csv(DATA / "results/tuning/trials.csv")
    rows, folds = [], []
    for s in COHORT:
        person = "sub-" + s
        d = r.person(s)
        valid = trials[(trials.subject == person) & (trials.status == "used")]
        ids = (valid.session + "_" + valid.nTrial.astype(str)).tolist()
        assert ids == d["ids"].tolist() and np.array_equal(valid.set_size, d["y"])
        assert np.array_equal(valid.after_error, d["after_error"])
        x = d["power"].reshape(len(ids), -1)
        y = d["y"]
        original = pred[pred.subject == person]
        assert ids == (original.session + "_" + original.nTrial.astype(str)).tolist()
        out = np.zeros_like(y)
        for split in ("original", "session"):
            p = r.problem(s, split)
            for i, (train, test) in enumerate(p["folds"]):
                assert set(train).isdisjoint(test)
                assert (valid["fold_" + split].to_numpy()[test] == i).all()
                if split == "session":
                    assert set(d["g"][train]).isdisjoint(d["g"][test])
                if split == "original":
                    estimator, _ = r.T.base.fit_fold(
                        x[train], y[train], d["g"][train], p["scheme"], i
                    )
                    out[test] = estimator.predict(x[test])
                folds.append(
                    {
                        "subject": person,
                        "split": split,
                        "fold": i,
                        "train": train.tolist(),
                        "test": test.tolist(),
                    }
                )
        assert np.array_equal(out, original.base.to_numpy())
        rows.extend(
            {
                "subject": person,
                "trial_id": key,
                "session": key.split("_")[0],
                "nTrial": int(key.split("_")[1]),
                "label": int(y[i]),
                "after_error": int(d["after_error"][i]),
                "original_prediction": int(out[i]),
            }
            for i, key in enumerate(ids)
        )
        print(person, len(ids), "matched", flush=True)
    assert len(rows) == 2837
    assert sum(f["split"] == "original" for f in folds) == 72
    assert sum(f["split"] == "session" for f in folds) == 66
    REPORT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(REPORT / "trials.csv", index=False, lineterminator="\n")
    write(REPORT / "folds.json", folds)
    scores = {}
    for name in ["spatial", "eegnet", "checks", "ordinal"]:
        table = pd.read_csv(DATA / f"results/round3/predictions_{name}.csv")
        subset = table[
            (table.subject != "sub-10") & (table.split == "original") & (table.trials == "none")
        ].copy()
        subset["ok"] = subset.predicted == subset.set_size
        scores.update(
            subset.groupby(["model", "subject", "set_size"])
            .ok.mean()
            .groupby(level=0)
            .mean()
            .to_dict()
        )
    write(
        REPORT / "historical.json",
        {
            "matched_predictions": len(rows),
            "folds": 72,
            "session_folds": 66,
            "saved_model_balanced_accuracy": scores,
            "decoder_commit_for_train_py": DECODER,
            "train_git_blob": "bb2d863c80d05d3d47ec79d60872d81abf71b82c",
            "local_round3_lock_sha256": sha(DATA / "results/round3/plan_lock.json"),
            "simulator_commit": HEAD,
        },
    )
    print(scores)


if __name__ == "__main__":
    historical()
