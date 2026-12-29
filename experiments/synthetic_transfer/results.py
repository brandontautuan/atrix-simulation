"""Validate every trial, fold and draw before publishing participant-level comparisons."""

import gzip
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from audit import OUT, REPORT, ROOT, sha, write

PLAN = json.loads(Path(__file__).with_name("plan.json").read_text())
TRIALS = pd.read_csv(REPORT / "trials.csv")
FOLDS = json.loads((REPORT / "folds.json").read_text())
SEEDS = PLAN["seeds"]
MAIN = PLAN["primary_arms"]
ALL = PLAN["full_budget_arms"]
KEYS = ["task", "fraction", "arm", "seed"]
BINARY = {"4v68": ([4, 6, 8], 4), "4v8": ([4, 8], 4), "6v8": ([6, 8], 6), "4v6": ([4, 6], 4)}
PROBS = ["p0", "p1", "p2"]
SENS = ["posterror", "shuffle", *BINARY, "without_delta", "without_high"]


def expected(table, task):
    label = table.label.to_numpy()
    mask = np.ones(len(table), bool)
    if task in BINARY:
        subset, first = BINARY[task]
        mask = np.isin(label, subset)
        return mask, (label != first).astype(int)
    if task == "posterror":
        mask = table.after_error.to_numpy() == 0
    y = np.searchsorted([4, 6, 8], label)
    if task == "shuffle":
        rng = np.random.default_rng(42001)
        for session in table.session.unique():
            ids = np.flatnonzero(table.session.to_numpy() == session)
            y[ids] = rng.permutation(y[ids])
    return mask, y


def verify_lock():
    lock = json.loads((REPORT / "plan_lock.json").read_text())
    for name, digest in lock["files"].items():
        if sha(ROOT / name) != digest:
            raise ValueError(f"Changed locked input {name}")
    for name, digest in lock["simulator_source_sha256"].items():
        assert sha(ROOT / "src/atrix" / name) == digest
    manifest = json.loads((REPORT / "synthetic_inputs.json").read_text())
    assert manifest["labels"] is None
    diagnostic = [r["config"] for r in manifest["records"] if r["partition"] == "diagnostic"]
    training = [r["config"] for r in manifest["records"] if r["partition"] != "diagnostic"]
    for key in ["subject", "seed"]:
        assert {r[key] for r in training}.isdisjoint({r[key] for r in diagnostic})
    assert not TRIALS.duplicated(["subject", "trial_id"]).any()


def check_job(stage, path, payload, folds):
    rows = payload["rows"]
    curves = payload["curves"]
    subject = rows[0]["subject"]
    seed = rows[0]["seed"]
    fold = rows[0]["fold"]
    assert seed in SEEDS
    assert (
        path.stem == f"{subject}-{seed}"
        if stage == "lopo"
        else path.stem == f"{subject}-{fold}-{seed}"
    )
    table = TRIALS[TRIALS.subject == subject].reset_index(drop=True)
    if stage == "lopo":
        assert set(curves[0]["training_subjects"]) == set(TRIALS.subject) - {subject}
        test = np.arange(len(table))
        train = None
    else:
        split = "session" if stage == "session" else "original"
        f = folds[subject, split, fold]
        train, test = np.array(f["train"]), np.array(f["test"])
        assert not np.intersect1d(train, test).size
        if split == "session" or subject not in ("sub-04", "sub-09"):
            assert set(table.iloc[train].session).isdisjoint(table.iloc[test].session)
    actual = {}
    for row in rows:
        assert (row["subject"], row["seed"], row["fold"]) == (subject, seed, fold)
        actual.setdefault((row["task"], row["arm"], row["fraction"]), []).append(row)
    tasks = SENS if stage == "sensitivity" else [stage]
    groups = {}
    for task in tasks:
        arms = ALL if task == "primary" else MAIN
        if task in ("without_high", "without_delta"):
            arms = ["H0", "S1"]
        for frac in [0.25, 0.5, 1.0] if task == "primary" else [1.0]:
            for arm in arms if frac == 1 else MAIN:
                groups[task, arm, frac] = []
    for curve in curves:
        if "ssl" in curve:
            if train is not None:
                mask, _ = expected(table, curve["task"])
                assert curve["ssl_train_indices"] == train[mask[train]].tolist()
            continue
        if "reason" in curve:
            raise ValueError(f"Missing class {path} {curve}")
        key = curve["task"], curve["arm"], curve.get("fraction", 1.0)
        groups[key].append(curve)
    assert actual.keys() == groups.keys()
    chosen = {}
    for (task, arm, frac), values in groups.items():
        (curve,) = values
        mask, y = expected(table, task)
        ids = test[mask[test]]
        r = actual[task, arm, frac]
        assert [p["trial"] for p in r] == table.iloc[ids].trial_id.tolist()
        assert [p["truth"] for p in r] == y[ids].tolist()
        assert [p["session"] for p in r] == table.iloc[ids].session.tolist()
        if train is not None:
            selection = curve["train_indices"]
            assert set(selection).issubset(train[mask[train]])
            assert len(selection) == len(set(selection)) == curve["n_train"]
            assert len(ids) == curve["n_test"]
            assert chosen.setdefault((task, frac), selection) == selection
            if frac == 1:
                assert selection == train[mask[train]].tolist()
        else:
            assert curve["n_train"] == len(TRIALS) - len(table)
    if stage == "primary":
        assert set(chosen["primary", 0.25]) <= set(chosen["primary", 0.5]) <= set(train)
    return rows, [dict(subject=subject, fold=fold, seed=seed, stage=stage, **c) for c in curves]


def collect(stages):
    verify_lock()
    folds = {(f["subject"], f["split"], f["fold"]): f for f in FOLDS}
    count = {"primary": 216, "session": 12, "sensitivity": 216, "lopo": 42}
    curves, records = [], []
    times = {}
    for stage in stages:
        files = sorted((OUT / "fit" / stage).glob("*.json"))
        assert len(files) == count[stage], (stage, len(files))
        times[stage] = []
        for path in files:
            data = json.loads(path.read_text())
            rows, logs = check_job(stage, path, data, folds)
            curves.extend(logs)
            records.extend(rows)
            times[stage].append(data["elapsed_seconds"])
    df = pd.DataFrame(records)
    df["reused"] = False
    if "session" in stages:
        reuse = df.query('task=="primary" and fraction==1 and arm in @MAIN').copy()
        reuse = reuse[~reuse.subject.isin(["sub-04", "sub-09"])]
        reuse["task"] = "session"
        reuse["reused"] = True
        df = pd.concat([df, reuse], ignore_index=True)
    assert not df.duplicated(KEYS + ["subject", "trial"]).any()
    p = df[PROBS].fillna(0).to_numpy()
    assert np.all(np.isfinite(p)) and (p >= 0).all() and np.allclose(p.sum(1), 1)
    for key, frame in df.groupby(KEYS):
        mask, _ = expected(TRIALS, key[0])
        assert len(frame) == mask.sum()
        assert frame.subject.nunique() == 14
        assert frame.fold.nunique() >= 1
    print("Checked", len(df), "predictions", len(curves), "curves", flush=True)
    return df, curves, times


def score(frame):
    task = frame.task.iloc[0]
    k = 2 if task in BINARY else 3
    y = frame.truth.to_numpy()
    p = frame[PROBS[:k]].to_numpy()
    guess = p.argmax(1)
    cm = np.bincount(y * k + guess, minlength=k * k).reshape(k, k)
    tp = cm.diagonal()
    support = cm.sum(1)
    predicted = cm.sum(0)
    assert np.all(support > 0)
    recall = tp / support
    precision = tp / np.maximum(1, predicted)
    brier = np.mean(np.sum((p - np.eye(k)[y]) ** 2, axis=1))
    confidence = p.max(1)
    bins = np.minimum((confidence * 10).astype(int), 9)
    ece = sum(
        abs((confidence[bins == i] - (guess == y)[bins == i]).sum()) for i in range(10)
    ) / len(y)
    return {
        "n": len(y),
        "balanced_accuracy": recall.mean(),
        "macro_f1": np.mean(2 * tp / (support + predicted)),
        "recall_6": recall[1] if k == 3 else None,
        "precision_6": precision[1] if k == 3 else None,
        "predicted_6": int(predicted[1]) if k == 3 else None,
        "brier": brier,
        "ece10": ece,
        "log_loss": -np.log(p[np.arange(len(y)), y]).mean(),
        "cm": cm.tolist(),
    }


def interval(v):
    draws = np.random.default_rng(42).integers(len(v), size=(10000, len(v)))
    return np.quantile(np.asarray(v)[draws].mean(1), [0.025, 0.975]).tolist()


def metrics(df):
    ensemble = df.groupby(["task", "fraction", "arm", "subject", "trial", "truth"], as_index=False)[
        PROBS
    ].mean()
    ensemble["seed"] = 0
    both = pd.concat([df, ensemble], ignore_index=True)
    rows = []
    for key, group in both.groupby(KEYS + ["subject"]):
        rows.append(dict(zip(KEYS + ["subject"], key, strict=True), **score(group)))
    people = pd.DataFrame(rows)
    overall, paired = [], []
    for key, frame in people.groupby(KEYS):
        rd = dict(zip(KEYS, key, strict=True))
        for field in [
            "balanced_accuracy",
            "macro_f1",
            "recall_6",
            "precision_6",
            "brier",
            "ece10",
            "log_loss",
        ]:
            rd[field] = frame[field].mean()
        rd["cm"] = np.sum(frame.cm.tolist(), axis=0).tolist()
        rd["n"] = int(frame.n.sum())
        rd["lo"], rd["hi"] = interval(frame.balanced_accuracy.to_numpy())
        overall.append(rd)
    for key, frame in people.groupby(["task", "fraction", "seed"]):
        pivot = frame.pivot(index="subject", columns="arm", values="balanced_accuracy")
        for arm in pivot:
            for control in ["H0", "H1", "Hhalf"]:
                if arm == control or control not in pivot or (arm == "H0" and control == "H1"):
                    continue
                d = (pivot[arm] - pivot[control]).to_numpy()
                lo, hi = interval(d)
                paired.append(
                    {
                        "task": key[0],
                        "fraction": key[1],
                        "seed": key[2],
                        "arm": arm,
                        "control": control,
                        "gain": d.mean(),
                        "lo": lo,
                        "hi": hi,
                        "wins": int((d > 1e-12).sum()),
                        "ties": int((abs(d) <= 1e-12).sum()),
                        "losses": int((d < -1e-12).sum()),
                    }
                )
    return people, pd.DataFrame(overall), pd.DataFrame(paired)


def control_agreement(df):
    # Compare probability vectors on identical trials without conditioning on correctness.
    x = df.query('task=="primary" and fraction==1')
    prob = x.groupby(["subject", "trial", "arm"], as_index=False)[PROBS].mean()
    matrix = prob.pivot(index=["subject", "trial"], columns="arm", values=PROBS)
    rows = []
    for a, b in [("S1", "H0"), ("S1", "H1"), ("S1", "surrogate"), ("S1", "S1large"), ("S2", "H1")]:
        first = matrix.xs(a, axis=1, level=1).to_numpy()
        second = matrix.xs(b, axis=1, level=1).to_numpy()
        assert first.shape == second.shape == (2837, 3)
        rows.append(
            {
                "arm": a,
                "control": b,
                "agreement": float((first.argmax(1) == second.argmax(1)).mean()),
                "mean_absolute_probability_difference": float(np.abs(first - second).mean()),
            }
        )
    return rows


def export(stages, dest):
    start = time.perf_counter()
    df, curves, times = collect(stages)
    people, overall, paired = metrics(df)
    dest.mkdir(exist_ok=True, parents=True)
    if "session" in stages:
        session = df[df.task == "session"]
        ens = session.groupby(
            ["subject", "session", "trial", "truth", "arm", "task", "fraction"], as_index=False
        )[PROBS].mean()
        ens["seed"] = 0
        keys = ["subject", "session", "arm", "seed"]
        per_session = [
            dict(zip(keys, k, strict=True), **score(g))
            for k, g in pd.concat([session, ens]).groupby(keys)
        ]
        assert len(per_session) == 66 * 4 * 4
        pd.DataFrame(per_session).to_csv(dest / "per_session.csv", index=False)
    if "primary" in stages and "sensitivity" in stages and "session" in stages:
        adoption = {}
        for arm in ["S1", "S2"]:
            tests = {}
            for control in ["H0", "H1"]:
                for task in ["primary", "session", "posterror"]:
                    q = paired.query(
                        "seed==0 and fraction==1 and arm==@arm and control==@control and task==@task"
                    )
                    assert len(q) == 1
                    r = q.iloc[0]
                    ok = r.gain >= 0.02 and r.lo > 0 if task == "primary" else r.gain > 0
                    tests[f"{task}_{control}"] = bool(ok)
            adoption[arm] = {"tests": tests, "replication": all(tests.values())}
        write(dest / "adoption.json", adoption)
    if "primary" in stages:
        write(dest / "control_agreement.json", control_agreement(df))
        training = [i for i in curves if i["stage"] == "primary" and "loss" in i]
        series = []
        for arm in ALL:
            runs = [c["loss"] for c in training if c["arm"] == arm and c["fraction"] == 1]
            assert len(runs) == 216
            mean = np.mean(runs, axis=0)
            series.append({"arm": arm, **{f"epoch{i + 1}": y for i, y in enumerate(mean)}})
        pd.DataFrame(series).to_csv(dest / "mean_loss.csv", index=False)
    for name, table in [("per_participant", people), ("scores", overall), ("paired", paired)]:
        table.to_csv(dest / (name + ".csv"), index=False)
    df.to_csv(dest / "predictions.csv.gz", compression={"method": "gzip", "mtime": 0}, index=False)
    with (
        (dest / "learning_curves.jsonl.gz").open("wb") as f,
        gzip.GzipFile(fileobj=f, mode="wb", mtime=0) as archive,
    ):
        for row in curves:
            archive.write((json.dumps(row, allow_nan=False) + "\n").encode())
    write(
        dest / "execution.json",
        {
            "stages": {
                key: {"jobs": len(vals), "summed_worker_seconds": sum(vals)}
                for key, vals in times.items()
            },
            "n_predictions": len(df),
            "n_supervised_fits": sum("loss" in c for c in curves),
            "n_ssl_fits": 9 + sum(len(c.get("ssl", {})) for c in curves) + 216 * 3 * 2
            if "sensitivity" in stages
            else 9 + sum(len(c.get("ssl", {})) for c in curves),
            "n_curves": len(curves),
            "seed_0": "Ensemble mean probability",
            "summary_seconds": time.perf_counter() - start,
            "overlap": 0,
            "infeasible": 0,
            "bootstrap": {"n": 10000, "seed": 42, "unit": "participant", "interval": "percentile"},
            "test_pretraining_overlap": "No human test indices in training or SSL manifests. No synthetic labels.",
            "note": "Reused session scores for 12 identical historical holdouts. CPU only. Times are elapsed across workers, including contention.",
        },
    )
    return overall, paired


if __name__ == "__main__":
    import sys

    stages = ["primary", "session", "sensitivity", "lopo"]
    if len(sys.argv) > 1:
        export(sys.argv[1:], OUT / "partial")
    else:
        export(stages, REPORT)
