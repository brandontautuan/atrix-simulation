"""Matched human trial comparisons. No held-out data in pretraining or fit statistics."""

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from audit import COHORT, DATA, OUT, REPORT, ROOT, sha, write
from model import Decoder, fit, masked_diagnostic, noise_control, train_ssl
from scipy import signal

HERE = Path(__file__).resolve().parent
PLAN = json.loads((HERE / "plan.json").read_text())
SEEDS = PLAN["seeds"]
MAIN = PLAN["primary_arms"]
FULL = PLAN["full_budget_arms"]
CACHE = OUT / "fit"
INPUTS = OUT / "inputs"
TRIALS = pd.read_csv(REPORT / "trials.csv")
FOLDS = json.loads((REPORT / "folds.json").read_text())
SYN = np.load(INPUTS / "synthetic.npy")
DIAGNOSTIC = np.load(INPUTS / "diagnostic.npy")
HUMAN = {s: np.load(INPUTS / (s + ".npy")) for s in TRIALS.subject.unique()}
SURROGATE = noise_control(SYN[:480], 713)
LABELS = np.array([4, 6, 8])


def locked():
    files = [
        HERE / name
        for name in ["plan.json", "run.py", "model.py", "audit.py", "inputs.py", "requirements.txt"]
    ]
    files += [
        REPORT / name
        for name in [
            "folds.json",
            "trials.csv",
            "historical.json",
            "human_inputs.json",
            "synthetic_inputs.json",
        ]
    ]
    files += sorted(INPUTS.glob("*.npy"))
    return {
        "files": {str(p.relative_to(ROOT)): sha(p) for p in files},
        "decoder_encoder_sha256": sha(DATA / "results/round3/eegnet.py"),
        "simulator_source_sha256": {
            p.name: sha(p) for p in sorted((ROOT / "src/atrix").glob("*.py"))
        },
        "parameters": sum(p.numel() for p in Decoder(11).parameters()),
        "seeds": SEEDS,
    }


def subset(train, labels, fraction, seed):
    if fraction == 1:
        return train
    rng = np.random.default_rng(seed)
    return np.sort(
        np.concatenate(
            [
                rng.permutation(train[labels[train] == c])[
                    : max(1, int(fraction * (labels[train] == c).sum()))
                ]
                for c in np.unique(labels[train])
            ]
        )
    )


def prepare():
    assert len(TRIALS) == 2837 and len(FOLDS) == 138
    assert len(SYN) == 1920 and len(DIAGNOSTIC) == 64
    assert len(COHORT) == len(HUMAN) == 14
    for f in FOLDS:
        train, test = np.array(f["train"]), np.array(f["test"])
        assert not np.intersect1d(train, test).size
        assert len(train) + len(test) == len(HUMAN[f["subject"]])
        if f["split"] == "session":
            s = TRIALS[TRIALS.subject == f["subject"]].session.to_numpy()
            assert not set(s[train]) & set(s[test])
    cache = OUT / "ssl"
    cache.mkdir(parents=True, exist_ok=True)
    details = []
    for seed in SEEDS:
        for name, pool in [("S1", SYN[:480]), ("S1large", SYN), ("surrogate", SURROGATE)]:
            t = time.perf_counter()
            state, loss, head = train_ssl(seed, syn=pool)
            torch.save(state, cache / f"{name}-{seed}.pt")
            loss_hold, zero = masked_diagnostic(seed, state, head, pool, DIAGNOSTIC)
            details.append(
                {
                    "arm": name,
                    "seed": seed,
                    "loss": loss,
                    "seconds": time.perf_counter() - t,
                    "holdout_mse": loss_hold,
                    "zero_mse": zero,
                    "windows": len(pool),
                }
            )
    write(REPORT / "ssl.json", details)


def fold_info(f):
    s = f["subject"]
    table = TRIALS[TRIALS.subject == s].reset_index(drop=True)
    y = table.label.to_numpy()
    x = HUMAN[s]
    train, test = np.asarray(f["train"]), np.asarray(f["test"])
    return table, x, y, train, test


def pretrain(x, train, seed, arms):
    states = {"H0": None}
    losses = {}
    for arm in arms:
        if arm == "H0":
            continue
        if arm in ("S1", "S3", "S1large", "surrogate"):
            key = "S1" if arm == "S3" else arm
            states[arm] = torch.load(OUT / "ssl" / f"{key}-{seed}.pt", weights_only=True)
            continue
        args = {"real": x[train]}
        if arm == "S2":
            args["syn"] = SYN[:480]
        if arm == "Hhalf":
            args["half"] = True
        states[arm], losses[arm], _ = train_ssl(seed, **args)
    return states, losses


def binary(y, kind):
    if kind == "4v68":
        return np.ones(len(y), bool), (y != 4).astype(int)
    a, b = map(int, kind.split("v"))
    return np.isin(y, [a, b]), (y == b).astype(int)


def band(x, kind):
    if kind == "without_delta":
        sos = signal.butter(4, 4, fs=200, btype="highpass", output="sos")
    else:
        sos = signal.butter(4, 30, fs=200, output="sos")
    return signal.sosfiltfilt(sos, x, axis=-1).astype(np.float32)


def jobs(stage):
    for f in FOLDS:
        if f["split"] == "session" and f["subject"] not in ("sub-04", "sub-09"):
            continue
        if stage == "sensitivity" and f["split"] != "original":
            continue
        if stage == "primary" and f["split"] != "original":
            continue
        if stage == "session" and f["split"] != "session":
            continue
        for seed in SEEDS:
            yield (stage, f, seed)


def run_job(job):
    stage, f, seed = job
    s = f["subject"]
    path = CACHE / stage / f"{s}-{f['fold']}-{seed}.json"
    if path.exists():
        return
    start = time.perf_counter()
    table, x, y, tr, te = fold_info(f)
    curves = []
    records = []

    def score(task, arm, indices, tests, labels, state, frac=1.0, features=x):
        if len(np.unique(labels[indices])) != (
            3
            if task
            in ("primary", "session", "posterror", "shuffle", "without_delta", "without_high")
            else 2
        ):
            curves.append({"task": task, "arm": arm, "reason": "training class unavailable"})
            return
        t = time.perf_counter()
        probs, loss = fit(
            seed, features[indices], labels[indices], features[tests], state, arm == "S3"
        )
        curves.append(
            {
                "task": task,
                "arm": arm,
                "fraction": frac,
                "loss": loss,
                "seconds": time.perf_counter() - t,
                "n_train": len(indices),
                "n_test": len(tests),
                "train_indices": indices.tolist(),
            }
        )
        for idx, p in zip(tests, probs, strict=True):
            records.append(
                {
                    "subject": s,
                    "session": table.session.iloc[idx],
                    "trial": table.trial_id.iloc[idx],
                    "task": task,
                    "fold": f["fold"],
                    "seed": seed,
                    "arm": arm,
                    "fraction": frac,
                    "truth": int(labels[idx]),
                    "p0": float(p[0]),
                    "p1": float(p[1]),
                    "p2": float(p[2]) if len(p) == 3 else None,
                }
            )

    labels = np.searchsorted(LABELS, y)
    if stage == "sensitivity":
        keep = table.after_error.to_numpy() == 0
        a, b = tr[keep[tr]], te[keep[te]]
        states, losses = pretrain(x, a, seed, MAIN)
        curves.append({"task": "posterror", "ssl": losses, "ssl_train_indices": a.tolist()})
        for arm in MAIN:
            score("posterror", arm, a, b, labels, states[arm])
        states, losses = pretrain(x, tr, seed, MAIN)
        shuffled = labels.copy()
        rng = np.random.default_rng(42001)
        for ses in table.session.unique():
            ids = np.flatnonzero(table.session.to_numpy() == ses)
            shuffled[ids] = rng.permutation(labels[ids])
        for arm in MAIN:
            score("shuffle", arm, tr, te, shuffled, states[arm])
        for kind in ["4v68", "4v8", "6v8", "4v6"]:
            mask, binary_labels = binary(y, kind)
            for arm in MAIN:
                score(kind, arm, tr[mask[tr]], te[mask[te]], binary_labels, states[arm])
        for kind in ("without_delta", "without_high"):
            filtered = band(x, kind)
            for arm in ("H0", "S1"):
                score(kind, arm, tr, te, labels, states[arm], features=filtered)
    else:
        arms = FULL if stage == "primary" else MAIN
        states, losses = pretrain(x, tr, seed, arms)
        curves.append({"task": stage, "ssl": losses, "ssl_train_indices": tr.tolist()})
        for frac in [1.0, 0.25, 0.5] if stage == "primary" else [1.0]:
            indices = subset(tr, labels, frac, [42, int(s[4:]), f["fold"]])
            for arm in arms if frac == 1 else MAIN:
                score(stage, arm, indices, te, labels, states[arm], frac)
    write(path, {"rows": records, "curves": curves, "elapsed_seconds": time.perf_counter() - start})
    return path.name


def lopo(seed):
    # One common training pool, no adaptation on the held-out person.
    for s in HUMAN:
        path = CACHE / "lopo" / f"{s}-{seed}.json"
        if path.exists():
            continue
        held = TRIALS[TRIALS.subject == s]
        x = np.concatenate([HUMAN[k] for k in HUMAN if k != s])
        y = np.searchsorted(LABELS, TRIALS[TRIALS.subject != s].label.to_numpy())
        states, loss = pretrain(x, np.arange(len(x)), seed, MAIN)
        records = []
        curves = [{"task": "lopo", "ssl": loss, "training_subjects": [k for k in HUMAN if k != s]}]
        t = time.perf_counter()
        for arm in MAIN:
            probs, curve = fit(seed, x, y, HUMAN[s], states[arm])
            curves.append({"task": "lopo", "arm": arm, "loss": curve, "n_train": len(y)})
            for (_, row), p in zip(held.iterrows(), probs, strict=True):
                records.append(
                    {
                        "subject": s,
                        "session": row.session,
                        "trial": row.trial_id,
                        "task": "lopo",
                        "fold": 0,
                        "seed": seed,
                        "arm": arm,
                        "fraction": 1,
                        "truth": int(np.searchsorted(LABELS, row.label)),
                        "p0": float(p[0]),
                        "p1": float(p[1]),
                        "p2": float(p[2]),
                    }
                )
        write(path, {"rows": records, "curves": curves, "elapsed_seconds": time.perf_counter() - t})
        print("lopo", s, seed, flush=True)


if __name__ == "__main__":
    stage = sys.argv[1]
    lock = REPORT / "plan_lock.json"
    if stage == "lock":
        if lock.exists():
            raise FileExistsError(lock)
        write(lock, locked())
        print("Locked", sha(lock))
        sys.exit(0)
    assert json.loads(lock.read_text()) == locked()
    if stage == "prepare":
        prepare()
    elif stage == "lopo":
        with ProcessPoolExecutor(max_workers=3) as pool:
            list(pool.map(lopo, SEEDS))
    else:
        if stage not in ("primary", "session", "sensitivity"):
            raise ValueError(stage)
        tasks = list(jobs(stage))
        with ProcessPoolExecutor(max_workers=4) as pool:
            for k, result in enumerate(pool.map(run_job, tasks), 1):
                if k % 10 == 0 or k == len(tasks):
                    print(stage, k, len(tasks), flush=True)
