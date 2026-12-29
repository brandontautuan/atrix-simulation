"""Fixed-protocol validation on independent human cohorts."""

from copy import deepcopy

import numpy as np
import yaml

from . import nemar
from .acquire import fetch_run
from .export import export
from .simulate import configs, simulate


def protocol(path):
    plan = yaml.safe_load(path.read_text())
    groups = list(plan["koessler"].values())
    if sorted(patient for group in groups for patient in group) != [
        f"{i:02d}" for i in range(1, 8)
    ]:
        raise ValueError("Each Koessler patient must belong to exactly one partition")
    if set(plan["openneuro"]) & {"01", "02", "03", "07", "12"}:
        raise ValueError("Previously inspected OpenNeuro patient")
    if len(set(plan["seeds"])) != len(plan["seeds"]) or len(plan["seeds"]) < 2:
        raise ValueError("Need distinct seed groups")
    return plan


def study_configs(plan, path, seed, spikes):
    for i, base in enumerate(configs(path.parent / plan["base"])):
        c = deepcopy(base)
        c.update(
            seed=seed + i,
            seconds=plan["seconds"],
            source_hz=512,
            eeg_hz=512,
            seeg_hz=512,
            artifacts=[],
            events=[],
        )
        c["head"]["scalp"] = plan["scalp"]
        if spikes:
            event = plan["spike"]
            c["events"] = [
                dict(event, kind="spike", onset=t + 0.5 - 0.2 * event["duration"])
                for t in range(c["seconds"])
            ]
        yield c


def synthetic(plan, path, seed, spikes):
    for c in study_configs(plan, path, seed, spikes):
        yield simulate(c)


def generate(plan, path, output):
    for seed in plan["seeds"]:
        for mode in ("spikes", "background"):
            export(synthetic(plan, path, seed, mode == "spikes"), output / mode / str(seed))
    # Repeat the first configuration exactly and compare every numeric array.
    a = next(synthetic(plan, path, plan["seeds"][0], True))
    b = next(synthetic(plan, path, plan["seeds"][0], True))
    for x, y in [
        (a.eeg.data, b.eeg.data),
        (a.seeg.data, b.seeg.data),
        *((x, b.truth[k]) for k, x in a.truth.items()),
    ]:
        np.testing.assert_array_equal(x, y)
    if a.events != b.events:
        raise ValueError("Event reproducibility check failed")
    print("Same-seed repeat passed")


def run(stage, path, data, output):
    plan = protocol(path)
    if stage == "fetch":
        nemar.koessler(data, True)
        nemar.koessler(data)
        nemar.penn(data, "nm000454", 14)
        nemar.penn(data, "nm000438", 8)
        for subject in plan["openneuro"]:
            fetch_run(data / "ds004752", subject, "01")
    elif stage == "simulate":
        generate(plan, path, output)
    else:
        from .study_report import evaluate

        evaluate(plan, path, data, output)
