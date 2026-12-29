"""Record the separate decoder's local revision and historical controls without copying raw signals."""

import json
import platform
from collections import Counter

import pandas as pd
from audit import DATA, DECODER, HEAD, REPORT, ROOT, sha, write


def collect():
    history = DATA / "results/round3"
    plan = json.loads((history / "plan_lock.json").read_text())
    hashes = {name: sha(history / name) for name in plan["sha256"]}
    assert hashes == plan["sha256"]
    trials = pd.read_csv(DATA / "results/tuning/trials.csv")
    trials = trials[trials.subject != "sub-10"]
    eye = pd.read_csv(history / "eye_followup.csv")
    historical = json.loads((REPORT / "historical.json").read_text())
    record = {
        "simulator_commit": HEAD,
        "simulator_license": "No repository-wide license file at the base revision",
        "decoder_local_git": "Local working tree without .git. No commit attribution for the local Round 3 files.",
        "decoder_train_commit": DECODER,
        "decoder_train_git_blob": historical["train_git_blob"],
        "decoder_train_license": "MIT at the matched upstream revision. Local Round 3 scripts have no separate license declaration.",
        "decoder_local_round3_hashes": hashes,
        "decoder_local_cache_hashes": plan["inputs"],
        "decoder_saved_score_hashes": {
            name: sha(history / name)
            for name in [
                "predictions_spatial.csv",
                "predictions_eegnet.csv",
                "predictions_checks.csv",
                "predictions_ordinal.csv",
                "eye_followup.csv",
            ]
        },
        "eligibility": dict(Counter(trials.status)),
        "python": platform.python_version(),
        "os": platform.system(),
        "machine": platform.machine(),
        "packages": sha(ROOT / "experiments/synthetic_transfer/requirements.txt"),
        "simulator_validation": json.loads(
            (ROOT / "reports/validation/inventory.json").read_text()
        )["nm000513"],
        "cohort_usage": {
            "simulator_background": ["04", "05", "06", "08", "09"],
            "prior_simulator_inspection": ["01", "02", "03", "07", "12"],
            "decoder_development": "All eligible participants including the LOPO subjects. sub-10 excluded from this experiment.",
        },
        "prior_artifact_checks": eye[
            ["model", "compared_with", "model_mean", "reference_mean", "difference", "low", "high"]
        ].to_dict("records"),
        "source_licensing": {
            "ds004752/v1.0.1": "CC0",
            "nm000513/v1.0.1": "CC BY 4.0",
            "nm000444/v1.0.7": "CC BY-NC-SA 4.0 metadata screen only",
            "nm000456/v1.0.1": "CC BY-NC-SA 4.0 potential alternative, not used",
        },
    }
    write(REPORT / "provenance.json", record)


if __name__ == "__main__":
    collect()
