# Matched scalp transfer experiment

Use the original simulator checkout and a separate working-memory tree. The experiment reads existing data and historical outputs. It writes only under `runs/transfer` and `reports/round3_transfer`. The latter contains the report and the committed lock, which cannot be replaced by another invocation of `run.py lock`.

## Inputs

- Simulator base `41e23238cb2500853dfc04eab663ca3eea53ec7e`. The locked pilot is in `deb7cd9`. The initial source tree and recorded results remain available in Git.
- [ds004752 1.0.1](https://openneuro.org/datasets/ds004752/versions/1.0.1), CC0. Use the original work tree via `ATRIX_WM`. It must contain all the public scalp sessions and the previous project’s `results/train.py`, `results/tuning`, `results/round3`, `cache/tuning` and `cache/round3`. The original local tree had no Git metadata. The `train.py` blob matches [memory-load-decoding](https://github.com/brandontautuan/memory-load-decoding/tree/23308e5c1d905091be00f21a7f112abeb6062d34) at `23308e5c1d905091be00f21a7f112abeb6062d34` under MIT. That revision does not supply the local Round 3 scripts, predictions and caches. Obtain them from the original project for exact reproduction. The encoder hash and local lock hash are recorded. With only the saved transfer files, scores can be rederived from the prediction archive without retraining.
- [Koessler nm000513 1.0.1](https://nemar.org/dataset/nm000513?v=v1.0.1), CC BY 4.0. The original data attribution and transformations are listed in [validation](../../reports/validation/README.md). Keep the prior benchmark exports under `runs/round2/baseline` and `runs/round2/experiments`. The development analysis reads only the evaluation spike networks, which already informed Round 2.
- [Michigan nm000444 1.0.7](https://nemar.org/dataset/nm000444?v=v1.0.7), CC BY-NC-SA 4.0. The metadata screen never requests the waveform files. Keep these recordings and derivatives in a separate research-only workflow. Review data and model rights before any commercial use.

## Execution

Use Python 3.12.12 and the pinned [packages](requirements.txt). The recorded host has 10 CPU cores and 16 GiB memory. No GPU, frontend, or model-training service is needed. Run from the repository root in a clean checkout. If the Round 2 exports are absent, use the original simulator environment and [Round 2 commands](../../reports/round2/README.md) first. The experiment uses the exact saved arrays and verifies regenerated propagation waveforms.

```bash
export ATRIX_WM=/absolute/path/to/working-memory
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
python3.12 -m venv experiments/synthetic_transfer/.venv
source experiments/synthetic_transfer/.venv/bin/activate
python -m pip install -r experiments/synthetic_transfer/requirements.txt
cd experiments/synthetic_transfer
python -B audit.py
python -B inputs.py real
python -B inputs.py synthetic
python -B external_check.py
bash reproduce.sh
```

The original run used several simultaneous CPU pools. The sequential stage runner limits contention, restores saved jobs on restart, and checks the hashes before fitting. Use a fresh `runs/transfer` for independent reproductions. A truncated job must be regenerated before reporting. `run.py prepare` computes synthetic SSL checkpoints and the masked diagnostic only. The human arms use the fixed historical folds, with the two shuffled participants rerun under complete session holdout. `results.py` checks all trial keys, label values, training indices, session separation, and arm budgets. `plots.py` reads the aggregate tables. Leave `run.py lock` unused when the original lock exists.

## Files and units

- `trials.csv` uses subject and trial ID as a unique key. A fold index is local to one participant and split. The integer lists in `folds.json` index the participant’s rows in file order. The original model uses linked ears. The matched experiment uses a common average over F3, F4, C3, C4, O1, O2. Missing or repeated channels are rejected. There is no imputation or channel mask because all eligible sessions contain the fixed subset.
- `human_inputs.json` and `synthetic_inputs.json` record references, native rates, hashes, anatomy, source parameters and seeds. The experiment uses microvolts and two one-second windows, each cropped before filtering. No sample at or after 6 seconds enters the filter. SSL receives unlabeled one-second windows. The subject’s pair of windows stays together in supervised training.
- `predictions.csv.gz` contains raw per-seed probabilities. For three classes, indices 0, 1, 2 mean 4, 6, 8 letters. For a binary task, index 0 denotes the first group, index 1 the other. The `shuffle` task stores permuted truths. The `reused` flag denotes a session prediction identical to a primary one. Seed 0 in the score tables means average the three probability vectors before classification. All other seeds are explicit.
- `learning_curves.jsonl.gz` includes training indices and epoch losses, with shared synthetic SSL curves in `ssl.json`. `scores.csv`, `paired.csv`, `per_participant.csv` and `per_session.csv` use proportions. Confusion matrices are counts with truth on rows. The primary score weights participants equally. Confidence intervals resample participants rather than windows. The held-out-person task is separate and has no personalized calibration.
- `coupling.json` includes separate full and matched analyses. It records each human network, virtual anatomy, seed and scalp montage. The `human_matched_draws` arrays contain the 40 matched subsamples per patient, averaged across networks. To reproduce the historical estimator, take the median across patients for each draw before taking the median across draws. Patient-level values are within-patient medians across draws.
- `gate_lock.json` and `gate_result.json` record the candidate, pre-external criteria and status. No paired decoder is allowed to run on a failed gate.

The public deliverables contain derived metrics, trial keys and predictions. Raw human signals, checkpoints and local caches stay outside Git.
