# Round 2 synthetic data tools

This is a data-only extension of the fixed Phase 1 A/C generator. [Plan](plan.json) · [Results](../../reports/synthetic_generation_round2/README.md) · [Input lock](../../reports/synthetic_generation_round2/input_lock.json) · [Card](../../reports/synthetic_generation_round2/dataset_card.md).

## Local environment

Run these commands from the repository root with Python 3.12 and the committed uv lock. The example uses a shell function to keep paths short.

```bash
uv sync --locked --python 3.12
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
sg() { uv run --locked python -B "experiments/synthetic_generation_round2/$1.py" "${@:2}"; }
uv run pytest -q tests experiments/synthetic_generation experiments/synthetic_generation_round2
uv run ruff check src tests experiments/synthetic_generation experiments/synthetic_generation_round2
sg dataset validate-config --config experiments/synthetic_generation_round2/plan.json
```

In zsh or Bash the function runs a script by stem. For example, `sg dataset inspect-example --anatomy-id 0 --parent-id 3` reads and verifies the exact parent listed in the local manifest. Use `uv run --locked python -B experiments/synthetic_generation_round2/dataset.py --help` without a function.

## Replay and access

The active local data directory is `runs/synthetic_generation_round2/sg2.1`. Each of its `corpus/Vddd.json` files contains ordered parent records. The companion SHA-256 marker is written only after verification. The full run uses one shared A/C schedule and creates both arms. For a specific arm, pass the requested name to the inspection or export step.

```bash
sg dataset inspect-example --anatomy-id 0 --parent-id 3 --arm C
sg dataset export --anatomy-id 0 --parent-id 3 --arm C --format npz
sg dataset export --anatomy-id 0 --parent-id 3 --arm A --format npy
sg dataset benchmark-io
sg dataset audit --manifest runs/synthetic_generation_round2/sg2.1/manifest.json
```

The local export includes sensor components, padded native background and event arrays, crop metadata and, for C, processed depth components. For direct access to latent and orientation information, import `corpus.replay` and read `result["bank"]` for per-slot source activities and `result["data"]["BG2"]["latent"]` for the continuous background. Only event IDs in positive blocks represent target injections. The bank also retains the hypothetical sham schedule to verify class neutrality.

A fresh checkout has the compact reports and no generated waveform archives. It can materialize a single parent directly from the locked settings or rebuild the entire virtual corpus. Do not run concurrent writers for the same folder.

```bash
sg dataset generate --background BG2 --split development --anatomy-id 0 --parent-id 3 --arm C --run-id sg2.1
sg dataset generate --background BG2 --split all --run-id sg2.1 --resume
```

The full generation command performs the same deterministic data synthesis, writes compact metadata, checks the hashes, and reuses only completed anatomy shards. For a separate split, use `--split development`, `--split validation` or `--split test` and then `--split all --resume` to finalize the common manifest. The optional `--format manifest` export packages compact shards and markers without materializing EEG. The allowed local manifest locations are explicitly restricted. The production package uses the corrected orientation representation, while the reported frozen candidate measurements were evaluated before that numerical reproducibility fix. The configuration, event RNG, selected family and clinical boundaries remain fixed.

## Study execution

The precommitted plan and split ledger already exist. The scripts below describe the original order for a new isolated run with a clean report directory. The locked candidate summaries are intentionally write-once. On this checkout use the resume command for interrupted work, and inspect the last [checkpoint](../../reports/synthetic_generation_round2/run_index.jsonl) first.

```bash
sg mass_grid
sg paired
sg compare
sg frequency_control
sg stress
sg confirmation
# Commit the validation selection before the final virtual test.
uv run --locked python -B -c 'import sys; sys.path.insert(0,"experiments/synthetic_generation_round2"); import confirmation; confirmation.final()'
sg storage
sg corpus
sg dataset audit
sg lineage
sg reporting
sg plots
```

The main study has a separate new branch. The legacy scripts were used as numerical specifications and read-only helpers. The previous transfer and classifier reports were left intact. No new human data, fitting, classifier or model weights enter these commands.
