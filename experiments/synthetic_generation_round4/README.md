# Round 4 synthetic diagnostics

See the [results](../../reports/synthetic_generation_round4/README.md) and [plan](plan.json). Use a clean sibling worktree of the existing Round 2 worktree. The only local waveform inputs are the synthetic development shards and examples under `../atrix-simulation-generation-r2/runs/synthetic_generation_round2/sg2.1/export`. The Round 3 report and code files are checked by SHA-256. No human dataset, training or downloaded dependencies are required.

## Replay from the repository root

```bash
uv sync --offline --locked --python 3.12
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
sg4() { uv run --locked python -B "experiments/synthetic_generation_round4/$1.py"; }
sg4 audit4
sg4 analysis/replay
sg4 corpus4
sg4 analysis/permutations
sg4 analysis/clock11
sg4 analysis/clusters
sg4 analysis/projection
sg4 analysis/collect
sg4 analysis/figures
sg4 analysis/summary
sg4 analysis/release
uv run pytest -q tests experiments/synthetic_generation experiments/synthetic_generation_round2 experiments/synthetic_generation_round3 experiments/synthetic_generation_round4
uv run ruff check src tests experiments/synthetic_generation experiments/synthetic_generation_round2 experiments/synthetic_generation_round3 experiments/synthetic_generation_round4
```

Use the committed locks and a fresh checkout for a full replay. To resume, keep the existing `runs/synthetic_generation_round4/sg4.1` directory. The runners skip completed heads with matching lock digests and save numerical summaries rather than EEG. Use one writer per stage. `analysis/replay.py` executes the locked head runner and skips the superseded aggregation in `matched4.py`. The latter resets the seed for the auxiliary 713 draws at each checkpoint. The corrected permutation runner restores the original continuous stream and checks the archived endpoints. `clock11.py` covers the supplemental fixed-waveform row absent from the first correction. `collect.py` uses only the corrected permutation results. The prior cohort replay and the cluster extension are separate.

The frozen primary plan is commit `4f6d400`. The permutation correction, cluster extension and missing fixed-waveform row are documented by `db1f87d`, `db776f3` and `cf98a64`. The record of failures and changes is in the report. Replayed wall times and image bytes may differ. Never run the R3 report writers inside this worktree.

## Output conventions

`matched_anatomies.csv` records one row per head, control mode and arm. `on` includes the target and `off` uses the identical background without injection. `sham` uses an independently scheduled negative block with the same slot metadata. The latter exists only in the randomized corpus. The `net` contrast is calculated within anatomy before bootstrapping. `depth` denotes the diagnostic sensor rescaling of the energy arms. It has no gate result. All other modes retain the inherited gate. The compact per-anatomy paired tables hold the principal measures. Every other outcome can be reconstructed from the wide tables using the contrast coefficients in `analysis/collect.py`.
