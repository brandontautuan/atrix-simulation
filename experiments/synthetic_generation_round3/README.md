# Round 3 synthetic pairing investigation

The [results](../../reports/synthetic_generation_round3/README.md) describe the two distinct assays. The [analysis plan](plan.json) was locked at 826e8c6. The [single intervention](candidate_plan.json) was frozen at 4ec4ef6 after the development comparison at 62a4125.

## Reproduce locally

Use a fresh sibling worktree of `atrix-simulation-generation-r2` at this completed revision. The read-only source is the sibling's `runs/synthetic_generation_round2/sg2.1/export` directory. It contains the manifest, 400 JSON shards and their checksum markers, and V000-P03. No human files are necessary. Keep the saved results in the original worktree. In the disposable worktree only, move the existing Round 3 output directory aside and restore just the two locks before running.

```bash
uv sync --locked --offline --python 3.12
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
out=reports/synthetic_generation_round3
mv "$out" "$out.saved"
mkdir "$out"
cp "$out.saved"/{input_lock,candidate_lock}.json "$out"/
sg3() { uv run --locked python -B "experiments/synthetic_generation_round3/$1.py"; }
sg3 verify
sg3 legacy
sg3 cohort
sg3 candidate
sg3 power_audit
sg3 summarize
sg3 manifest
uv run pytest -q tests experiments/synthetic_generation experiments/synthetic_generation_round2 experiments/synthetic_generation_round3
uv run ruff check src tests experiments/synthetic_generation experiments/synthetic_generation_round2 experiments/synthetic_generation_round3
```

Run from the repository root in Bash or zsh. `verify` checks all metadata and opens only development examples. `cohort` uses two bounded workers and resumes one anatomy at a time from `runs/synthetic_generation_round3/sg3.1/checkpoint`. Use checkpoints only with the original inputs and implementation. `candidate` requires byte-identical legacy results and refuses to replace a completed confirmation. A different numerical platform can fail the byte check. In that case preserve the old results and identify the discrepancy before proceeding. Timings and plots may vary.

The precommitted input lock records Python, numerical package versions and SHA-256 hashes. The candidate lock includes the legacy results, numerical code and new seed list. The one-time `freeze.py` is provenance for the initial lock. Neither freeze nor historical report writers are needed for a replay. The experiment imports only the synthetic helpers from the previous workflows, with their report writer disabled. It does not access human arrays, individual human summaries or classifier results.

## Reading the results

`legacy_runs.csv` has 300 rows, one per anatomy, seed, montage and condition. `legacy_anatomies.csv` averages over seeds and montages. `legacy.json` includes reproduced controls, aggregate comparisons and diagnostic perturbations. `cohort.json` and `cohort_anatomies.csv` cover the separate randomized corpus with a common A/C schedule. `confirmation.json` records all fresh geometry and seed identifiers, rejected draws, the prespecified decision and the scalar and joint checks. `scorecard.csv` includes both historical and fresh checks. Empty fields denote inapplicable or unavailable quantities. Unknown joint checks are never credited.

`power_audit.py` describes changes in log mean power across trials. This auxiliary statistic differs from the historical median of trial log ratios. `summarize.py` generates the scorecard, montage breakdown and figures only from saved results. No signal arrays belong in version control.
