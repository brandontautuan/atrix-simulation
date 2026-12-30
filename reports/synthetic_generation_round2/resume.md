# Continuation

Use the locked Python 3.12 environment. From the repository root, set `OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg`. Run `uv run --locked python -B experiments/synthetic_generation_round2/resume_run.py --resume`. The index records stage outputs. Only verified atomic shards are accepted. See the last entry in run_index.jsonl and progress.md.
