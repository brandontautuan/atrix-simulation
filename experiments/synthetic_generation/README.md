# Synthetic generation, Phase 1

The [report](../../reports/synthetic_generation/README.md) contains the outcomes. This folder contains the isolated CPU generator and scorer. Worktree base `fff537c18dbbe5222164ddcca3e31b3650afe09c`. The [plan](plan.json) and [fixed inputs](../../reports/synthetic_generation/inputs.json) were committed as `3d4f60a` before any candidate measurements. The reviewed simulator source is identical to the public reference for the relevant modules.

## Replay

Use a fresh local worktree at the final commit. The existing worktree already contains completed results. Preserve its local run directory. Run from the repository root.

```bash
uv sync --locked --python 3.12
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
uv run pytest -q tests
uv run pytest -q experiments/synthetic_generation
uv run ruff check src tests experiments/synthetic_generation
uv run atrix inspect examples/paired
uv run python -B experiments/synthetic_generation/smoke.py
uv run python -B experiments/synthetic_generation/physiology.py
uv run python -B experiments/synthetic_generation/frequency.py
uv run python -B experiments/synthetic_generation/generator.py
uv run python -B experiments/synthetic_generation/score.py
uv run python -B experiments/synthetic_generation/illustrate.py
uv run python -B experiments/synthetic_generation/summary.py
```

The historical assay reads verified synthetic bundles from the sibling `atrix-simulation/runs/round2` if present. Otherwise it regenerates the controls from pinned settings. The assay checks synthetic statistics against saved values at absolute tolerance 1e-7. The current checkout used the bundles. The script uses the historical numerical helpers with a local audit stub that denies historical writes. It never calls the historical human reader or gate runner. The generator needs its selection result and refuses to replace an existing pilot folder.

The precommitted split ledger and input hashes are already present. The freeze script was executed once before scoring. The environment is specified by `uv.lock`. The measured machine was an Apple M2 Pro, 10 cores and 16 GiB RAM. CPU only, single-thread environment. The recorded runtime includes diagnostic controls and separate I/O. Replay timings and platform-specific floating point values may vary.

## Data contract

The ignored `runs/synthetic_generation/phase1-r2.1/pilot` contains each parent's JSON and NPZ. Each parent owns eight 4 s blocks from a 32 s recording. `block` indexes the physical interval. `slot` links the matched target and sham schedule. `event_id` is null in sham blocks. `start_sample`, `peak_sample` and `support_samples` use the parent 500 Hz clock. Recruitment peak and support fields are local to the block. `A.peak_s` and `C.peak_s` are actual processed peaks relative to the 400-sample crop. Event-only components are stored before and after processing. `latent_i` contains source activity at 500 Hz for the 4 s block. `source_nam` and `packets_nam` are continuous across the parent. `depth_bg_i` and `depth_event_i` are 200 Hz average-referenced contact arrays. Only C has genuinely paired projections. The legacy assay uses separate bipolar channels.

For each integer block index i, `background_i` is common to both arms. The baseline, packet, sensor noise, slow oscillation, non-target sharp and artifact components sum to it. `A_i` and `C_i` are the corresponding mixtures. Arrays use channel by time. The channels are the committed VEPISET names with freshly projected Fp1/Fp2 locations. No units or calibration are inferred from patient waveforms.

The geometry uses a four-shell sphere, homogeneous local depth approximation, straight shafts and bounded source placement. It does not model gyral anatomy or clinical electrode targeting. The regional family uses the original pulse parameter ranges but its block clock and virtual anatomy differ from the historical assay. The 2 s corpus has separate four-second padded filtering to prevent event bleed across blocks. This differs from filtering a full continuous acquisition. Synthetic sleep is a proxy with extra slow power and stronger background. Artifact mechanisms use the existing toy blink, muscle and movement projections, plus a separate non-target sharp component. Artifact type, severity, state, sham time and crop are matched exactly across labels. These dependencies are recorded in the manifest.

A/B use a smooth geodesic sensor pattern, not source localization. The analytic gain is calibrated to the corresponding processed C event peak. Physical event output is never scaled to match a human statistic. A mock background can be added only to an event-only component with the same metadata. The composition API has no file reader. It rejects external origins, mismatched clocks, channel order, units, reference, sample rate, shape, nonfinite values and unknown objects.

## Method references

The reduced background pilot uses Jansen–Rit-style three-population dynamics with synaptic gains 3.25 and 22 mV, inverse time constants 100 and 50 per second, connectivity 135 with fractions 1, 0.8, 0.25 and 0.25, and sigmoid maximum 5 per second, midpoint 6 mV and slope 0.56 per mV. A piecewise constant input is shared across integration step sizes. The arbitrary conversion of centered pyramidal potential to moments is 10 nA·m/mV before forward projection. The pilot uses no inverse modeling or fitted parameters. [Jansen and Rit](https://doi.org/10.1007/BF00199471) · [NeuroDyn-EEG](https://arxiv.org/pdf/2609.36773)

Independent and common Fourier phase surrogates follow the distinction in [Promises & Perils](https://arxiv.org/pdf/2611.37346). DC and Nyquist remain fixed. Spectra and cross-spectra are checked on padded inputs before filtering and cropping. Reference coverage uses fixed descriptors and no embedding trained from recordings. The guarded mock interface is motivated by [source imaging simulations](https://pubmed.ncbi.nlm.nih.gov/38994740/). The optional frequency control draws on [Grieger et al.](https://www.mdpi.com/1999-4893/18/9/580). None of these studies supplies acceptance thresholds for this corpus.
