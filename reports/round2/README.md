# Round 2 · Source geometry and neural recruitment

**Recommendation.** Use [variable propagation](propagation.json) as the next experimental baseline for scalp-to-depth inference. It gave the closest overall scalp–SEEG correlation and retained more of the depth peak than the spatial variants. Use [folded patches](folded_patch.json) as a separate weak-scalp-response condition. Defer synthetic decoder pretraining until an independent cohort confirms that the simulator preserves enough trial-specific coupling.

The largest unresolved difference is visible after shifting the depth epochs by one trial. Human correlations fell by 0.055. The recommended simulation fell by only 0.017. Matching the overall correlation can conceal a substantially weaker relationship between the scalp and depth signals on the same trial.

[All metrics and distances](comparison.csv) · [Signal profiles](profiles.png) · [Paired configuration definitions](../../configs/round2.yaml) · [Local signal bundle hashes](bundles.json)

## Reproduction and study design

The original [validation report](../validation/README.md) remains intact. A fresh run reproduced all 30 synthetic and 35 human bundle manifests and every numerical JSON report. The [baseline audit](baseline.json) records the source commit and matching hashes. The same five virtual anatomies, three random seeds per anatomy, 32 epochs per spike recording, 512 Hz source clock, electrodes, acquisition clocks and patient partitions were used for all arms.

The main comparison uses 1,037 Koessler spike epochs from four patients. Two networks for patient 3 are averaged within patient. The prior results informed this round, so these patients are development evidence. The two original reference patients supplied only the whole-record gain control. Patient 7 remains separate. No model training occurred.

The unchanged [benchmark implementation](../../src/atrix/study_metrics.py) applies the same bandpass, 200 Hz resampling, per-epoch centering, scalp montage matching, adjacent depth bipolar differences, t0 alignment and patient weighting. Each arm reuses the verified human results from the exact baseline rerun. For arms that change only spike activity, the background recordings are identical to baseline and their comparison is carried forward. The three background datasets were separately reevaluated whenever the background, sensor model or gain changed.

## Spike-centered results

Patient medians. Scalp response is the power contrast at t0 versus the pre-event interval. Depth peak is the largest absolute bipolar voltage at t0. The shifted-epoch difference measures the portion of correlation lost when the trial pairing is broken.

| Experiment | Mean absolute scalp–depth r | Scalp response (dB) | Depth peak (µV) | Width (ms) | Repeatability (dB) | Shifted-epoch difference |
|---|---:|---:|---:|---:|---:|---:|
| Human | 0.074 | 0.49 | 1,005 | 23.75 | −2.60 | 0.055 |
| Baseline | 0.156 | 6.70 | 236 | 45.00 | 8.22 | 0.010 |
| Location | 0.084 | 6.66 | 157 | 45.00 | 1.65 | 0.011 |
| Orientation | 0.097 | 5.81 | 197 | 42.50 | 5.15 | 0.022 |
| Location + orientation | 0.065 | 5.81 | 158 | 45.00 | 1.46 | 0.017 |
| **Variable propagation** | **0.080** | **3.30** | **228** | **36.67** | **3.38** | **0.017** |
| Spatial + propagation | 0.055 | 4.03 | 130 | 39.17 | −2.48 | 0.017 |
| Background + sensor color | 0.135 | 4.82 | 237 | 44.17 | 9.23 | 0.007 |
| Spatial + propagation + background | 0.050 | 2.69 | 131 | 39.17 | −1.91 | 0.010 |
| Parallel patches | 0.062 | 6.42 | 216 | 35.83 | 0.47 | 0.011 |
| Folded patches | 0.048 | 0.10 | 134 | 38.33 | −3.09 | 0.011 |
| Folded recruitment, fixed locations | 0.047 | 0.23 | 216 | 36.67 | 1.99 | 0.011 |
| Mixed patches | 0.048 | 1.61 | 126 | 38.33 | −2.72 | 0.011 |
| Whole-record gain control | 0.156 | 6.70 | 407 | 45.00 | 8.22 | 0.010 |
| Half-amplitude control | 0.092 | 2.58 | 121 | 45.00 | 2.56 | 0.016 |

![All arms against the human medians](metrics.png)

The [comparison CSV](comparison.csv) contains 1,677 comparisons for all 13 arms, including unsuccessful ones. It reports the human median, original and new synthetic medians, original and new one-dimensional Wasserstein distances, percent reduction in distance and median real-to-real difference. The percent reduction is relative to the original distance. A negative entry means the gap widened. Each experiment's JSON contains patient profiles, seed summaries and native clean-to-error energy ratios for the conditions that changed.

### What improved

- **Propagation** reduced the correlation distribution distance from 0.0772 to 0.0108 (86%). The scalp response distance fell 56% and duration distance fell 39%. The peak voltage distance grew about 1%. The mean within-anatomy SD across seeds was 0.0097 for correlation and 0.64 dB for scalp response. The five anatomy-level correlations ranged from 0.076 to 0.102. A single median can hide substantial between-subject differences.
- **Location** brought correlation close to the human median without diminishing the scalp response. **Orientation** improved the shifted-epoch difference more than the other single-factor experiments, but the result was still only 0.022. Combining both spatial changes with propagation improved waveform variability while overshooting the correlation target.
- **Opposing cortical normals** reduced scalp response without lowering the primary event moment or increasing sensor noise. The otherwise matched parallel-normal condition produced 6.42 dB versus 0.10 dB for opposing normals. The mixed condition yielded 1.61 dB and −2.72 dB repeatability. Its response distance fell 87% and repeatability distance fell 91%. Its overall correlation was too low.
- **Whole-record scaling** multiplied the scalp and depth voltages by 1.333 and 1.722 respectively. This improved absolute covariance and amplitude but left correlation, waveform duration, repeatability and scalp contrast unchanged. Halving only the source event amplitude from 180 to 90 nA m lowered correlation and contrast, but also halved the depth peak. Neither control reproduces the joint human pattern.

### What remains different

The human estimate after matching 14 depth channels and 32 epochs was 0.079 for correlation and 333 µV for the peak. This makes the 228 µV propagation estimate more plausible than comparison with the full 1,005 µV peak alone. The human matched width was 55.6 ms, so the apparent improvement in duration against the full montage is sensitive to channel selection. The original [count sensitivity analysis](../validation/sensitivity.json) is retained.

Depth spatial correlation fell from 0.209 to 0.188 with propagation and 0.128 with folded patches, compared with 0.104 in humans. The absolute depth covariance remained low, at 147 µV² with propagation versus 656 µV² in humans. Scalp covariance was 5.60 µV² versus 21.75 µV². The depth theta fraction barely changed from 0.483 to 0.469 with propagation and remained above the human 0.297. Delta power fell from 0.262 to 0.221, further from the human 0.437. The simulated scalp-to-depth amplitude ratio at t0 was 0.034 with propagation versus 0.007 in the full human montage and 0.027 after count matching.

The fitted gain improved some voltage metrics, but this control cannot address trial specificity. The next physical changes should improve spatial coverage, model the depth lead field with tissue boundaries and introduce independent regional activity with realistic trial-to-trial recruitment. Use separate recordings for tuning and reserve the external cohort before deciding which settings to keep.

## Background recordings

The background arm uses a spectral exponent of 1.8 instead of 1.5, a distributed RMS moment of 34 instead of 22 nA m, a 1.15 multiplier on local source RMS and smaller shared and alpha weights. It changes 30% of sensor noise power from white to colored noise, preserving expected sensor variance. It does not inject additional high-amplitude measurement noise. Native synthetic EEG clean-to-error energy was 13.87 dB at baseline and 16.81 dB with folded patches. The primary spike amplitude was unchanged in all physiological arms.

| Dataset | Human scalp RMS (µV) | Baseline | Revised | Human depth beta fraction | Baseline | Revised |
|---|---:|---:|---:|---:|---:|---:|
| Penn 3T–7T | 5.59 | 3.36 | 4.55 | 0.078 | 0.159 | 0.108 |
| PennEPI | 4.30 | 3.21 | 4.38 | 0.097 | 0.159 | 0.108 |
| OpenNeuro | 7.76 | 3.88 | 5.22 | 0.112 | 0.159 | 0.108 |

Background changes brought scalp RMS and depth beta power closer across the three cohorts. Depth RMS changed from 17.38 to 16.42 µV, moving away from the Penn 3T–7T and OpenNeuro medians. The OpenNeuro spectral slope improved from −1.72 to −2.02 against a human value of −2.30. Background scalp–depth correlation barely changed. These are separate background comparisons, not spike-labeled tests.

## Physical scope

The [ensemble implementation](../../src/atrix/ensemble.py) samples event locations within ellipsoids of radii 15, 10 and 8 mm around regional anchors. A candidate must be inside the inner conducting sphere and 5–20 mm from the nearest depth contact. The orientation arm samples a uniform solid angle within a 75° cone around the regional axis. These are geometric constraints in the existing idealized head, without MRI-derived cortical surfaces.

Propagation recruits zero to three secondary regions from a pool of ten, with delays of 6–35 ms per step, attenuation of 0.4–0.85 per step and durations of 0.17–0.35 seconds. It preserves the primary peak at t0. This arm changes recruitment, delay, duration and secondary amplitude together, so their individual effects remain unresolved. Separate random streams keep location, orientation and timing changes paired. Event-specific dipoles retain their position, direction, original region and trial in the saved truth.

The patch experiment adds a second current element 8 mm away with the same time course and moment. Parallel and opposing normals vary within 20° of the corresponding axis. The mixed model recruits a partner with probability 0.5. These are hypotheses about folded tissue, not verified patient geometry. The model computes both sensor projections from the same dipoles. It does not adjust the output correlation directly.

## Independent validation candidate

The [Michigan high-resolution EEG release](https://nemar.org/dataset/nm000444?v=v1.0.7) is a candidate for a subsequent external check. The [metadata audit](external.json) verified one channel table per patient against the pinned NEMAR manifest. Four patients had simultaneous scalp EEG and SEEG in the inspected runs. UMHS0018 and UMHS0022 had 19 scalp channels with 40 and 44 depth channels respectively. UMHS0023 and UMHS0028 also had ECoG. UMHS0019's inspected recording was ECoG-only.

No Michigan signal samples were used here. The release contains detector labels and clinician comments, which need independent adjudication and timing review to establish Koessler-compatible t0 epochs. Confirm the intended use under CC BY-NC-SA 4.0 before transferring the data. The cohort is independent of the four previous datasets but has too few subjects to support a broad clinical claim.

## Reproduce

Run from the repository root with fresh output folders. The first three commands reconstruct the original benchmark. The fourth runs all experiments. The last command rebuilds the numerical results and plots. The local experiment directory retains the signal bundles, while the repository contains the reports, configuration and checksums.

```bash
uv sync --locked --python 3.12
uv run atrix study fetch
uv run atrix study simulate --output runs/round2/baseline
uv run atrix study evaluate --output runs/round2/baseline
uv run atrix round2
uv run python -m atrix.round2_report
uv run pytest -q
```

To execute just the recommended condition after the baseline is available, use `uv run atrix round2 --arm propagation --output runs/propagation-check`. The [configuration](../../configs/round2.yaml) includes all 13 conditions. The gain control is evaluated on temporary scaled arrays and keeps its two factors in the report. All 270 saved synthetic signal bundles were checked against their metadata hashes. Existing raw human data and generated bundles remain local.
