# Paired EEG–SEEG validation

**Decision for subsequent experiments.** The simulator can support pipeline tests, controlled source-recovery experiments and comparisons of preprocessing choices. Its current spike recordings have an overly predictable scalp response. They are a weak stand-in for human data when estimating how much intracranial activity is recoverable from scalp EEG. No models were trained.

The analysis compared five virtual anatomies at three seeds with 30 evaluation subjects across four releases. A separate pilot and two reference patients were excluded from the primary Koessler estimates. The simulator was fixed before evaluating the new cohorts. No human observations were used to fit this experiment.

## What was tested

| Dataset | Verified recordings | Evaluation subjects | Paired evaluation subjects | Analyzed epochs |
|---|---:|---:|---:|---:|
| [Koessler v1.0.1](https://nemar.org/dataset/nm000513?v=v1.0.1) | 9 of 9 networks | 4 | 4 | 1,037 of 1,945 |
| [Penn 3T–7T v1.0.2](https://nemar.org/dataset/nm000454?v=v1.0.2) | 14 of 1,261 EDFs | 14 | 8 | 134 |
| [PennEPI v1.0.8](https://nemar.org/dataset/nm000438?v=v1.0.8) | 8 of 2,779 runs | 7 | 3 | 271 |
| [OpenNeuro ds004752 v1.0.1](https://openneuro.org/datasets/ds004752/versions/1.0.1) | 5 paired runs | 5 | 5 | 35 |

The [inventory](inventory.json) records file sizes, checksums, licenses and source authors. The [dataset catalog](../../catalog.json) includes acquisition scope and commands. NEMAR manifests are version-pinned and checked against locally recorded SHA-256 digests. Each downloaded binary is checked against the publisher's SHA-256. Git-tracked metadata is checked against its Git blob hash. The OpenNeuro checks follow the existing Git-annex acquisition procedure.

The Penn releases are sampled. The full Penn 3T–7T release is 229.6 GB including imaging. Its 1,261 clinical EDFs total 16.3 GB. The PennEPI manifest describes 36.8 TB of signals. The study selected one complete interictal EDF per eligible Penn 3T–7T patient, choosing the smallest by bytes, and the eight smallest eligible PennEPI runs from distinct patients over 50 MB. This is a convenience sample of short recordings. It cannot establish long-term behavior across either release.

## Primary findings

The Koessler pilot used patient 7, network 9. The 47 one-second epochs contained 20 scalp and 57 bipolar depth channels at 512 Hz. Median scalp RMS was 4.34 µV, depth RMS was 25.91 µV and the median largest absolute depth voltage at the marked time was 479 µV. Patient 7 was held out of the primary estimate. Patients 1 and 2 were designated reference subjects. Patients 3–6 contributed five networks and 1,037 epochs for evaluation. The two networks for patient 3 were averaged within patient.

| Metric | Human median | Synthetic median | Distance / human variability |
|---|---:|---:|---:|
| 95th percentile of absolute scalp–depth correlation | 0.212 | 0.555 | 22.87 |
| Mean absolute scalp–depth correlation | 0.074 | 0.156 | 19.24 |
| Scalp RMS / depth peak at t0 | 0.0070 | 0.0470 | 12.61 |
| Mean absolute depth correlation | 0.104 | 0.209 | 10.12 |
| Correlation above mismatched-epoch control | 0.055 | 0.010 | 7.37 |
| Scalp event-to-background contrast (dB) | 0.49 | 6.70 | 6.17 |
| Depth peak at t0 (µV) | 1,005 | 236 | 3.15 |
| Depth waveform repeatability (dB) | −2.60 | 8.22 | 3.13 |
| Depth half-height duration (ms) | 23.75 | 45.00 | 2.08 |
| Scalp alpha power fraction | 0.161 | 0.162 | 0.63 |

[Patient and seed measurements](nm000513.json) · [Ranked metrics](ranked.csv) · [Ranking plot](ranked.png)

![Koessler comparison](nm000513.png)

**The shared waveform dominates synthetic correlation.** Shifting depth epochs by one preserves their spike-centered structure while breaking trial correspondence. This removes only 0.010 of synthetic correlation versus 0.055 in the human data. A fixed template can therefore make a scalp-to-depth experiment look easier even if trial-specific information is limited. The peak lag was −5 ms for simulation and 0 ms for humans. These are descriptive offsets on a 5 ms grid.

**Channel count changes morphology estimates.** The human networks have 75–102 bipolar depth channels in evaluation, versus 14 simulated channels. In 40 fixed-seed draws of 14 human channels and 32 epochs per network, the median human peak fell to 333 µV and width increased to 55.6 ms. The correlation remained 0.079 versus 0.156 in simulation. Human scalp contrast remained 0.62 dB versus 6.70 dB. The amplitude gap is sensitive to contact coverage. The cross-modal gap survives this check. [Subsampling results](sensitivity.json)

**Varying spike size alone only partly changes repeatability.** A simulator-only perturbation scaled each event's clean projection in both modalities by the same random lognormal multiplier, keeping background and measurement error fixed. The log-amplitude standard deviation was 0.5. On the full synthetic scalp montage, waveform repeatability fell from 9.38 to 5.42 dB, mean cross-modal correlation fell from 0.171 to 0.151 and scalp contrast fell from 7.92 to 6.88 dB. This ablation uses the full scalp montage, so its baseline differs from the matched-montage table. [Ablation results](ablation.json)

## Background recordings

The comparison uses a separate spike-free simulation condition for continuous interictal and working-memory data. These contexts have different acquisition and task conditions. Results are reported separately.

| Cohort | Scalp RMS human / synthetic (µV) | Depth RMS human / synthetic (µV) | Mean absolute cross-modal correlation human / synthetic |
|---|---:|---:|---:|
| Penn 3T–7T | 5.59 / 3.36 | 21.18 / 17.38 | 0.059 / 0.051 |
| PennEPI | 4.30 / 3.21 | 13.91 / 17.38 | 0.048 / 0.051 |
| OpenNeuro | 7.76 / 3.88 | 17.93 / 17.38 | 0.062 / 0.062 |

Depth RMS distances in these three comparisons were 0.94, 0.99 and 0.44 times the median human pair difference. In OpenNeuro, mean absolute depth correlation was 0.091 in humans versus 0.167 in simulation. Similar cross-modal averages can coexist with markedly different spatial covariance structures.

The largest Penn 3T–7T discrepancy was scalp covariance. Two patients, PID02 and PID27, had mean absolute scalp covariance above 1,700 µV², compared with 2.6–29.7 µV² in the remaining six paired patients. Those two recordings dominate the Wasserstein distance. The ranking is sensitive to this tail and to whether all EEG-labeled contacts are scalp electrodes. Inspect those montages before using this result to change the simulator.

PennEPI subject 00138 had insufficient adjacent usable contacts after artifact and channel screening. Its files were verified and its signal excluded. PennEPI subject 00070 lost 77 channels to the amplitude screen. Only three paired PennEPI patients remained. The paired estimates are exploratory.

[**Penn 3T–7T** measurements](nm000454.json) · [Plot](nm000454.png)
[**PennEPI** measurements](nm000438.json) · [Plot](nm000438.png)
[**OpenNeuro** measurements](ds004752.json) · [Plot](ds004752.png)

## Priorities for the simulator

1. **Break the fixed scalp–depth mapping across events.** Vary source position, direction, propagation and the mixture of independently active regional sources per event. Track trial-specific correlation above the shifted-epoch control. Changing gain alone left a substantial mismatch.
2. **Improve depth coverage and the spatial model.** Match contact counts, shaft orientation, spacing, bipolar derivations and source proximity before fitting spike amplitude. Compare a local dipole approximation against a common conductor model. Koessler provides no contact coordinates, so patient-specific localization cannot be inferred from these recordings.
3. **Increase waveform diversity.** Vary onset, duration, polarity, slow-wave components and propagation across events. Check both peak-normalized shape and absolute event contrast. The current single template yields much more repeatable spikes than human recordings.
4. **Improve background dynamics.** The simulated depth channels are too correlated and scalp RMS is low across all three background cohorts. Vary the mix of local and distributed activity, spectral slope and spatial covariance independently. Avoid a single global gain change that also increases spike visibility.

These priorities reflect observed discrepancies. A subsequent calibration should use a separate development cohort. The evaluation subjects shown here are now known to the researchers and should not serve as a fresh blind test after tuning.

## Protocol and interpretation

The [protocol](protocol.yaml) uses five virtual anatomies from the existing local-source configuration. Each has three seeds, 32 seconds of background and 32 seconds with one propagating event per second. The source peak is fixed at 0.5 seconds in each epoch. All virtual inputs have a 512 Hz clock. The first full spike simulation reproduced exactly on repeat, including its observed arrays, latent arrays and annotations. Seed variation is measured separately from between-anatomy variation. For example, mean within-anatomy SD of spike peak was 41.7 µV versus a between-anatomy SD of 39.7 µV. Across seeds the mean within-anatomy SD of scalp–depth correlation was 0.020.

- **Alignment.** Koessler's released EEG and SEEG share a BrainVision timeline. Each event row, 512-sample epoch and segment boundary was checked. The marked t0 is the initial component and may differ from the largest absolute peak in the epoch. Penn recordings use complete non-overlapping four-second windows. OpenNeuro uses the first eight working-memory trials from five previously unused patients, excluding five flagged trials. T4 is mapped to T8 for montage matching.
- **Quality control.** Continuous windows overlapping recorded artifacts were dropped. Bad channels, channels with median within-window SD below 0.1 µV or maximum within-window SD above 2,000 µV were excluded. An EEG comparison required at least three recognizable scalp names. Unrecognized labels were omitted. The screening is a reproducible heuristic and does not replace an expert review.
- **Referencing.** Scalp channels are common-average referenced. The simulation uses each evaluation patient's available scalp montage in turn. Depth channels are adjacent bipolar differences within a shaft, with no bridging across missing contacts. Koessler's original bipolar derivations were retained.
- **Filtering.** Koessler's released data already have a 1.5–30 Hz bandpass. Other signals use a fourth-order zero-phase Butterworth filter over that band. All recordings are resampled to 200 Hz and centered per epoch. Differences in the original filter design and edge effects can affect spectra and spike width.
- **Amplitude and spectra.** The report includes absolute voltage quantiles, median channel/epoch RMS, peak-to-peak range, one-second Welch spectra with 50% overlap and relative power in 2–4, 4–8, 8–13 and 13–30 Hz bands. The slope fits log power against log frequency from 2 to 30 Hz. The first-difference power ratio is a roughness measure.
- **Covariance and timing.** Within-modality covariance uses centered samples and the population denominator. The first principal component fraction measures spatial concentration. Cross-modal correlations use per-epoch standardized traces. The lag profile averages absolute channel-pair correlations over ±100 ms. Positive lag means EEG follows depth activity. The control cyclically shifts the depth epoch order by one. It is a diagnostic, not a significance test.
- **Spike shape and SNR.** The largest absolute depth contact at t0 defines the waveform. Half-height duration counts contiguous samples above half the t0 magnitude after polarity alignment. The event contrast compares ±25 ms with −400 to −205 ms. Repeatability is the mean normalized waveform energy divided by residual energy in dB. Native synthetic clean-to-error energy ratios were 13.87 dB for EEG and 28.25 dB for SEEG. Human recordings lack isolated measurement noise, so their contrast and repeatability are proxies.
- **Distance.** Average repeated networks within patient and average virtual seeds and matched montages within anatomy. Compute one-dimensional Wasserstein distance between the two patient distributions for each metric. Divide by the median absolute difference over distinct human patient pairs. A ratio above one indicates a distance larger than that reference. It is not a clinical threshold. Small denominators make rankings unstable, particularly with only four Koessler evaluation subjects. The CSV includes raw distances and both real–real and synthetic–real pair differences.

## Reproduce and transfer

From the repository root, with Python 3.12 and the locked dependencies installed, use a new output directory. The download stage starts with patient 7, network 9. Repeated fetches verify existing NEMAR files. The two later stages create new outputs and refuse to overwrite completed exports.

```bash
uv sync --locked --python 3.12
uv run atrix study fetch
uv run atrix study simulate --output runs/validation
uv run atrix study evaluate --output runs/validation
uv run pytest -q
```

The output has four directories. `spikes/` and `background/` contain the existing BIDS and NumPy formats under seed-specific folders. `human/` contains processed human epochs and a manifest with partition, file hashes and relative paths. `report/` contains the cohort results, plots, protocol and source inventory. Copy those four directories together. The human arrays use float32 µV with axes epoch × channel × time. The metadata contains channel order, original annotations, window selection, provenance and references. Only the synthetic data have latent ground truth.

The human exports are transformed copies. Retain credit to the listed authors and release DOIs in the inventory. NEMAR releases use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). OpenNeuro ds004752 uses CC0 and requests citation of the [working-memory study](https://doi.org/10.7554/eLife.78677). The changes include channel selection, bipolar derivation, rereferencing, filtering, resampling and epoching as described above. The Koessler attribution includes [Koessler et al.](https://doi.org/10.1007/s10548-014-0417-z) and the [original Mendeley release](https://doi.org/10.17632/8wz3wvm9y5).
