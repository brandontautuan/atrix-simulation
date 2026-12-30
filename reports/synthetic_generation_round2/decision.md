# Engineering selection and physiological limits

Retain **BG2 + C** for synthetic paired-source research and **BG2 + A** as a matched analytic control. Keep the earlier regional C recording family as the paired benchmark. BG1 is a useful simpler procedural comparator. The new generator is an engineering candidate with known source and nuisance schedules. Human fidelity remains unresolved.

## Selection

The precommitted rule required higher block covariance variation than BG1, no new edge-only shortcut and a complete integrity pass. The 24-anatomy development difference was +0.0535 (95% anatomy interval +0.0387 to +0.0673). BG2 scored 0.446 versus 0.392 for BG1. BG0 was 0.454. The difference against BG0 was −0.0079 (−0.0355 to +0.0211). The 50-anatomy validation difference against BG0 was +0.0288 (+0.0058 to +0.0519). Variation over BG1 held in validation, with 0.460 versus 0.401. The C edge-rank statistic was 0.529 on development, 0.483 on validation and 0.505 on the fixed test. The selection was committed at 4f7c9be before the test. Test variation was 0.456, and the 50 test geometries passed zero-injection and reconstruction checks.

The envelope and state modulation ablation reduced variation from 0.446 to 0.390. Removing the shared source component or recurrent bursts gave 0.450 and 0.453. The observed gain is primarily associated with the amplitude and state modulation. These ablations do not isolate the envelope from the state effect within that group.

## Matched A/C

Projected C had less repetitive peak-aligned shape than analytic A (energy ratios 6.24 and 11.02). The strongest-channel event width was 29.74 versus 29.95 ms. C had wider spatial extent, 25.2% versus 21.4% of channels above half peak. Average peak was matched mechanically at 22.50 µV. Native A produced a unit analytic pulse with a mean processed peak of 0.55 µV. Its amplitude is an arbitrary control choice.

On BG2, C minus A contrast was +0.178 dB (0.050 to 0.300) on development. The interval included zero in validation (−0.002 to +0.196) and was +0.007 to +0.199 on the untouched virtual cohort. Contrast is relative to local background energy at the processed peak. The acute amplitude match leaves spatial spread and waveform differences. No inference about clinical specificity or decoder benefit follows.

C covered 95.8% of A neighborhoods, while A covered 83.3% of C neighborhoods. The corresponding density values were 1.19 and 0.68. The fixed representation uses normalized waveform, spatial RMS, band fractions, peak and width. No same-parent comparisons enter the coverage estimate. The DTW sample was small and descriptive. The common event schedule makes agreement across background arms partly mechanical.

## Paired physiology

The historical full and matched criteria remain fixed. BG1 and BG2 reused the regional event sources, sensor error and scalp/depth gains in the separate aligned assay. Only ongoing source activity changed. The new sources were projected through the two operators at the legacy 512 Hz clock with awake proxy settings. This assay preserves the original source-to-sensor timing and tests background effects in isolation. The prior weak control is carried forward as context. The randomized 2 s windows are a distinct estimator.

| Full montage | Absolute r | Shift loss | Residual difference | Contrast dB | Joint full / matched / 713 |
|---|---:|---:|---:|---:|---:|
| Saved human development | .0742 | .0547 | .0533 | .49 | — |
| Original | .1565 | .0104 | .0178 | 6.70 | 0 / 3 / 3 |
| Regional | .0812 | .0529 | .0476 | 3.56 | 4 / 4 / 4 |
| BG1 | .0680 | .0361 | .0285 | 2.81 | 3 / 4 / 4 |
| BG2 | .0693 | .0399 | .0344 | 2.28 | 4 / 5 / 5 |

BG2 reduced the full contrast gap from +3.07 to +1.79 dB. Its shift and residual gaps worsened to −.0148 and −.0190. Full criteria failed. Matched and seed-713 results reached five of seven joint checks but failed the contrast criterion. The earlier 90% opposing-bank condition remains a historical sensitivity condition. Its 1.06 dB contrast came with weaker pairing. The physical mechanism and the prior decision remain unchanged.

The closest available benchmarks cover four development patients and five networks. The same estimator is available for the aligned comparison only. No suitable 2 s human descriptor, distance or amplitude distribution was available. No independent cohort was accessed. The next scientific bottleneck is the mismatch between scalp visibility, trial-specific shared activity and the depth background. A genuinely independent, synchronized and manually adjudicated reference would be needed to determine whether any apparent matching generalizes.

## Exclusions

BG3i and BG3c are surrogate controls. Their global spectra are preserved by construction. Shared rotations preserve complex cross-spectra before processing. Independent rotations change spatial dependence. BG4 is exploratory morphology only. Five integration settings failed the burn-in check, including the central setting. BG5 was deferred because the neural-mass scale lacks a calibrated physical mapping. Real donor B and D are blocked. No human recordings or donor waveforms were used.
