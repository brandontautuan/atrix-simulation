# Atrix synthetic generation · Round 2

**Retain BG2 with regional C for paired-source research and matched analytic A for comparison.** BG2 increased temporal covariance variation over the simpler BG1 in development and validation. It passed the final virtual integrity check. The existing regional C remains the stronger reference for event-specific pairing. The new background reduced excess scalp contrast but weakened pairing, and the joint physiological gate still failed.

The release contains **400 distinct virtual anatomies, 12,800 parents, 102,400 windows per arm and 54,200 injected events**. It is an engineering research corpus. No new human signals were accessed. No models were trained. Human pretraining benefit remains untested.

[Dataset card](dataset_card.md) · [Decision](decision.md) · [Methods](methods.md) · [Replay commands](../../experiments/synthetic_generation_round2/README.md) · [Frozen plan](../../experiments/synthetic_generation_round2/plan.json)

## Data and coverage

| Split | Geometries | Parents | Target windows per arm | Target-free windows per arm |
|---|---:|---:|---:|---:|
| Development | 300 | 12,600 | 50,400 | 50,400 |
| Validation | 50 | 100 | 400 | 400 |
| Final virtual test | 50 | 100 | 400 | 400 |
| Total | 400 | 12,800 | 51,200 | 51,200 |

The corpus used 193 right and 207 left foci, 16–36 contacts and head radii of 84.06–97.98 mm. There were 3,539 rejected placement draws and zero excluded windows. The accepted source radial fraction spanned 0.350–0.793. These are engineering distributions. Each positive has a matched timing and nuisance schedule in a target-free block. Across the 51,200 targets, 3,000 were clusters of two injections with 90–400 ms spacing. All 19 scalp sites were strongest at least once. F7 was most frequent at 4,606 events, or 9.0% of positive windows.

The actual C peaks ranged from 0.195 to 1.705 s, median 0.960 s. One peak was one sample earlier than the nominal 0.2 s boundary. Native support was complete in all crops. The minimum support margin was zero. The upper tail of peak times is constrained by the slow component and propagated event support. There were 32,400 weak responses at ≤1 dB. The unweighted anatomy mean weak fraction was 63.2% (95% interval 61.7–64.6%). The corresponding peak mean was 22.96 µV (22.30–23.65), and local event-to-background contrast was 0.986 dB (0.958–1.015). The 2 s contrast uses event-only energy relative to background, distinct from the aligned human assay.

Each class has 12,800 awake, 25,600 sleep and 12,800 transition proxy windows. Within each class, 12,800 are clean slots, 12,800 have non-target sharp, burst or impulse activity, and 25,600 have other nuisance mechanisms. No clinical interpretation attaches to these labels.

![Geometry, weak responses, scalp site and nuisance coverage](coverage.png)

[Coverage by anatomy](coverage.csv) · [Full audit and uncertainties](integrity_checks.json) · [Lineage](lineage.json) · [Manifest](manifest.json) · [Schema](manifest_schema.json)

## Background and event comparisons

The development factorial used 24 fresh anatomies and identical events, artifacts and crops for each background. The background scores below use the clean 32 s component. BG4's scale is arbitrary, so calibrated amplitude is unavailable. The BG3 controls apply before cropping. Full per-parent results and component schedules are preserved under the ignored local metrics directory.

| Family | RMS µV | Covariance variation | Effective rank | Burst occupancy | EEG slope | Interpretation |
|---|---:|---:|---:|---:|---:|---|
| BG0 | 9.95 | 0.454 | 7.53 | 6.64% | −1.69 | Existing background |
| BG1 | 7.89 | 0.392 | 7.29 | 4.24% | −1.58 | Procedural comparison |
| BG2 | 10.46 | 0.446 | 7.33 | 6.14% | −1.56 | Selected engineering candidate |
| BG2 without modulation | 8.44 | 0.390 | 7.28 | 5.19% | −1.55 | Envelope and state ablation |
| BG3i on BG2 | 10.22 | 0.545 | 14.26 | 0.95% | −1.56 | Independent phase control |
| BG3c on BG2 | 10.51 | 0.393 | 7.32 | 4.53% | −1.56 | Shared phase control |
| BG4 | Arbitrary | 0.692 | 1.98 | 6.58% | −1.97 | Morphology only |

BG2 improved variation over BG1 by 0.0535 (0.0387–0.0673) on development. Its difference against BG0 was inconclusive there. The independent-phase control increased spatial rank while reducing burst occupancy. The shared-phase control preserved cross-spectra to numerical precision on the original transform grid, yet changed the temporal structure. These are mechanically preserved statistics. The final virtual cohort's C edge rank was 0.505, close to the neutral value of 0.5. The peak-matched physical arm had lower waveform repetition and a larger typical spatial extent than A. Its contrast difference over A was +0.178 dB on development. The validation interval included zero.

![Background spectra, covariance, rank and morphology](backgrounds.png)

![Random and extreme matched waveforms](waveforms.png)

[Candidate scorecard](candidate_scorecard.csv) · [Paired differences](deltas.json) · [Event strata](event_strata.csv) · [Development](development_metrics.json) · [Validation](validation_metrics.json) · [Final virtual cohort](test_metrics.json)

## Physiology and limitations

| Full aligned comparison | Absolute r | Shift difference | Residual difference | Scalp contrast | Joint checks |
|---|---:|---:|---:|---:|---:|
| Saved human reference | .0742 | .0547 | .0533 | 0.49 dB | — |
| Original simulator | .1565 | .0104 | .0178 | 6.70 dB | 0/7 |
| Regional C | .0812 | .0529 | .0476 | 3.56 dB | 4/7 |
| Regional C + BG1 | .0680 | .0361 | .0285 | 2.81 dB | 3/7 |
| Regional C + BG2 | .0693 | .0399 | .0344 | 2.28 dB | 4/7 |

The BG2 contrast gap shrank from +3.07 to +1.79 dB. Its shift and residual gaps were −0.0148 and −0.0190, outside both 0.010 bounds. Matched joint counts rose to 5/7 but the contrast criterion still failed. The legacy reference has four development patients and five networks. It is useful for the exact aligned protocol only. Human amplitude distributions, nearest-neighbor coverage, DTW and nominal 2 s scalp fidelity remain unavailable. Actual B/D backgrounds remain deferred. The former regional and opposing-bank failures stand.

![Scalp visibility versus residual pairing](paired.png)

[Reference inventory](reference_inventory.csv) · [Paired metrics](paired.json) · [Comparison table](paired_comparison.csv) · [Stress](stress.json) · [Neural mass](mass_grid.json) · [Frequency control](frequency.json)

## Integrity and measured cost

All 102,400 windows per arm were generated and checked. No unexpected exact duplicate appeared. Each target-free projection was zero. Maximum recombination and reference errors were 1.02e-10 and 1.51e-10 µV, both below 1e-9. The fixed-parent near-duplicate check covered 3,200 windows per arm and 2.08 million cross-split pairs. Maximum cross-split absolute correlation was 0.437 for A and 0.439 for C. Eight selected parents and all 400 first parents replayed against stored hashes. No learned check was used.

The first production version failed bitwise replay in a depth event despite identical scalp mixture hashes. A dipole orientation difference of 1.67e-16 led to a processed difference of 1.53e-11 µV. The 62 initial anatomy shards were quarantined. The corrected implementation canonicalizes directions to ten decimal places and uses a fixed scalar order for the same homogeneous depth equation. Twenty-six serial/thread/repeat checks passed before regeneration. On 96 development events the largest processed peak change was 3.16e-8 µV, width change zero and contrast change 2.66e-9 dB. The initial comparisons were retained. Corrected production has its own implementation hash.

The Apple M2 Pro used two threads and one BLAS thread per worker. The successful corpus run took 1,787.9 elapsed seconds, with summed worker time of 2,708 s for generation including 987 s preprocessing. The parent duration includes audit, hashing and checkpoint overhead. Peak resident memory was 1.12 GB. The compact metadata, manifest and shard checksums occupied 56.31 MB, or 550 bytes per shared window. The earlier 388 MB was compressed disk usage. That pilot's peak memory was 559 MB.

The full virtual corpus represents 204,800 seconds of usable crops per arm, yielding 412,375 usable seconds per elapsed compute hour per arm. The separate first-parent lineage audit took 172.7 s. A three-component float32 chunk used 91,216 bytes per window uncompressed and 56,814 bytes compressed. Maximum float32 cast error was 6.54e-6 µV and recombination error 1.34e-5 µV in the bench. Float64 remains authoritative. The local example materializes eight windows per arm. Other arrays are regenerated from the manifest. The small I/O benchmark measured warm local reads.

![Storage and timing](storage.png)

[Performance](performance.csv) · [Measurement costs](measurement_costs.csv) · [Profile](profile.json) · [Checkpoint index](run_index.jsonl) · [Resume](resume.md)

## Release

Branch `research/synthetic-generation-round2`, base `17d7212a509d483a345fb8bb91c2d518d0a71e0b`. The plan was frozen at `fb8266c`, development at `109fe57`, validation selection at `4f7c9be`, holdout aggregation fix at `f0c1c79`, storage at `b66d095`, diagnostics at `d47be20`, replay correction at `408776b`, methods at `b22efc3` and final corpus audit at `bc71b4c`. The manifest SHA-256 is `df593494e950811ca9cc718ea6d82509db69195e3754eae55def3d810a18877c`. [Input lock](input_lock.json) · [Release hashes](hashes.json) · [Completed tasks](progress.md)

The complete virtual copy is under ignored `runs/synthetic_generation_round2/sg2.1/export/manifest/`. The example is under `export/V000-P03/`. No waveform archives are committed. The combined scoped suites passed 39 tests and Ruff. The previous simulation and classifier workstreams remain intact.
