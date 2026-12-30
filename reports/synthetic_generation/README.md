# Phase 1 · Synthetic scalp EEG and paired physiology

**Retain regional C for research on shared sources, and keep A as its matched analytic control.** The regional mechanism recovered much more trial-specific pairing than the original simulator. The new opposing banks reduced excessive scalp visibility, but all three variants failed the joint physiology gate. The pilot passed the data-integrity checks. The evidence supports a small reproducible corpus, with human pretraining benefit untested and independent physiological validation outstanding.

[Replay commands and data contract](../../experiments/synthetic_generation/README.md) · [Frozen plan](../../experiments/synthetic_generation/plan.json) · [Comparison table](comparison.csv) · [Portable example](example.npz) · [Example metadata](example.json)

## Paired assay

The saved Koessler development aggregates cover patients 03–06, with two networks for 03. We read these values from the committed report. We separately recomputed all ten historical synthetic conditions, including the phase control. The archived original, propagation, folded and background bundles passed their hashes. The phase control used propagation bundles. The remaining conditions were regenerated. All stored anatomy values, medians, confidence limits and seven joint ratios reproduced with maximum absolute difference **0** at tolerance 1e-7. The old regional result failed both gates, as it did here.

The one-second assay uses 200 Hz, 1.5–30 Hz, scalp common average and adjacent bipolar depth. It retains five virtual anatomies, three seed groups, four scalp montages, 32 aligned trials, one-event shifts, 12 derangements and alternating cross-fitted template subtraction. Paired differences precede aggregation. The archived matched procedure uses 40 human draws of 32 trials and 14 contacts. The historical simulator reused its 32 × 14 data where already matched. The supplemental `matched713` analysis independently samples 40 trial/contact sets in each simulated recording, including permutations when counts already match. Its scalar result averages within anatomy, then takes the median across anatomies and draws. The normalized distribution distances use the corresponding patient and anatomy summaries. The saved draw-median human scalar and median of patient summaries can differ.

| Full montage | Mean absolute r | Aligned − shifted | Residual difference | Scalp dB | Joint checks, full / matched / 713 |
|---|---:|---:|---:|---:|---:|
| Human development | .0742 | .0547 | .0533 | .49 | Reference |
| Original | .1565 | .0104 | .0178 | 6.70 | 0 / 3 / 3 |
| Propagation | .0795 | .0173 | .0222 | 3.30 | 1 / 3 / 3 |
| Regional | .0812 | .0529 | .0476 | 3.56 | 4 / 4 / 4 |
| Weak | .0592 | .0302 | .0299 | .41 | 4 / 4 / 4 |
| Mixed | .0633 | .0333 | .0318 | 1.41 | 4 / 4 / 4 |
| Bank 65% | .0703 | .0419 | .0401 | 1.34 | 3 / 3 / 3 |
| Bank 90% | .0674 | .0398 | .0375 | 1.06 | 3 / 3 / 3 |
| Bank 90%, half recruited | .0724 | .0432 | .0421 | 2.14 | 4 / 4 / 4 |

The 12-condition budget included nine historical physical conditions and three new banks. The phase control is diagnostic. Each new opposing source was placed 8 mm away with up to 20° normal jitter and driven by its corresponding source at the stated moment ratio. The half-recruited arm applied the bank independently with probability 0.5. The same latent instance drove both modalities. No scalp gain was fitted.

Bank 65% and 90% cleared all four matched scalar limits but missed both full pairing limits. The half-recruited bank also missed contrast. Every new arm had positive residual lower bounds and the weak case met the 1 dB limit. None met the required five joint checks. Regional full depth correlation, peak and theta errors remained 5.28, 3.13 and 2.48 times median real-to-real differences. The regional residual difference had a 95% interval of .0416–.0550. The 713 sensitivity gave .0458 with a lower bound of .0394. The matched human reference was .0795, .0489, .0408 and .62 dB. The [paired table](paired.csv) and [full gate output](physiology.json) retain all conditions, failures, thresholds, raw anatomy estimates, intervals and normalized gaps.

![State-specific covariance and paired contrast versus residual alignment](physiology.png)

## Rebuilt smoke protocol

The starter attachment and original seeds were unavailable. The prose rebuild used 100 geometries, 32 seconds each and 800 windows. Half had an added event. The observed 53 right and 47 left sources matched the reported counts. All 19 sites were strongest at least once. The largest share was 10%, above the reported 8%. Actual peak times ranged from 0.202 to 1.794 s with mean 0.970 s. The supplied values were 0.203–1.801 s and 1.03 s. All negative projections were zero. Nine independently disabled simulations agreed with subtraction to 5.69e-14 µV or better. The rebuild took 9.39 s, equivalent to 19.6 min per 100,000 windows at that limited scope. [Smoke results](smoke.json)

## Matched 2 s corpus

The [split ledger](splits.json) fixed 12 development, six validation and six test virtual anatomies. The [manifest](manifest.json) contains 24 unique geometry hashes, 24 parent seeds, 192 independent scheduled blocks and 96 unique target events. There are 192 windows per arm. The arms share backgrounds and schedules. Each parent supplies four positives and four shams. The 96 negative pairs are deliberately identical between arms. Each class has 48 awake and 48 sleep proxies, 24 of each artifact category including none, and 48 non-target sharps. Artifact severity and sham timing are matched. The waveform panels show the seed-78 random case and both peak-size extremes.

![Matched backgrounds, event-only projections and mixtures](waveforms.png)

| Synthetic-only measure | A · analytic | C · regional projection |
|---|---:|---:|
| Mean event peak, µV | 21.30 | 21.30 |
| Median event peak, µV | 19.38 | 19.38 |
| Half-height width, ms | 30.99 | 30.05 |
| Rise / fall to half height, ms | 13.65 / 12.34 | 12.92 / 12.14 |
| Mean opposing slow fraction | .386 | .402 |
| Positive / negative scalp polarity | 39 / 57 | 45 / 51 |
| Mean event contrast, dB | .647 | .723 |
| Weak fraction at ≤1 dB | 80.2% | 79.2% |
| Peak rank statistic, mixture vs background class | .507 | .505 |
| Normalized waveform repeatability, energy ratio | 10.17 | 6.21 |
| Within / between anatomy distance | 1.512 / 1.695 | 1.452 / 1.700 |
| Leave-anatomy-out nearest distance | .786 | .811 |
| Fixed-pair constrained DTW | .0698 | .0661 |

The processed peaks matched to 8.4e-12 µV, including the 4.50–80.84 µV tails. The distributions were matched by varying the analytic gain alone. Contrast here is event-only power relative to local background within ±50 ms, expressed as 10 log10(1 + ratio). It differs from the historical depth-triggered contrast. The paired C minus A mean was +0.076 dB with anatomy-bootstrap interval −0.067 to +0.200. The peak statistic is an untrained rank comparison. Neither arm showed appreciable separation by this magnitude measure.

Both arms covered all 19 sites. C's strongest site occurred 13 times out of 96. The physical peaks spanned 0.230–1.690 s. The longest propagation offset was 83 ms from the scheduled peak. The upper timing tail was restricted by complete support. The four C position bins contained 20, 29, 25 and 22 events with mean contrasts .764, 1.056, .953 and .384 dB. The toy artifacts are tied to the shared block schedule, which could still impose timing structure. The [window table](windows.csv) and [scorecard](scorecard.json) give position, depth, geometry, side, state and artifact strata, plus raw anatomical estimates and 10,000-draw intervals.

The first positive in each anatomy supplied 24 descriptors per arm. With same-parent matches excluded and three neighbors, C covered 100% of A reference neighborhoods, while A covered 66.7% of C. Corresponding densities were 1.35 and 0.58. C's between-anatomy distance was 1.70 (1.59–1.87), versus 1.45 (1.30–1.64) within. Its normalized waveform repeatability was lower, but the fixed-sample DTW comparison showed similar temporal shapes. These descriptive results support retaining both controls. Neither establishes coverage of human waveforms.

![Spectra, waveform shape, site frequencies, timing and distances](scalp.png)

## Backgrounds, guards and cost

The common background averaged 11.57 µV RMS, slope −1.88, absolute off-diagonal covariance 46.28 µV² and correlation .355. The awake and sleep proxies averaged 10.34 and 12.80 µV RMS. Mean band fractions from low to high were .628, .149, .134, .076 and .013. Full channel RMS, voltage quantiles, covariance and PSD are in the scorecard. There is no directly comparable human aggregate for these 2 s inputs. Real waveform neighbors, DTW and scalp-expert event realism remain blocked.

All 24 parents were accepted. There were 196 rejected geometry draws outside the local reach and 33 initial focus rejections. Minimum post-jitter separation was 5.075 mm. There were no clipped events or excluded windows. Three selected parents replayed bitwise. No exact or near duplicate appeared within either arm across anatomies. All negative target components remained exactly zero. The largest removal error was 4.15e-11 µV. A continuous-filter diagnostic produced up to 0.053 µV of target bleed in negative crops. Separate padded blocks prevent that failure, with a different edge convention from continuous recording preprocessing.

Mock B/D composition errors were below 9.1e-12 µV. Both Fourier controls preserved per-channel magnitude to relative error below 5.4e-16. Shared rotations preserved cross-spectra to 5.1e-16. Independent rotations changed them. Median peak ratios after rotation were .931 and .935. Only the padded input invariants are mechanical. Donor-dependent quality is unmeasured. A scalp hybrid has no genuine paired depth target. The optional [frequency control](frequency.json) recovered every constituent across 24 on-grid mixtures.

The [neural mass pilot](mass.json) produced 12 stable columns with zero invalid or saturated outputs. Halving the RK4 step from 1 to 0.5 ms gave maximum relative error .00357. Four same-event background swaps changed contrast, including one from .66 to 6.98 dB. The assumed moment mapping and background scale materially affect apparent visibility. No spontaneous spike generator was inferred.

[Timing](timing.json) on one CPU worker was 11.09 s for both arms including controls, plus 11.30 s I/O and 1.25 s scoring. First parent took .49 s and subsequent parents averaged .46 s. Peak generator memory was 559 MB. Shared background generation took 2.71 s, analytic event construction .010 s and physical event construction .090 s. Each arm spent roughly .84 s in mixture processing and 1.47 s in diagnostic controls. The compressed archives occupied 388 MB. That is about 2,078 usable minutes per compute hour per arm before I/O. At this storage layout, 100,000 windows per arm would require roughly 96 min generation plus 98 min I/O and 202 GB for both arms. These are linear estimates. Full-scale generation was deferred. A future shared donor bank would require at least 6,667 minutes at four seconds per independent window before screening.

## Release

Branch `research/synthetic-generation`, base `fff537c18dbbe5222164ddcca3e31b3650afe09c`. Plan `3d4f60a`, smoke and historical replay `a70adc7`, generator `ee614ce`, scorecards `935541f`, replay documentation `ef0ce6c`, pilot and paired results `3a607c4`. [Input hashes](inputs.json) · [Output hashes](hashes.json). The initial score pass required a boolean-to-float conversion for quantiles. Plotting now follows the numeric bin order. Neither correction changed the generated data or selection criteria. The 25 core tests and five experiment tests passed. No human signal reads, model training, push, PR or merge took place.
