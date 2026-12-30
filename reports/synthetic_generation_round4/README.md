# Round 4 · Packet timing, source assignment and depth power

**Keep BG2 + regional C for engineering, BG2 + analytic A for the scalp control, and original regional C as the stronger historical pairing reference. The rejected replacement stays rejected.** The gain survived total source-energy matching and appeared just as strongly without an event. Concentrating background energy near the anchor and at the selected contacts increased measured depth power. Neither the isolated timing nor assignment switch produced a reliable gain under the power constraint. No fresh validation was justified.

## Matched results

The native endpoints reproduced the previous 20-head scores and decisions in all three montage calculations. The ordinary full-montage residual medians were 0.04800 for 00 and 0.05321 for 11. The paired estimate was +0.00342 [0.00167, 0.00664]. Seventeen of twenty heads improved. Removing V713, the largest contributor at +0.01016, left +0.00287. The aligned residual change was +0.00141 [−0.00071, +0.00320] and the shifted change was −0.00246 [−0.00429, +0.00009]. Both terms were uncertain separately.

| Equal source energy | On | Off | On minus off, paired 95% interval |
|---|---:|---:|---:|
| Timing bank with original assignment, 10 − 00 | +0.00181 | +0.00110 | −0.00170 [−0.00265, −0.00112] |
| Timing bank with replacement assignment, 11 − 01 | +0.00406 | +0.00223 | +0.00120 [−0.00143, +0.00382] |
| Assignment with original timing, 01 − 00 | −0.00013 | +0.00216 | −0.00065 [−0.00376, +0.00173] |
| Assignment with replacement timing, 11 − 10 | +0.00200 | +0.00041 | +0.00131 [+0.00012, +0.00281] |
| Interaction | +0.00119 | −0.00179 | +0.00146 [+0.00022, +0.00613] |
| Full replacement, 11 − 00 | +0.00342 | +0.00354 | +0.00055 [−0.00109, +0.00078] |

The full replacement's off interval was [0.00164, 0.00599]. The apparently positive event-specific interaction depends on the bank change. Holding waveforms fixed gave +0.00070 [−0.00102, +0.00355] for that interaction. Moving only the BG2 pulses in time gave +0.00210 [−0.00046, +0.00308] with original assignments and +0.00179 [0.00051, 0.00469] with replacement assignments. The latter's on-minus-off effect was −0.00026 [−0.00100, +0.00060]. The joint fixed-waveform change was +0.00301 on and +0.00622 off. This supports a background contribution and leaves the causal roles of timing and spatial allocation entangled.

The source-energy test was already satisfied by the rejected 11 construction. Median packet count increased from 78 to 113.5, while median same-source overlap fell from 761 samples to zero. The fixed-waveform translation needed 11 boundary clamps across all 20 heads. The center depth background rose from 552 to 1,357 µV² (+145.7%) and pre-event power fell from 678 to 420 µV² (−38.1%). Each percentage is the ratio of the two arm medians minus one, using baseline 00 as denominator. These ratios differ from the paired medians of the individual changes. Scalp center and pre-event background changed +3.5% and −1.0%. All nonbaseline source conditions violated at least one depth power limit.

The separate center-power control left a paired gain of +0.00201 [−0.00036, +0.00569], with an off gain of +0.00354 and a net change of −0.00130 [−0.00301, +0.00171]. Its pre-event depth power was 70.0% below 00. A single multiplier cannot match both windows when their relative powers change. The result is inconclusive about the independent effect of excess depth power. All 960 scalp hashes matched between the unscaled and diagnostic copies. Depth rescaling cannot change scalp contrast.

The paired contrast change for C was +0.066 dB [−0.0004, +0.207] and for A +0.031 dB [−0.085, +0.183]. Full-montage 11 contrast was 2.452 dB against the stored 0.487 dB target, outside the 1 dB limit. Its residual of 0.05321 was inside the full tolerance but exceeded the matched target of 0.04077 by 0.01244. The corrected permutation sensitivity gave 0.04892. The weak control was 0.437 dB and all residual lower bounds were positive. Every source condition failed the physiology gate. Joint checks use existing aggregate bounds, with uncertain crossings marked unknown.

[All contrasts and gate counts](results.md) · [Scorecard](scorecard.csv) · [Head-level results](matched_anatomies.csv) · [Paired changes](matched_paired.csv) · [Component hashes](hashes.csv)

![Native and energy controlled arms](quartets.png)

![Paired on and off effects](event_specificity.png)

![Depth power and residual change](power.png)

## Controls and arithmetic

The Round 3 worktree was clean at `c2dd111df6d7ec24bda5e87faba9a7706080bc31`. All 195 previous scorecard rows and frozen file hashes were checked. Four synthetic development parents replayed against the manifest, with 16 positives, 16 negatives, ten weak responses and two clusters. Negative event projections were exactly zero. The 0.195 s peak and regenerated-shard examples retained their original boundaries. No unused holdout was opened.

The original contrast was 3.55582 dB and BG2 was 2.27744 dB. Subtraction gives −1.27838 dB. The [five paired changes](contrast_reconstruction.csv) were −1.891, −1.997, −1.150, −0.897 and −1.713 dB. Their median was −1.71350 dB. The two medians sample different heads, whereas the paired estimate compares like with like. Each underlying score was the median of 32 trial log power ratios, averaged over three seeds and four scalp subsets for each head. The scalp numerator was the total channel mean square over samples 95–105 and the denominator over samples 20–59 at 200 Hz.

An auxiliary calculation took the logarithm after averaging powers over trials. For those same windows the median paired pre-event increase was +2.684 dB and the center increase +0.879 dB. The median of the per-head net changes was −1.625 dB. Injected power was identical in all 60 matched runs. The old corpus diagnostic changed from −0.02268 to −0.00313 after exchanging the depth background. That 86.2% reduction describes one perturbation on 24 development heads. It is distinct from the older five-head paired loss of −0.01321.

## Experiment

The 20 virtual anatomies V700–V719 and seeds 8730100–8730119 were previously evaluated in Round 3. They are development evidence. The four main arms held the geometry, 32-event parent, scalp and depth lead fields, noise, target and analytic control fixed. No separate artifact overlay occurred in this assay. Each record had 512 Hz native signals, a 1.5–30 Hz zero-phase fourth-order bandpass and polyphase resampling to 200 Hz in one-second epochs. Four anonymous scalp subsets used average reference. The depth montage used 14 adjacent bipolar pairs from two shafts. The full and count-matched synthetic populations are identical. Their aggregate reference values differ. The separate 40-draw permutation uses seed 713.

| Arm | Timing bank | Source labels |
|---|---|---|
| 00 | BG2 | BG2 |
| 10 | Regional | BG2 |
| 01 | BG2 | Regional |
| 11 | Regional | Regional |

BG2 generated three to eleven Hann-windowed sine bursts per region over 32 seconds, with 8–18 Hz carriers, durations of 0.12–0.75 s, amplitudes of 20–90 nA·m and random phases. The replacement chose two to five of eleven regions each second, with Gaussian envelopes and Tukey taper, 9–18 Hz cosine carriers, 90–200 ms Gaussian widths, 35–100 nA·m amplitudes and random phases. It rescaled the entire bank by the ratio of BG2 to regional Frobenius norms. Thus the native timing factor also changes pulse count, width, phase and amplitude.

The mixed arms use the same sorted waveforms as their timing bank. For each pulse at rank i of n, the assignment comes from rank floor((i + 0.5)m/n) of the m source labels in the assignment bank. Each packet drives one dipole. The lead fields determine contact weights. This mapping approximates the source-label schedule when counts differ. The fixed-waveform control instead moves the BG2 packets to quantile-matched regional centers, retaining the original pulse samples and count. It translates by whole samples without wrapping, clamping only at recording boundaries. A common source-energy rule is then applied after any overlapping pulses are summed. Only the native endpoints reproduce the old conditions exactly.

The off condition removes the injected component from the identical background and uses the same alignment. Its contrast is pseudo-event power relative to pre-event power. Event width, spike height and physiology gates are undefined there. The sensor diagnostic multiplies the entire depth background by a single parent-wide scalar to match the mean power at the original event-selected contacts in the center interval. It preserves the injection and scalp traces. Its power and pairing estimates are diagnostic only.

All paired contrasts use a common 10,000-draw anatomy bootstrap with seed 42. `Net` subtracts the off effect from the on effect before taking the median. The scorer subtracts opposite-parity templates, standardizes residuals within epochs, pools channel-pair correlations and takes absolute values. It subtracts a one-trial rotation within each parity group. The synthetic intervals cannot quantify human uncertainty.

## Power mechanism

The [projection decomposition](projection.csv) uses the same fixed depth contact on each trial, selected from original C. It splits packet power into the product of marginal source energy and contact weights, the excess from their alignment on individual trials, and cross-source interference. For equal-energy 11 minus 00 the median paired center change was +524 µV² [224, 1,024]. The marginal term rose by +279 [103, 438] and the alignment term by +311 [82, 565] µV². Interference changed by +21 [−14, 57] µV². The component medians need not sum to the median total. This supports both greater energy around the anchor and concentration at the selected contacts. It gives little evidence for a dominant cross-source interference effect.

## Randomized corpus

The 24 development heads V000–V023 contributed 192 parents and 768 target-bearing blocks, with paired event-off versions and 768 independently scheduled negative blocks. The original 500 Hz padded four-second blocks retained their state, noise, artifacts, event projections and crop starts. Local scalp contrast used the 0.5–45 Hz, 200 Hz, two-second crop and ±50 ms around the processed peak. The separate pairing diagnostic used the scheduled center, one-second 1.5–30 Hz epochs and all available bipolar contacts. These metrics do not enter the human gate.

| Equal-energy 11 minus 00 | Windows | Injection on | Identical background off | Net change, 95% interval |
|---|---:|---:|---:|---:|
| All | 768 | +0.00042 | +0.00097 | −0.00004 [−0.00142, +0.00074] |
| Weak | 442 | +0.00108 | +0.00286 | +0.00000 [−0.00211, +0.00058] |
| Stronger | 326 | +0.00041 | −0.00109 | +0.00044 [−0.00055, +0.00177] |
| Isolated | 720 | −0.00001 | +0.00012 | +0.00015 [−0.00114, +0.00098] |
| Cluster extension | 192 | −0.00051 | +0.00186 | −0.00156 [−0.00337, +0.00058] |

The independently scheduled sham effect was +0.00133 [−0.00079, +0.00356] for the initial cohort. The weak threshold was 1 dB under BG2 and the same trial membership was used in every arm. The frozen plan miscounted the original clusters. Each of P03 and P07 contributes one per head, giving only 48 in the first cohort. That is below the four-trial minimum per anatomy. The [separate extension](cluster_lock.json) took the eight cluster-bearing parents P03 through P31 at stride four, including the first two, giving 192 clustered windows. It did not change the initial cohort. The cluster estimates use eight trials per head and have limited precision.

[Corpus effects](corpus_effects.csv) · [Cluster effects](clusters_effects.csv) · [Projection values](projection.csv)

## Decision and replay

The next single discriminating experiment would permute the timing of existing source packets across trials within each dipole, preserving the per-source energy in both analysis windows and the physical source assignments. Use the same injection-on and injection-off comparisons and verify both projected power limits. This would separate trial alignment from changing the power profile. It was left unrun.

The first checkpoint runner reset seed 713 on every head and stopped at its historical comparison assertion. The corrected runner used one continuous stream, reproduced both prior endpoints and checked permutation-invariant metrics against the original scorer. A missing fixed-waveform 11 sensitivity was run separately. All results use the corrected order. The cluster extension and projection decomposition are separately recorded. No thresholds were changed. The 20-head run took 548.5 seconds, the corrected permutation run 133.1 seconds, the corpus run 136.3 seconds and the cluster extension 135.0 seconds, with parallel overlap.

[Plan](../../experiments/synthetic_generation_round4/plan.json) · [Replay commands](../../experiments/synthetic_generation_round4/README.md) · [Lock](lock.json) · [Manifest](run_manifest.json)

The branch is `research/synthetic-generation-round4`. All signals were synthetic. No training, fresh human signal access, new human measurements or independent human validation occurred. Decoder benefit remains untested.
