# BG2 and trial-specific pairing

**Keep BG2 + regional C for engineering, BG2 + analytic A as its scalp control and original regional C as the pairing reference. Reject the packet replacement.** Changing only the background reproduced both effects. BG2 raised pre-event scalp power more than power at the event, while weakening shared scalp–depth activity even in target-free windows. The new mechanism raised residual pairing slightly on fresh geometries but failed to improve both reference gaps and changed depth power substantially.

## Matched replay

The original regional background comes from the propagation configuration and the simulator's ongoing sources, with regional 9–18 Hz packets superimposed. It is neither BG1 nor the production BG0 implementation. The historical BG2 substitution changed the 11 regional and 24 distributed background sources, using unit state weight and zero added slow state signal. Both arms retained identical event dipoles, lead fields, instrument noise and montage. There was no separate artifact overlay in this assay. Analytic A was generated once per trial and peak-matched to C across the full sensor array before applying the four subsets. A has no paired depth target.

The 5 historical geometries, 3 seed groups, 32 events per recording and 4 anonymous scalp subsets gave 60 matched runs per arm. All saved synthetic values and medians reproduced with zero absolute error under a 1e−7 tolerance. On the same arrays the independent implementation agreed with the historical scorer to 8.33e−17. The largest processed component recombination error was 4.13e−11 µV or less. The human column is an existing development aggregate, read back without reprocessing.

| Full montage | Saved reference | Original C | BG2 + C | Paired BG2 minus original, 95% interval |
|---|---:|---:|---:|---:|
| Scalp contrast, dB | 0.48745 | 3.55582 | 2.27744 | −1.713 [−1.997, −0.897] |
| Mean absolute correlation | 0.07423 | 0.08124 | 0.06934 | −0.00937 [−0.01270, −0.00789] |
| Aligned minus shifted | 0.05472 | 0.05289 | 0.03993 | −0.01024 [−0.01295, −0.00521] |
| Residual aligned minus shifted | 0.05333 | 0.04756 | 0.03435 | −0.01321 [−0.01486, −0.00725] |
| A contrast, dB | N/A | 3.220 | 1.884 | −1.199 [−1.703, −0.567] |
| C change minus A change, dB | N/A | — | — | −0.230 [−1.400, +0.302] |

The last column takes differences within each anatomy before the median. Its values can differ from subtracting the displayed medians. The historical A/C interaction is inconclusive. Every scalp subset showed the same direction, with residual losses from 0.01175 to 0.01345. The original absolute residual gap was 0.00576 and grew to 0.01897. The BG2 contrast gap narrowed to +1.790 dB. Both exceed the locked limits.

![Full-montage results and reference tolerance rectangle](tradeoff.png)

The rectangle shows two scalar limits only. Error bars show synthetic anatomy uncertainty. The axes use the one-second assay throughout.

## Mechanism

**Power.** The historical metric is the median per-trial 10 log10 ratio of total scalp power at samples 95–105 to samples 20–59, zero-based. The event-only power was identical at scalp and depth. Median across heads of mean scalp power rose from 52.39 to 63.55 µV² at the center and from 20.25 to 36.24 µV² before it. Comparing log mean powers within each run gave +0.88 dB at the center and +2.68 dB before it. The locked contrast summarizes trial ratios directly, which explains the difference from the auxiliary log-power estimate. Center interference changed by −1.16 µV² [−5.90, +4.78]. No gain or window normalization was applied to contrast.

At a common depth contact selected from original C, median center background power fell from 7,259 to 1,440 µV² and pre-event background fell from 2,062 to 1,373 µV². The paired fixed-contact contrast change was −0.59 dB [−1.06, +0.36]. The locked depth score independently selects the strongest contact at time zero in each mixture.

**Trial identity.** The historical aligned residual term fell by 0.00958 [−0.01256, −0.00661]. The shifted term rose by 0.00208 [0.00064, 0.00528]. The ordinary shifted correlation change was inconclusive at −0.00206 [−0.00430, +0.00507]. The loss using 12 derangements was 0.01044 [0.00903, 0.01478]. The event-only residual difference was unchanged. Background-only residual pairing fell by 0.01100 [0.00601, 0.01600].

Removing original regional packets lowered residual pairing by 0.01721 [0.00540, 0.02162]. Removing BG2 recurrence changed it by −0.00151 [−0.00483, +0.00173]. Removing BG2's common regional drive changed it by −0.00212 [−0.00676, +0.00168]. These perturbations test different source mixtures and their effects can interact.

## Randomized corpus cross-check

The portable manifest and all 400 shard hashes matched. It describes 12,800 distinct parents, 102,400 windows per arm, 51,200 positive and 51,200 negative windows. There are 3,000 extra injections in two-event clusters, giving 54,200 unique injections shared across A/C. Only eight windows per arm are materialized in V000-P03. The original full-corpus audit reported zero target projections on all negatives. Here we verified every negative's empty event list and equal A/C hashes, then directly checked zero scalp and depth projections in the 4,032 development negatives and representative replays. Historical validation and test waveforms stayed closed.

Both arms' exported components matched exactly. The six representative parent replays included regenerated shards V002 and V061 from the earlier V000–V061 correction. The clustered fixture V061-P39 also passed. V019-P41-B1 retained the C peak at sample 39 of 400, or 0.195 s. Its native support [720, 949] fits within the crop starting at 665. We retained the original boundary policy. Requiring over 50 ms of support margin left 3,905 of 4,032 positive windows and changed the C contrast effect from −0.865 to −0.866 dB.

The development factorial used every parent of V000–V023. We reconstructed the original source process on the corpus geometry, with the same noise, artifacts, timings, crops and A/C projections as BG2. This is a transplant of the historical background model with independent streams 720 and 701. The exact historical model is tested separately above. Native blocks are 19 × 2,000 float64 samples in µV at 500 Hz. A common average, fourth-order zero-phase 0.5–45 Hz filter, 2/5 polyphase resampling and common crop produce 19 × 400 samples. The 2 s contrast is 10 log10(1 + event power / background power) over ±50 ms about each processed event maximum. Pairing instead uses one-second epochs extracted around the scheduled center before applying the historical filter. Neither corpus diagnostic is scored against human aggregates.

| Development diagnostic | Original background | BG2 | Paired change, 95% interval |
|---|---:|---:|---:|
| C local contrast, dB | 1.907 | 1.042 | −0.865 [−0.920, −0.811] |
| A local contrast, dB | 1.589 | 0.868 | −0.721 [−0.796, −0.652] |
| C local event power, µV² | 30.18 | 30.18 | 0 |
| C local background power, µV² | 95.80 | 168.18 | +72.39 [63.24, 82.68] |
| Residual pairing, all positives | 0.08582 | 0.06315 | −0.02268 [−0.02618, −0.01939] |
| Residual pairing, target-free | 0.08188 | 0.05747 | −0.02441 [−0.02801, −0.02100] |
| Residual pairing, within parent | 0.03499 | 0.02036 | −0.01464 [−0.01634, −0.01300] |
| Residual pairing, matched mismatches | 0.09015 | 0.06720 | −0.02295 [−0.02632, −0.01978] |
| Both backgrounds exchanged | 0.08536 | 0.06295 | −0.02241 [−0.02557, −0.01929] |
| Depth background alone exchanged | 0.01782 | 0.01469 | −0.00313 [−0.00484, −0.00137] |

The randomized C minus A interaction was −0.144 dB [−0.185, −0.104]. Both arms lost contrast. The magnitude differed under this local metric. The mismatches used 12 permutations of 4,032 trials, giving 48,384 valid pairings within anatomy, simulated state, strength and slot, excluding siblings. The aligned residual term fell by 0.02223 and the mismatched term rose by 0.00072. Moving the two backgrounds together preserved most of the loss. Breaking their shared realization largely removed it. These exchanges are diagnostic only. The presence of substantial pairing without an injection limits interpretation of this statistic as event-specific information.

| Stratum | Windows | Heads | Residual change [95% interval] |
|---|---:|---:|---:|
| Weak / stronger | 2,012 / 2,020 | 24 / 24 | −0.0226 [−0.0261, −0.0191] / −0.0233 [−0.0270, −0.0198] |
| Isolated / clustered | 3,792 / 240 | 24 / 24 | −0.0225 [−0.0256, −0.0195] / −0.0189 [−0.0242, −0.0142] |
| Clean / artifact | 1,008 / 3,024 | 24 / 24 | −0.0264 [−0.0299, −0.0230] / −0.0216 [−0.0250, −0.0185] |
| Awake / sleep / transition | 1,008 / 2,016 / 1,008 | 24 each | −0.0264 [−0.0299, −0.0230] / −0.0211 [−0.0253, −0.0171] / −0.0206 [−0.0235, −0.0177] |
| Deep / superficial | 3,024 / 1,008 | 18 / 6 | −0.0247 [−0.0287, −0.0208] / −0.0166 [−0.0198, −0.0127] |

Weak means ≤1 dB using the average background power of the two arms. Deep means radial fraction below 0.55. State and nuisance schedules overlap, including identical clean and awake groups. The subgroup results are descriptive. No single subgroup explains the direction. [All strata and intervals](cohort.json)

## One frozen intervention

Before generating 20 fresh geometries we locked a single substitution. BG2's recurrent bursts were replaced with the original regional packets at the same total source energy across 11 sources and 32 seconds. The source multipliers ranged from 0.506 to 0.629. The intervention uses two to five regional packets per second in place of BG2's three to eleven bursts per region per 32 seconds. It applies no sensor gains. New heads had 16 contacts on two shafts and 32 events each. The seed and geometry ledger is in [confirmation.json](confirmation.json). The 2,326 rejected proposals include placement and shaft constraints. No scored heads were excluded.

| Fresh full montage | Original C | BG2 + C | Packet replacement |
|---|---:|---:|---:|
| Scalp contrast, dB | 3.911 | 2.296 | 2.452 |
| Mean absolute correlation | 0.10809 | 0.08715 | 0.08680 |
| Aligned minus shifted | 0.08153 | 0.05490 | 0.05538 |
| Residual difference | 0.07376 | 0.04800 | 0.05321 |

The packet change increased residual difference by 0.00342 [0.00167, 0.00664]. The aligned change was +0.00141 [−0.00071, +0.00320] and the shifted change was −0.00246 [−0.00429, +0.00009]. The scalp contrast change was +0.066 dB [−0.0004, +0.207]. For the locked endpoint, positive means a smaller absolute gap on each head. The paired improvement was −0.00049 [−0.00333, +0.00167] for residual pairing and −0.066 dB [−0.207, +0.0004] for contrast. A close overall median can conceal larger errors on individual geometries.

Median background power moved +3.5% at the scalp center and −1.0% before the event. Depth moved +145.7% and −38.1%. The 10% tolerance failed. Equal source energy did not preserve projected power or its distribution in time. The largest remaining uncertainty is how much of the pairing change comes from the distribution of activity across contacts versus its timing within the event window. The frozen substitution changed both.

![Paired change in each anatomy](paired_changes.png)

## Gate and reproducibility

The full and matched checks require absolute gaps ≤0.015 for mean correlation, ≤0.010 for each pairing difference and ≤1 dB for contrast. The residual lower bound must be positive, weak contrast ≤1 dB and at least five of seven normalized distances ≤1.5. Historical R and BG2 retained the archived weak value 0.410 dB. The fixed weak control on fresh heads gave 0.437 dB. All residual lower bounds were positive.

| Cohort | Arm | Full scalar passes | Full joint | Matched scalar passes | Matched joint | Gate |
|---|---|---:|---:|---:|---:|---|
| Historical | Original C | 3/4 | 4/7 | 3/4 | 4/7 | Fail |
| Historical | BG2 + C | 1/4 | 4/7 | 3/4 | 5/7 | Fail |
| Fresh | Original C | 0/4 | 2 + 3 unknown | 0/4 | 4/7 | Fail |
| Fresh | BG2 + C | 3/4 | 3 + 3 unknown | 3/4 | 5 + 1 unknown | Fail |
| Fresh | Packets | 3/4 | 4 + 2 unknown | 2/4 | 5 + 1 unknown | Fail |

The synthetic population already has 32 epochs and 14 bipolar channels, so the historical matched computation uses identical signals with different reference aggregates. The 40 seed-713 draws permute this same population. The matched residual reference is 0.04077 versus 0.05333 full. Under those permutations the fresh candidate's matched residual is 0.04892, within tolerance, while contrast still fails. Historical normalized distances were read back. Fresh distances are bounded using the triangle inequality with archived normalized Wasserstein distances and synthetic-to-synthetic distances. Unknown intervals cross 1.5. Exact human distributions are unavailable under this scope. The [complete scorecard](scorecard.csv) lists all checks and bounds, including the supplementary permutations.

All intervals use 10,000 anatomy resamples with seed 42. We retained all trials and conditions per head, using medians for historical and fresh assays and means for the randomized corpus. Historical scoring used 512 Hz input, a fourth-order zero-phase 1.5–30 Hz filter, 200 Hz output, scalp average reference and adjacent bipolar depth contacts. Correlations standardize within each epoch before pooling and taking absolute values. Opposite-parity templates are subtracted for residuals, with the shift applied on the trial axis inside each parity. No sample wraps between epoch edges. Synthetic intervals do not capture human uncertainty.

Branch `research/synthetic-generation-round3` began at `9fcfd102d7d379da1a795047f1bc0234b16f9f45`. [Replay commands](../../experiments/synthetic_generation_round3/README.md) · [Plan](../../experiments/synthetic_generation_round3/plan.json) · [Input lock](input_lock.json) · [Candidate lock](candidate_lock.json) · [Run log](run_log.jsonl) · [Run manifest](run_manifest.json). Verification took 3.0 seconds, the historical run 114.1 seconds, the corpus comparison 168.3 seconds and confirmation 180.8 seconds, with parallel overlap. The report files occupy about 1.4 MB and the resumable checkpoints 359,302 bytes. The initial regression fixture assumed P41 contained a cluster. The corrected P39 fixture passed. No simulation or scoring changes followed confirmation. The experiments used no new human signals, individual human measurements, training or real-background donors. Independent human validation and any benefit for a human decoder remain untested.
