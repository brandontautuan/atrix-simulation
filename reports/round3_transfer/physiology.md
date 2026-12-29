# Trial-specific scalp and depth coupling

**Decision. Keep supervised paired transfer gated.** The regional mechanism improved event-specific alignment in the development cohort. It failed the joint realism gate under both the full and count-matched protocols. No independent human signal or paired decoder was used.

## Data and estimator

The human development comparison uses 1,037 interictal events across five networks in patients 03–06 of [Koessler nm000513 v1.0.1](https://nemar.org/dataset/nm000513?v=v1.0.1). These patients informed earlier simulator work. Patient 03 has two networks. The simulator uses five anatomies, three seed groups (41001, 42001, 43001), 32 events per recording and four matched scalp montages. All averages give equal weight to people or virtual anatomies. The 200 Hz signals use the original 1.5–30 Hz filter, scalp average reference, bipolar depth contacts and one-second peak-centered epochs. The human and simulation inputs were checked against the Round 2 benchmark. All 24 original, propagation, folded and background metric comparisons passed the reproduction check.

The statistic standardizes each channel within each event, pools time and events, calculates signed cross-channel correlations, then averages their magnitudes. The shifted control rolls depth events by one within each network. Twelve seeded derangements use no fixed points. Templates are estimated on alternating events and applied only to the other half, then the halves are exchanged. Residuals are standardized again. Template-only correlation measures similarity between average waveforms, with different denominators from the intact statistic. It cannot be subtracted from the intact correlation as a fraction of information.

## Full montage results

| Condition | Aligned | Shifted | Deranged | Aligned − shifted | Residual difference | Scalp contrast (dB) |
|---|---:|---:|---:|---:|---:|---:|
| Human | .0742 | .022 | .019 | .0547 | .0533 | .49 |
| Original | .1565 | .150 | .148 | .0104 | .0178 | 6.70 |
| Propagation | .0795 | .063 | .062 | .0173 | .0222 | 3.30 |
| Background control | .1354 | .131 | .130 | .0068 | .0140 | 4.82 |
| Folded patch | .0480 | .037 | .035 | .0107 | .0100 | .10 |
| Phase control | .0290 | .029 | .029 | ≈0 | −.0004 | −.11 |
| Variable pulse | .0752 | .037 | .035 | .0384 | .0334 | 3.67 |
| Regional | .0812 | .030 | .028 | .0529 | .0476 | 3.56 |
| Variable shafts | .0876 | .030 | .028 | .0566 | .0522 | 3.51 |
| Weak visibility | .0592 | .027 | .027 | .0302 | .0299 | .41 |
| Mixed visibility | .063 | .028 | .028 | .033 | .032 | 1.41 |

The medians of paired differences can differ from differences of the displayed medians. The original event template had a depth energy ratio of 0.648, falling to 0.308 under propagation and 0.062 with regional activity. The human value was 0.136. The propagation template alone produced 0.329 mean absolute correlation, compared with 0.236 for humans and 0.165 for the regional model. The underlying problem was repeated timing and polarity plus insufficient trial-specific shared activity. The residual comparison still favors the regional mechanism, so template variation alone does not explain the whole change.

The regional-minus-propagation paired improvement had a 95% anatomy bootstrap interval of **0.0137–0.0405** for the shift difference and **0.0169–0.0395** for the residual difference. Regional residual difference was 0.0476 (0.0416–0.0550), versus 0.0533 (0.0495–0.0606) for the human development patients. These intervals use 10,000 resamples with seed 42. Four people and five virtual anatomies give limited uncertainty resolution. The phase control destroys correspondence and shows a near-zero pairing difference. It is a diagnostic control only.

![Aligned, shifted and residual coupling](coupling.png)

## Changes to the forward simulation

The variable-pulse arm preserves the propagation schedule, randomized recruitment and delays. It varies the Gaussian spike width (7–19 ms standard deviation), slow-component delay (45–105 ms), tail weight (0.15–0.55), lognormal amplitude dispersion (0.35 log units), dipole orientation (55° cone) and net polarity. The regional arm adds two to five localized, independently phased packets per trial at 9–18 Hz, 35–100 nA·m, with 90–200 ms envelope standard deviations. These are exploratory ranges. The same latent source matrix drives both modalities through separate existing gains. Sensor errors and ongoing background remain separate. No depth waveform is inserted into the scalp signal.

The shaft ablation uses two to four trajectories, 4–6 mm nominal spacing and 8–9 contacts per shaft. The first implementation allowed seven contacts and could not draw 14 bipolar channels in one anatomy. I reran the geometry ablation with the eight-contact minimum. The five resulting bipolar counts were 30, 29, 31, 14 and 29. The weak condition uses opposing banks and the existing folded-recruitment background. The mixed condition applies opposition with probability 0.5. Both retain the same regional mechanism. Their contrast improvements come with smaller pairing differences. These comparisons use simplified spherical scalp geometry and a homogeneous local depth model. No patient-specific conductivity, cortical mesh or actual implant trajectory was fitted.

![Joint physiology](realism.png)

## Count matching and gate

The historical 40-draw procedure samples 32 events and 14 bipolar contacts within each network with seed 713. It averages networks within people and takes medians across patients then draws. Human shift loss was **0.0489** after matching, with residual difference **0.0409**. Human peak and width shifted from 1,005 µV and 23.75 ms to 333 µV and 55.63 ms. Regional values were 220 µV and 30 ms. The regional depth correlation was 0.163 against 0.104 full and 0.118 matched. Depth covariance was 323 µV² against 656 µV² full and 731 µV² matched. The theta fraction was 0.160 against 0.297 full and 0.298 matched. Extra shafts improved correlation but lowered covariance to 58 µV² full and 52 µV² matched. These quantities are sensitive to contact coverage.

The [gate](gate_lock.json) freezes the regional candidate after development and before any independent signal check. It requires both full and matched analyses to meet the pairing and contrast bounds, a positive residual lower interval, a weak-visibility case and at least five of seven joint distribution checks. Only four passed in either analysis. Against the full development cohort, the largest normalized discrepancies were depth correlation (5.28 times the median real-to-real difference), depth peak (3.13) and theta fraction (2.48). The residual pairing criterion passed. The scalp contrast gap of 3.07 dB failed the 1 dB tolerance. The [decision record](gate_result.json) preserves both failures.

## External eligibility

The [Michigan release](https://nemar.org/dataset/nm000444?v=v1.0.7) is CC BY-NC-SA 4.0. The [screen](external_screen.json) verified the publisher manifest and file hashes for one recording per person. Four files had paired scalp and SEEG channels, all six selected scalp positions and a shared 4,096 Hz file clock. Two had automatic XLSpike marks, two had none. The event definitions mix detector output and clinical comments. There was no documented blinded peak review comparable to the Koessler benchmark. The metadata established a common clock but did not verify sample-level synchrony. No external signal samples were downloaded or scored.

[Shi et al., nm000456 v1.0.1](https://www.nemar.org/dataset/nm000456?v=v1.0.1) is a potential independent research-only source with 13 paired monitoring patients. Its seizure and monitoring labels would require separate blinded interictal peak adjudication, patient overlap screening and waveform-level timing checks. It has not been used to choose the candidate. Both sources remain outside any commercial pipeline. The primary data and code lineage is in [provenance](provenance.json).

The next simulator priority is regional background and implant sampling that preserve depth covariance and a realistic range of weak and strong scalp responses. A matching median correlation alone cannot establish useful paired supervision. No clinical detection, prediction or reconstruction claim follows from these retrospective events.
