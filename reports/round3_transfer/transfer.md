# Scalp EEG transfer on ds004752

## Primary outcome

**Neither synthetic pretraining arm met the replication criterion.** Keep the existing decoder. The paired simulator also failed its development gate.

The primary outcome is equally weighted participant-mean balanced accuracy across 2,837 held-out trials. The three-class chance level is 33.33%. The ensemble averages probabilities from seeds 11, 22 and 33. The prespecified rule requires at least two percentage points over both H0 and H1, positive lower bounds on both paired 95% intervals and positive differences in both sensitivity checks. The threshold is a research decision criterion.

| Arm | 11 | 22 | 33 | Ensemble [95%] | Macro-F1 | 6 precision | 6 recall | Brier | ECE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| H0 | 34.79 | 34.75 | 33.84 | 35.61 [33.18, 37.99] | 32.33 | 29.59 | 16.20 | 0.664 | 4.96 |
| H1 | 34.61 | 37.11 | 33.19 | 36.72 [34.77, 38.69] | 34.97 | 32.51 | 20.60 | 0.664 | 4.55 |
| S1 | 35.71 | 37.08 | 34.35 | 37.00 [35.22, 38.80] | 35.26 | 32.18 | 21.10 | 0.664 | 4.57 |
| S2 | 35.33 | 37.27 | 33.67 | 36.41 [34.43, 38.48] | 34.54 | 32.19 | 20.36 | 0.664 | 4.48 |
| S3 | 33.63 | 34.83 | 35.41 | 35.53 [34.56, 36.63] | 26.81 | 15.93 | 3.96 | 0.663 | 6.05 |
| S1large | 35.39 | 37.29 | 33.91 | 36.76 [34.81, 38.84] | 34.76 | 31.23 | 20.45 | 0.664 | 4.83 |
| surrogate | 35.18 | 37.45 | 34.29 | 37.35 [35.61, 39.19] | 35.52 | 32.87 | 20.99 | 0.663 | 5.02 |
| Hhalf | 34.65 | 36.48 | 34.23 | 36.98 [35.24, 38.72] | 35.40 | 32.93 | 20.88 | 0.664 | 4.22 |

Scores are percentages except for multiclass Brier loss. ECE is mean participant top-label calibration error using ten fixed bins. When a participant never predicts six letters, precision is set to zero. The per-participant files include the number of six-letter predictions.

## Paired comparisons

Gains are in percentage points. The bootstrap uses 10,000 resamples of the 14 participants with seed 42. For each draw, all arms use the same people and the same held-out trials.

| Arm | Control | Gain [95%] | Wins / ties / losses |
| --- | --- | --- | --- |
| S1 | H0 | +1.40 [-0.27, 3.16] | 7 / 1 / 6 |
| S1 | H1 | +0.28 [-0.97, 1.61] | 8 / 0 / 6 |
| S2 | H0 | +0.80 [-0.92, 2.70] | 9 / 0 / 5 |
| S2 | H1 | -0.31 [-1.29, 0.60] | 6 / 0 / 8 |
| S3 | H0 | -0.08 [-1.97, 1.82] | 7 / 0 / 7 |
| S3 | H1 | -1.19 [-3.02, 0.64] | 6 / 0 / 8 |
| S1large | H0 | +1.15 [-0.28, 2.76] | 7 / 1 / 6 |
| S1large | H1 | +0.04 [-1.02, 1.15] | 7 / 0 / 7 |
| surrogate | H0 | +1.74 [0.39, 3.14] | 10 / 0 / 4 |
| surrogate | H1 | +0.63 [-0.92, 2.10] | 9 / 0 / 5 |
| H1 | H0 | +1.11 [-0.89, 3.46] | 8 / 0 / 6 |
| S2 | Hhalf | -0.57 [-1.81, 0.64] | 5 / 0 / 9 |

## Labeled trial budgets

| Budget | H0 | H1 | S1 | S2 | S1 − H0 | S1 − H1 | S2 − H0 | S2 − H1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 25% | 34.26 | 33.43 | 34.66 | 34.75 | +0.39 [-0.89, 1.78] | +1.23 [0.41, 2.22] | +0.48 [-0.68, 1.89] | +1.32 [0.45, 2.15] |
| 50% | 35.04 | 34.32 | 34.83 | 34.87 | -0.22 [-1.21, 0.83] | +0.50 [-0.43, 1.41] | -0.18 [-1.11, 0.85] | +0.54 [-0.40, 1.52] |
| 100% | 35.61 | 36.72 | 37.00 | 36.41 | +1.40 [-0.27, 3.16] | +0.28 [-0.97, 1.61] | +0.80 [-0.92, 2.70] | -0.31 [-1.29, 0.60] |

The 25% subset is inside the 50% subset. Labels are stratified inside each training fold. Human SSL always has access to the same unlabeled training-fold pool. At every budget, the test trials are identical.

## Sensitivity and separate tasks

| Evaluation | Trials | H0 | H1 | S1 | S2 |
| --- | --- | --- | --- | --- | --- |
| Complete sessions | 2837 | 35.82 | 35.86 | 36.50 | 35.76 |
| Post-error removed | 2572 | 36.27 | 37.06 | 36.48 | 36.49 |
| Within-session shuffle | 2837 | 34.38 | 32.74 | 33.35 | 33.72 |
| Without 1–4 Hz | 2837 | 34.64 | — | 35.29 | — |
| Without 30–45 Hz | 2837 | 35.59 | — | 36.38 | — |
| 4 vs 6 or 8 | 2837 | 52.75 | 53.07 | 52.44 | 52.72 |
| 4 vs 8 | 1994 | 55.29 | 53.66 | 54.46 | 53.89 |
| 6 vs 8 | 1675 | 50.30 | 50.99 | 49.38 | 50.99 |
| 4 vs 6 | 2005 | 53.16 | 51.86 | 52.40 | 51.71 |
| Held-out person | 2837 | 37.04 | 36.72 | 36.60 | 36.16 |

The complete-session check uses 66 held-out sessions. Only sub-04 and sub-09 required new folds. All participants had previously informed decoder development.

The binary tasks have 50% chance and use separately trained heads. The held-out-person test fits on the other 13 participants with no target-person calibration. The post-error check removes 265 historically flagged trials before SSL, fitting and scoring. One within-session shuffle (42001) checks the pipeline and is insufficient for a permutation p-value. Band removal is a sensitivity analysis. It cannot establish that a signal came from eyes or muscle.

| Task | S1 − H0 | S1 − H1 | S2 − H0 | S2 − H1 |
| --- | --- | --- | --- | --- |
| session | +0.68 [-0.56, 1.98] | +0.64 [-0.35, 1.77] | -0.06 [-1.19, 0.97] | -0.10 [-0.84, 0.66] |
| posterror | +0.20 [-1.04, 1.56] | -0.58 [-1.56, 0.46] | +0.22 [-1.23, 1.54] | -0.57 [-1.57, 0.35] |
| lopo | -0.44 [-1.15, 0.31] | -0.11 [-1.15, 0.87] | -0.88 [-1.69, -0.13] | -0.56 [-1.33, 0.20] |

## Per-participant results

| Participant | H0 | H1 | S1 | S2 | S1 − H0 | S2 − H0 |
| --- | --- | --- | --- | --- | --- | --- |
| sub-01 | 36.83 | 34.87 | 39.52 | 37.72 | +2.69 | +0.89 |
| sub-02 | 42.73 | 43.65 | 42.56 | 43.26 | -0.17 | +0.54 |
| sub-03 | 30.64 | 31.99 | 33.64 | 32.66 | +3.00 | +2.02 |
| sub-04 | 28.46 | 38.62 | 35.15 | 33.99 | +6.69 | +5.52 |
| sub-05 | 30.64 | 31.82 | 36.88 | 32.46 | +6.25 | +1.82 |
| sub-06 | 42.50 | 41.53 | 43.02 | 43.10 | +0.52 | +0.60 |
| sub-07 | 34.24 | 35.46 | 33.87 | 32.75 | -0.37 | -1.49 |
| sub-08 | 39.37 | 40.77 | 39.37 | 40.24 | -0.00 | +0.87 |
| sub-09 | 28.31 | 39.29 | 35.67 | 38.14 | +7.36 | +9.83 |
| sub-11 | 38.55 | 35.52 | 36.65 | 33.79 | -1.90 | -4.76 |
| sub-12 | 37.24 | 35.98 | 37.17 | 36.04 | -0.07 | -1.19 |
| sub-13 | 38.01 | 39.07 | 39.42 | 39.06 | +1.41 | +1.04 |
| sub-14 | 37.61 | 34.79 | 35.18 | 36.40 | -2.43 | -1.22 |
| sub-15 | 33.40 | 30.72 | 29.95 | 30.15 | -3.45 | -3.25 |

![Transfer comparisons](transfer.png)

![Held-out confusion matrices](confusion.png)

## Training and calibration

| Arm | Epoch 1 | Epoch 6 | Six-letter predictions |
| --- | --- | --- | --- |
| H0 | 1.125 | 1.067 | 512 |
| H1 | 1.111 | 1.070 | 587 |
| S1 | 1.112 | 1.069 | 584 |
| S2 | 1.112 | 1.069 | 578 |
| S3 | 1.102 | 1.090 | 129 |
| S1large | 1.112 | 1.068 | 582 |
| surrogate | 1.112 | 1.068 | 575 |
| Hhalf | 1.112 | 1.069 | 589 |

Training loss is the mean of the six-epoch weighted cross-entropy curves over the 216 fold–seed jobs. The 1,779-parameter decoder takes two 1 s windows per trial. The encoder averages its two 96-dimensional outputs before the three-class head. Training uses Adam at 0.001, batches of up to 32 and inverse-frequency weights. S3 trains only the 291-parameter head. All models use the final epoch. No augmentation or post-hoc probability calibration was used.

The SSL objective masks 200 ms across six channels. The linear reconstruction head is discarded. H1 uses 576 real draws, S1 uses 576 draws from 480 synthetic windows, and S2 uses 288 real and 288 synthetic draws. Hhalf matches S2’s real exposure. S1large draws 576 of 1,920 available windows. The phase control preserves individual Fourier magnitudes while disrupting channel relationships. The shared synthetic initializations use the frozen propagation model. No synthetic event or workload labels entered training.

The synthetic holdout comprised two separate virtual anatomies and 64 windows. The mean masked MSE across seeds was 1.355 for S1, 1.207 for S1large and 1.370 for the phase control, against 1.368 with zero prediction. This diagnostic measures reconstruction of masks only. On 448 training-only human windows versus 480 synthetic windows, median RMS was 6.07 vs 5.51 µV. Mean absolute off-diagonal channel correlation was 0.269 vs 0.363. Alpha power fraction was 0.197 vs 0.129. The center-to-early contrast was −0.71 vs +3.23 dB. Human maintenance-window centers have no corresponding spike annotation.

## Historical context and limits

The saved 43.60% five-band model reproduced all 2,837 historical predictions. The previous spatial model scored 43.45% and the previous EEGNet ensemble 41.78%. The old slow frontal proxy scored 44.26%, posterior proxy 37.82%, and the muscle proxy 35.40%. Without frontal electrodes the original scored 40.57%. These results make a non-neural contribution plausible. The current network uses six common-average scalp electrodes, selected for coverage, and separate 1 s windows cropped before filtering from 4–6 s. The historical pipeline used linked ears and a broader montage. H0 and H1 are the matched controls.

The [Boran study](https://pmc.ncbi.nlm.nih.gov/articles/PMC6436923/) motivates the binary contrast. Its hippocampal neuronal pseudopopulation result is a different modality and endpoint. No patient in this study is an untouched external test case. Patients 04, 05, 06, 08 and 09 informed the simulator background benchmark. Patients 01, 02, 03, 07 and 12 were previously inspected. All 14 informed decoder development. The data support exploratory transfer comparisons only.

## Execution

| Stage | Jobs | Summed worker hours |
| --- | --- | --- |
| lopo | 42 | 2.66 |
| primary | 216 | 3.40 |
| sensitivity | 216 | 4.16 |
| session | 12 | 0.02 |

All 405,348 per-seed trial predictions passed key, label, probability and overlap checks. The run logged 9,720 supervised fits, with 0 infeasible subsets. Summed worker time includes contention. It is not wall-clock duration. The CPU host used Python 3.12.12, PyTorch 2.16.0, MNE 1.13.2 and scikit-learn 1.10.0. The original simulator passed 25 tests, the separate decoder passed 41 and the transfer suite passed 8.

See the [reproduction guide](../../experiments/synthetic_transfer/README.md), [locked plan](../../experiments/synthetic_transfer/plan.json), [source hashes](plan_lock.json), [data lineage](provenance.json), [trial probabilities](predictions.csv.gz), [learning curves](learning_curves.jsonl.gz), [scores](scores.csv), [paired intervals](paired.csv), [participant metrics](per_participant.csv), [session metrics](per_session.csv), and [simulator report](physiology.md).

## Interpretation and next experiment

S1 and the phase control assigned the same class on 92.63% of trials. Their mean absolute difference in class probabilities was 0.0045. The phase control scored 37.35% against 37.00% for S1. This leaves little evidence that the simulator’s multichannel timing drove the observed gain. Larger synthetic pools lowered masked reconstruction error while leaving downstream performance essentially unchanged. The fixed number of updates limits what this says about larger training budgets.

Of 843 six-letter trials, S1 predicted six on 197, four on 389 and eight on 257. All trainable encoders ended near 1.07 cross-entropy, close to 1.10 for uniform predictions. The weak six-letter recall and the gap to the earlier EEGNet make an undertrained or weak downstream representation plausible. The contrast and spectral differences also support a domain mismatch. The current experiment cannot isolate one cause.

**One next experiment.** On a fresh human cohort with the same task, repeat H0, H1, S1 and the phase control with the same six-channel input and an identical longer fine-tuning budget selected exclusively in inner training sessions. Use the earlier EEGNet’s 100-epoch cap and patience of 12 for all arms. Freeze the simulation and SSL settings. This tests whether stronger real-only learning exposes a reproducible synthetic advantage or removes it.

## Completion status

| Activity | Status |
| --- | --- |
| Original and Round 3 audit | Complete. Original predictions reproduced. Saved Round 3 results verified. |
| Primary, budgets, session, post-error, shuffles, band checks, binary and held-out-person tasks | Complete. |
| Propagation, pulse, regional activity, weak cases and contact geometry | Complete. Regional candidate failed the joint gate. |
| Seven-contact minimum in geometry pilot | Failed count matching. Repeated with at least eight contacts per shaft. |
| Independent human physiology | Deferred. Metadata only. No reviewed compatible event set established. |
| Supervised paired predictions and regression baselines | Gated. No models fitted. |
| Patient-specific calibration, contrastive objectives, synthetic workload classification | Unrun. No target-person adaptation and no synthetic workload labels. |

The simulator base is `41e23238cb2500853dfc04eab663ca3eea53ec7e`. The locked design is in `deb7cd9`, the physiology decision in `977826e` and the primary and session snapshot in `7262d90`. The separate decoder’s train.py matches `23308e5c1d905091be00f21a7f112abeb6062d34`. Local Round 3 scripts have no Git revision, so their exact hashes are recorded in provenance. The six-epoch pilot and six common channels were fixed before scoring. No post-score changes were made to the training code or the original simulator.
