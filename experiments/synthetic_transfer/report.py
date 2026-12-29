"""Format the fixed comparisons from exported scores and bootstrap intervals."""

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
from audit import REPORT

MAIN = ["H0", "H1", "S1", "S2"]
ARMS = [*MAIN, "S3", "S1large", "surrogate", "Hhalf"]


def pc(x):
    return f"{x * 100:.2f}"


def gain(row):
    return f"{row.gain * 100:+.2f} [{pc(row.lo)}, {pc(row.hi)}]"


def table(headers, rows):
    return "\n".join(
        [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
            *["| " + " | ".join(row) + " |" for row in rows],
        ]
    )


def document(folder=REPORT):
    scores = pd.read_csv(folder / "scores.csv")
    people = pd.read_csv(folder / "per_participant.csv")
    paired = pd.read_csv(folder / "paired.csv")
    scores = scores.set_index(["task", "fraction", "seed", "arm"]).sort_index()
    paired = paired.set_index(["task", "fraction", "seed", "arm", "control"]).sort_index()
    p = people.query('seed==0 and task=="primary" and fraction==1')
    p = p.pivot(index="subject", columns="arm", values="balanced_accuracy")
    loss = pd.read_csv(folder / "mean_loss.csv").set_index("arm")
    execution = json.loads((folder / "execution.json").read_text())
    complete = (folder / "adoption.json").exists()
    primary = scores.loc["primary", 1.0, 0]
    paragraphs = ["# Scalp EEG transfer on ds004752", "## Primary outcome"]
    if complete:
        decision = json.loads((folder / "adoption.json").read_text())
        passing = [arm for arm, result in decision.items() if result["replication"]]
        if passing:
            paragraphs.append(
                f"**{', '.join(passing)} met the prespecified criterion for independent replication.** "
                "The existing decoder remains in place. This is an exploratory cohort."
            )
        else:
            paragraphs.append(
                "**Neither synthetic pretraining arm met the replication criterion.** "
                "Keep the existing decoder. The paired simulator also failed its development gate."
            )
    else:
        paragraphs.append(
            "Both synthetic arms missed the primary threshold. The historical folds and complete-session holdouts are scored. "
            "The remaining controls are running."
        )
    paragraphs.append(
        "The primary outcome is equally weighted participant-mean balanced accuracy across 2,837 held-out trials. "
        "The three-class chance level is 33.33%. The ensemble averages probabilities from seeds 11, 22 and 33. "
        "The prespecified rule requires at least two percentage points over both H0 and H1, positive lower bounds "
        "on both paired 95% intervals and positive differences in both sensitivity checks. "
        "The threshold is a research decision criterion."
    )
    rows = []
    for arm in ARMS:
        r = primary.loc[arm]
        rows.append(
            [
                arm,
                *[
                    pc(scores.loc["primary", 1.0, seed, arm].balanced_accuracy)
                    for seed in [11, 22, 33]
                ],
                f"{pc(r.balanced_accuracy)} [{pc(r.lo)}, {pc(r.hi)}]",
                pc(r.macro_f1),
                pc(r.precision_6),
                pc(r.recall_6),
                f"{r.brier:.3f}",
                pc(r.ece10),
            ]
        )
    paragraphs.append(
        table(
            [
                "Arm",
                "11",
                "22",
                "33",
                "Ensemble [95%]",
                "Macro-F1",
                "6 precision",
                "6 recall",
                "Brier",
                "ECE",
            ],
            rows,
        )
    )
    paragraphs.append(
        "Scores are percentages except for multiclass Brier loss. ECE is mean participant top-label calibration error using ten fixed bins. "
        "When a participant never predicts six letters, precision is set to zero. "
        "The per-participant files include the number of six-letter predictions."
    )
    rows = []
    for arm in ["S1", "S2", "S3", "S1large", "surrogate", "H1"]:
        for control in ["H0", "H1"]:
            if arm == control:
                continue
            r = paired.loc["primary", 1.0, 0, arm, control]
            rows.append([arm, control, gain(r), f"{int(r.wins)} / {int(r.ties)} / {int(r.losses)}"])
    r = paired.loc["primary", 1.0, 0, "S2", "Hhalf"]
    rows.append(["S2", "Hhalf", gain(r), f"{int(r.wins)} / {int(r.ties)} / {int(r.losses)}"])
    paragraphs.extend(
        [
            "## Paired comparisons",
            (
                "Gains are in percentage points. The bootstrap uses 10,000 resamples of the 14 participants with seed 42. "
                "For each draw, all arms use the same people and the same held-out trials."
            ),
            table(["Arm", "Control", "Gain [95%]", "Wins / ties / losses"], rows),
        ]
    )
    rows = []
    for frac in [0.25, 0.5, 1.0]:
        r = [pc(scores.loc["primary", frac, 0, a].balanced_accuracy) for a in MAIN]
        diff = [
            gain(paired.loc["primary", frac, 0, a, b]) for a in ["S1", "S2"] for b in ["H0", "H1"]
        ]
        rows.append([f"{frac:.0%}", *r, *diff])
    paragraphs.extend(
        [
            "## Labeled trial budgets",
            table(["Budget", *MAIN, "S1 − H0", "S1 − H1", "S2 − H0", "S2 − H1"], rows),
            (
                "The 25% subset is inside the 50% subset. Labels are stratified inside each training fold. "
                "Human SSL always has access to the same unlabeled training-fold pool. "
                "At every budget, the test trials are identical."
            ),
        ]
    )
    tasks = [
        "session",
        "posterror",
        "shuffle",
        "without_delta",
        "without_high",
        "4v68",
        "4v8",
        "6v8",
        "4v6",
        "lopo",
    ]
    names = [
        "Complete sessions",
        "Post-error removed",
        "Within-session shuffle",
        "Without 1–4 Hz",
        "Without 30–45 Hz",
        "4 vs 6 or 8",
        "4 vs 8",
        "6 vs 8",
        "4 vs 6",
        "Held-out person",
    ]
    rows = []
    for task, name in zip(tasks, names, strict=True):
        if task not in scores.index.get_level_values(0):
            continue
        r = scores.loc[task, 1.0, 0]
        vals = [pc(r.loc[a].balanced_accuracy) if a in r.index else "—" for a in MAIN]
        rows.append([name, str(int(r.iloc[0].n)), *vals])
    paragraphs.extend(
        [
            "## Sensitivity and separate tasks",
            table(["Evaluation", "Trials", *MAIN], rows),
            (
                "The complete-session check uses 66 held-out sessions. Only sub-04 and sub-09 required new folds. "
                "All participants had previously informed decoder development. "
            ),
        ]
    )
    if complete:
        paragraphs.append(
            "The binary tasks have 50% chance and use separately trained heads. "
            "The held-out-person test fits on the other 13 participants with no target-person calibration. "
            "The post-error check removes 265 historically flagged trials before SSL, fitting and scoring. "
            "One within-session shuffle (42001) checks the pipeline and is insufficient for a permutation p-value. "
            "Band removal is a sensitivity analysis. It cannot establish that a signal came from eyes or muscle."
        )
    rows = []
    for task in ["session", "posterror", "lopo"] if complete else ["session"]:
        rows.append(
            [
                task,
                *[gain(paired.loc[task, 1.0, 0, a, b]) for a in ["S1", "S2"] for b in ["H0", "H1"]],
            ]
        )
    paragraphs.append(table(["Task", "S1 − H0", "S1 − H1", "S2 − H0", "S2 − H1"], rows))
    paragraphs.extend(
        [
            "## Per-participant results",
            table(
                ["Participant", *MAIN, "S1 − H0", "S2 − H0"],
                [
                    [
                        s,
                        *[pc(row[a]) for a in MAIN],
                        f"{100 * (row.S1 - row.H0):+.2f}",
                        f"{100 * (row.S2 - row.H0):+.2f}",
                    ]
                    for s, row in p.iterrows()
                ],
            ),
            "![Transfer comparisons](transfer.png)",
            "![Held-out confusion matrices](confusion.png)",
        ]
    )
    paragraphs.extend(
        [
            "## Training and calibration",
            table(
                ["Arm", "Epoch 1", "Epoch 6", "Six-letter predictions"],
                [
                    [
                        a,
                        f"{loss.loc[a, 'epoch1']:.3f}",
                        f"{loss.loc[a, 'epoch6']:.3f}",
                        str(int(np.asarray(ast.literal_eval(primary.loc[a, "cm"]))[:, 1].sum())),
                    ]
                    for a in ARMS
                ],
            ),
            (
                "Training loss is the mean of the six-epoch weighted cross-entropy curves over the 216 fold–seed jobs. "
                "The 1,779-parameter decoder takes two 1 s windows per trial. The encoder averages its two 96-dimensional "
                "outputs before the three-class head. Training uses Adam at 0.001, batches of up to 32 and inverse-frequency "
                "weights. S3 trains only the 291-parameter head. All models use the final epoch. No augmentation or post-hoc probability calibration was used."
            ),
        ]
    )
    paragraphs.append(
        "The SSL objective masks 200 ms across six channels. The linear reconstruction head is discarded. H1 uses 576 real draws, "
        "S1 uses 576 draws from 480 synthetic windows, and S2 uses 288 real and 288 synthetic draws. Hhalf matches S2’s real exposure. "
        "S1large draws 576 of 1,920 available windows. The phase control preserves individual Fourier magnitudes while disrupting channel relationships. "
        "The shared synthetic initializations use the frozen propagation model. No synthetic event or workload labels entered training."
    )
    paragraphs.append(
        "The synthetic holdout comprised two separate virtual anatomies and 64 windows. The mean masked MSE across seeds was 1.355 for S1, "
        "1.207 for S1large and 1.370 for the phase control, against 1.368 with zero prediction. This diagnostic measures reconstruction of masks only. "
        "On 448 training-only human windows versus 480 synthetic windows, median RMS was 6.07 vs 5.51 µV. "
        "Mean absolute off-diagonal channel correlation was 0.269 vs 0.363. Alpha power fraction was 0.197 vs 0.129. "
        "The center-to-early contrast was −0.71 vs +3.23 dB. Human maintenance-window centers have no corresponding spike annotation."
    )
    paragraphs.extend(
        [
            "## Historical context and limits",
            (
                "The saved 43.60% five-band model reproduced all 2,837 historical predictions. The previous spatial model scored 43.45% and the previous EEGNet ensemble 41.78%. "
                "The old slow frontal proxy scored 44.26%, posterior proxy 37.82%, and the muscle proxy 35.40%. "
                "Without frontal electrodes the original scored 40.57%. These results make a non-neural contribution plausible. "
                "The current network uses six common-average scalp electrodes, selected for coverage, and separate 1 s windows cropped before filtering from 4–6 s. "
                "The historical pipeline used linked ears and a broader montage. H0 and H1 are the matched controls."
            ),
            (
                "The [Boran study](https://pmc.ncbi.nlm.nih.gov/articles/PMC6436923/) motivates the binary contrast. Its hippocampal neuronal pseudopopulation result is a different modality and endpoint. "
                "No patient in this study is an untouched external test case. Patients 04, 05, 06, 08 and 09 informed the simulator background benchmark. "
                "Patients 01, 02, 03, 07 and 12 were previously inspected. All 14 informed decoder development. "
                "The data support exploratory transfer comparisons only."
            ),
        ]
    )
    stages = execution["stages"]
    paragraphs.extend(
        [
            "## Execution",
            table(
                ["Stage", "Jobs", "Summed worker hours"],
                [
                    [k, str(v["jobs"]), f"{v['summed_worker_seconds'] / 3600:.2f}"]
                    for k, v in stages.items()
                ],
            ),
            (
                f"All {execution['n_predictions']:,} per-seed trial predictions passed key, label, probability and overlap checks. "
                f"The run logged {execution['n_supervised_fits']:,} supervised fits, with {execution['infeasible']} infeasible subsets. "
                "Summed worker time includes contention. It is not wall-clock duration. "
                "The CPU host used Python 3.12.12, PyTorch 2.16.0, MNE 1.13.2 and scikit-learn 1.10.0. "
                "The original simulator passed 25 tests, the separate decoder passed 41 and the transfer suite passed 8."
            ),
            (
                "See the [reproduction guide](../../experiments/synthetic_transfer/README.md), [locked plan](../../experiments/synthetic_transfer/plan.json), "
                "[source hashes](plan_lock.json), [data lineage](provenance.json), [trial probabilities](predictions.csv.gz), "
                "[learning curves](learning_curves.jsonl.gz), [scores](scores.csv), [paired intervals](paired.csv), "
                "[participant metrics](per_participant.csv), [session metrics](per_session.csv), and [simulator report](physiology.md)."
            ),
        ]
    )
    if not complete:
        paragraphs.pop()
        paragraphs.append(
            "The [protocol](../../experiments/synthetic_transfer/plan.json) and [simulator report](physiology.md) document the fixed design. These primary results are preserved in the first results commit."
        )
    if complete:
        agreement = json.loads((folder / "control_agreement.json").read_text())
        phase = next(r for r in agreement if r["control"] == "surrogate")
        phase_score = primary.loc["surrogate", "balanced_accuracy"]
        s1 = primary.loc["S1", "balanced_accuracy"]
        cm = np.array(ast.literal_eval(primary.loc["S1", "cm"]))
        paragraphs.extend(
            [
                "## Interpretation and next experiment",
                (f"S1 and the phase control assigned the same class on {pc(phase['agreement'])}% of trials. "
                f"Their mean absolute difference in class probabilities was {phase['mean_absolute_probability_difference']:.4f}. "
                f"The phase control scored {pc(phase_score)}% against {pc(s1)}% for S1. "
                "This leaves little evidence that the simulator’s multichannel timing drove the observed gain. "
                "Larger synthetic pools lowered masked reconstruction error while leaving downstream performance essentially unchanged. "
                "The fixed number of updates limits what this says about larger training budgets."),
                (f"Of {cm[1].sum():,} six-letter trials, S1 predicted six on {cm[1, 1]}, four on {cm[1, 0]} and eight on {cm[1, 2]}. "
                "All trainable encoders ended near 1.07 cross-entropy, close to 1.10 for uniform predictions. "
                "The weak six-letter recall and the gap to the earlier EEGNet make an undertrained or weak downstream representation plausible. "
                "The contrast and spectral differences also support a domain mismatch. The current experiment cannot isolate one cause."),
                ("**One next experiment.** On a fresh human cohort with the same task, repeat H0, H1, S1 and the phase control with the same six-channel input and an identical longer fine-tuning budget selected exclusively in inner training sessions. "
                "Use the earlier EEGNet’s 100-epoch cap and patience of 12 for all arms. Freeze the simulation and SSL settings. "
                "This tests whether stronger real-only learning exposes a reproducible synthetic advantage or removes it."),
                "## Completion status",
                table(
                    ["Activity", "Status"],
                    [
                        [
                            "Original and Round 3 audit",
                            "Complete. Original predictions reproduced. Saved Round 3 results verified.",
                        ],
                        [
                            "Primary, budgets, session, post-error, shuffles, band checks, binary and held-out-person tasks",
                            "Complete.",
                        ],
                        [
                            "Propagation, pulse, regional activity, weak cases and contact geometry",
                            "Complete. Regional candidate failed the joint gate.",
                        ],
                        [
                            "Seven-contact minimum in geometry pilot",
                            "Failed count matching. Repeated with at least eight contacts per shaft.",
                        ],
                        [
                            "Independent human physiology",
                            "Deferred. Metadata only. No reviewed compatible event set established.",
                        ],
                        [
                            "Supervised paired predictions and regression baselines",
                            "Gated. No models fitted.",
                        ],
                        [
                            "Patient-specific calibration, contrastive objectives, synthetic workload classification",
                            "Unrun. No target-person adaptation and no synthetic workload labels.",
                        ],
                    ],
                ),
                ("The simulator base is `41e23238cb2500853dfc04eab663ca3eea53ec7e`. The locked design is in `deb7cd9`, the physiology decision in `977826e` and the primary and session snapshot in `7262d90`. "
                "The separate decoder’s train.py matches `23308e5c1d905091be00f21a7f112abeb6062d34`. Local Round 3 scripts have no Git revision, so their exact hashes are recorded in provenance. "
                "The six-epoch pilot and six common channels were fixed before scoring. No post-score changes were made to the training code or the original simulator."),
            ]
        )
    (folder / "transfer.md").write_text("\n\n".join(s.strip() for s in paragraphs) + "\n")


if __name__ == "__main__":
    import sys

    document(Path(sys.argv[1]) if len(sys.argv) > 1 else REPORT)
