# Atrix Simulation

Atrix Simulation generates paired scalp EEG and stereo-EEG (SEEG) from a shared set of current dipoles. It also imports human recordings, augments training patients, measures differences between cohorts, and exports portable datasets. It runs independently on a CPU with Python and a local filesystem.

The research question is how much intracranial activity can be inferred from the scalp. This repository provides controlled inputs and a way to measure their resemblance to real signals. The isolated transfer experiment uses the separate working-memory project for decoder training.

## Synthetic transfer and paired physiology

The [scalp transfer report](reports/round3_transfer/transfer.md) compares matched EEGNet arms on 2,837 human working-memory trials. Synthetic pretraining scored 37.00% balanced accuracy, against 35.61% from scratch and 36.72% with real-only pretraining. Neither synthetic arm met the prespecified criterion for replication. All 14 participants were previously used in development.

The [physiology report](reports/round3_transfer/physiology.md) tests trial-specific coupling and template removal. Shared regional activity improved pairing specificity, but the candidate failed the joint realism gate. Supervised paired training remains gated. The [reproduction guide](experiments/synthetic_transfer/README.md) lists the external working-memory inputs, frozen protocol, commands and machine-readable predictions.

## Round 2 experiments

The [Round 2 report](reports/round2/README.md) compares event location, orientation, recruitment, background, cortical patch geometry and amplitude controls. It preserves the original validation results and documents where the simulated signals still diverge from the human recordings.

## Independent validation

The [validation report](reports/validation/README.md) compares the fixed simulator with 30 evaluation subjects across four datasets. It includes the complete nine-network Koessler release, selected Penn recordings and five previously unused OpenNeuro subjects. The [ranked results](reports/validation/ranked.csv) and [verified file inventory](reports/validation/inventory.json) accompany the per-patient measurements. The original comparison below used a separate exploratory cohort.

## Start here

The [four-second example](examples/paired) is ready to inspect offline. It contains 19 scalp channels at 200 Hz, 16 depth channels at 1 kHz, 27 latent sources, a propagating spike and a blink. The first two source peaks are 18 ms apart. Both modalities start at the same time.

Install [uv](https://docs.astral.sh/uv/) and use Python 3.12. The lockfile pins the tested environment. Run commands from the repository root.

```bash
uv sync --locked --python 3.12
uv run atrix inspect examples/paired
uv run atrix simulate configs/sample.yaml runs/demo
uv run pytest -q
uv run ruff check src tests
```

The simulator takes a YAML file and a new output directory. It stages the export before publishing it. Use a fresh directory for each run. Generated data, downloads and external checkouts live under ignored directories. The committed recordings are entirely synthetic.

## Results

The [baseline report](reports/baseline/README.md) and [local-source report](reports/local/README.md) compare five virtual subjects with five human subjects from OpenNeuro ds004752. Each subject contributes 64 seconds. All eight selected human trials per patient have an artifact flag of zero. The simulated cohort includes explicit artifacts.

| Patient median | Baseline | Local sources | Human |
|---|---:|---:|---:|
| Scalp RMS (µV) | 18.32 | 5.11 | 6.16 |
| Depth RMS (µV) | 18.96 | 25.48 | 31.33 |
| Mean absolute EEG–SEEG correlation at zero lag | 0.201 | 0.102 | 0.094 |
| SEEG delta power fraction | 0.492 | 0.503 | 0.647 |
| SEEG excursion peak (µV) | 378 | 386 | 209 |
| SEEG excursion half-height width (ms) | 35 | 45 | 45 |

The baseline produces excessive scalp power and shared activity. The second configuration lowers distributed background moments from 85 to 22 nA m, adds eight local dipoles near depth contacts and widens the spike template. Scalp amplitude and cross-modal correlation move closer to the human medians. Depth excursions remain too strong, and the simulated depth spectra contain less low-frequency power. The three changes were made together, so the comparison cannot isolate their individual effects.

Both configurations were inspected against the same human cohort. The second is an exploratory adjustment. The split labels protect future training workflows, but these five patients have already been inspected. A future model evaluation needs an independent real cohort reserved before parameter selection.

![Power spectra, cross-modal timing, excursion averages and patient variation](reports/local/comparison.png)

The [machine-readable report](reports/local/metrics.json) includes each patient's metrics, bundle hashes, event-triggered curves, lag profiles and Wasserstein distances. The [augmentation audit](reports/augmentation.json) records parent hashes and preservation checks for three training patients.

## Reproduce the comparison

Allow roughly 2 GB for the five downloaded runs, two simulated cohorts, real exports, augmented exports and reports. The first command retrieves about 550 MB. The default selection is session 01, run 01 for subjects 01, 02, 03, 07 and 12. Both the human importer and simulator can run offline once their inputs are present.

```bash
uv run atrix fetch openneuro
uv run atrix fetch vep
uv run atrix import-real --trials 8 runs/real
uv run atrix augment runs/real runs/augmented --seed 6401
uv run atrix simulate configs/cohort.yaml runs/baseline
uv run atrix simulate configs/local.yaml runs/local
uv run atrix validate runs/baseline runs/real runs/report-baseline --vep data/vep
uv run atrix validate runs/local runs/real runs/report-local --vep data/vep
uv run atrix inspect runs/augmented
```

Omit `--vep data/vep` to skip the independent synthetic SEEG reference. Omit `--trials 8` to import all trials. Use the same `--subjects 01 02` and `--session 01` on fetch and import to select a subset. The validator expects the eight shared scalp channels listed below and working-memory trial metadata. Custom montages can still be simulated and exported.

Additional acquisition commands run independently.

```bash
uv run atrix fetch code
uv run atrix fetch zenodo
uv run atrix fetch mendeley
```

The last command depends on Mendeley serving the public files. If the service requires browser access, save the original version 1 archive and electrode document as `data/mendeley/epochs.zip` and `data/mendeley/electrodes.docx`. Rerun the command to verify both published hashes and inspect the MATLAB archive. The current import pipeline supports ds004752. Mendeley files require a separate format review before paired ingestion.

## Sources and rights

The [catalog](catalog.json) distinguishes publisher descriptions from observations made on downloaded content. The [OpenNeuro checksums](reports/openneuro-sha256.json) cover the precise inputs used here. The acquisition code verifies EDF size and SHA-256 against Git-annex keys at a pinned revision. Other OpenNeuro files come from that revision and receive local SHA-256 hashes. These hashes are checked again at import.

| Source | Access and verification | Usage |
|---|---|---|
| [OpenNeuro ds004752 v1.0.1](https://openneuro.org/datasets/ds004752/versions/1.0.1) | Five pairs downloaded. Ten EDF files, trial boundaries, channels and electrode metadata checked. First eight trials decoded per subject. | CC0. Credit Dimakopoulos, Stieglitz, Imbach and Sarnthein and cite the [working-memory study](https://doi.org/10.7554/eLife.78677). |
| [Virtual Epileptic Patient Cohort](https://doi.org/10.25493/XWG2-S8X) | One interictal run from the 30-patient cohort. 86 bipolar channels at 1 kHz for 10 seconds, 162 source time series, contact and parameter tables. No spike markers in this run. | CC BY 4.0. Credit Dollomaja, Wang and Jirsa (2024). The report filters and peak-normalizes the selected recording. |
| [VEP generation code](https://github.com/BalanceKey/virtual_epilepsy_patient_cohort) | Pinned checkout inspected for the Epileptor and SEEG gain pipeline. | No license identified in the checkout. Kept outside the package for reference. |
| [Zenodo 13913999](https://zenodo.org/records/13913999) | Two MATLAB members retrieved using byte ranges from a 7.52 GB ZIP64 archive. Both contain finite EEG arrays of shape 29 × 10001 and EMG arrays of shape 1 × 10001. | CC BY 4.0. Credit Correia, Quintão, Quaresma and Vigário (2024). These files lack paired SEEG and are excluded from the comparison. |
| [Mendeley 8wz3wvm9y5 v1](https://data.mendeley.com/datasets/8wz3wvm9y5/1) | Metadata and file hashes verified. Both downloads returned HTTP 403. The publisher describes 1,949 one-second epochs from nine networks in seven patients at 512 Hz. | CC BY 4.0. Credit Koessler, Ternisien, Cecchin, Colnat-Coulbois and Maillard. Signals and clinical annotations remain unverified. |

For CC BY material, retain attribution, link the [license](https://creativecommons.org/licenses/by/4.0/) and describe changes. The repository includes only locally generated signals, aggregate measurements, provenance and code. External data and upstream code are downloaded separately.

The selected VEP BrainVision header encodes µV but produces values reaching tens of millions of µV. The upstream script passes simulation values to the writer without an explicit physical calibration. The VEP comparison therefore uses normalized shapes and relative contrasts. Its coordinate sidecar declares T1w voxel units, so the importer avoids treating those coordinates as millimetres. The dataset description contains placeholder identifiers. The DOI and rights come from [DataCite](https://api.datacite.org/dois/10.25493/XWG2-S8X).

## Real data and alignment

The imported task comprises eight-second epochs. The EDF headers leave physical dimensions blank. The channel tables specify µV and the reader applies those units to the decoded numerical samples. Each bundle retains this decision and any discrepancies in its provenance.

| Subject | EEG channels / Hz | SEEG channels / Hz | Available trials | Partition |
|---|---:|---:|---:|---|
| 01 | 19 / 200 | 48 / 2000 | 50 | Train |
| 02 | 8 / 200 | 64 / 2000 | 49 | Train |
| 03 | 8 / 200 | 40 / 2000 | 47 | Train |
| 07 | 8 / 200 | 64 / 2000 | 49 | Validation |
| 12 | 20 / 4000 | 40 / 4000 | 50 | Test |

Subject 03's JSON lists 64 SEEG channels. Its EDF and channel table agree on 40. Subject 12 has six ECoG channels that are excluded and three depth contacts with missing coordinates. Missing coordinates remain null. The MNI electrode table supplies intracranial locations. The reader leaves real scalp positions unspecified.

The import checks channel names, order, rates, lengths, trial boundaries and paired trial labels. It treats `begSample` as one-based and calculates onset as `(begSample - 1) / hz`. This removes a one-sample discrepancy between the original scalp and depth onset fields. Both original rows remain in the NumPy metadata. The paired export preserves native sampling rates and original references. The alignment assumes the recordings share an epoch origin. It cannot independently measure clock drift or hardware delay.

## Simulation model

[Simulation](src/atrix/simulate.py) uses a seeded NumPy generator. All activity is on a shared source clock, 1 kHz by default. Source moments are in nA m. Anatomical positions use millimetres along right, anterior and superior axes from the center of a sphere. These are idealized locations with no registration to a patient's MRI.

1. Generate colored background with power proportional to `1/f^exponent` above 0.5 Hz. Add a shared component and posterior-weighted narrowband alpha. Normalize each source to its specified RMS.
2. Add spikes with a narrow Gaussian component and a later opposite-polarity slow wave. A burst option produces a windowed sinusoid. For each propagation step, delay onset and multiply amplitude by the attenuation factor. Store the exact source-clock peak.
3. Project the same source matrix into scalp and depth channels using the two [forward operators](src/atrix/forward.py).
4. Add sensor noise, line interference and scalp artifacts. Blink weights favor anterior electrodes, muscle weights favor lateral electrodes and movement uses a smooth transient with random spatial weights.
5. Apply the requested reference and polyphase resampling. Save observations, clean projections, event-only projections and error terms separately.

Scalp EEG uses [MNE's sphere and dipole forward solution](https://mne.tools/stable/documentation/implementation.html). Its concentric brain, CSF, skull and scalp shells have relative radii 0.90, 0.92, 0.97 and 1.0. The baseline conductivities are 0.33, 1.0, 0.004 and 0.33 S/m. The standard montage is projected onto the sphere after position jitter.

SEEG approximates the local potential of a point dipole in a homogeneous conductor. For contact position **r**, source position **s**, current moment **p** and brain conductivity σ, the potential in volts is

```text
V(r) = p · (r − s) / (4πσ |r − s|³)
```

The solver converts coordinates to metres and moments to A m, then converts the result to µV. Sources must lie inside the inner shell, away from the sphere center and at least 5 mm from any contact. The depth approximation ignores boundaries, anisotropy, contact surface area and tissue around the implant. The two lead fields share the same source activity but approximate different conductor geometries.

[The Virtual Brain](https://docs.thevirtualbrain.org/tutorials/tutorial_3_ModelingEpilepsy.html) provides neural-mass dynamics and the Epileptor used in VEP. [SimNIBS](https://simnibs.github.io/simnibs/build/html/tutorial/advanced/eeg_leadfields.html) provides MRI-based finite-element lead fields. [Brainstorm](https://neuroimage.usc.edu/brainstorm/Tutorials/ReviewForward) compares spherical, boundary-element and finite-element models. MNE's spherical solution lets this baseline run without subject imaging. The current source waveforms are prescribed and do not simulate seizure recruitment or network connectivity.

### Configuration

Start with [baseline.yaml](configs/baseline.yaml). [cohort.yaml](configs/cohort.yaml) applies per-subject overrides to that base. A subject override replaces a whole top-level section. The two shortcuts `focus_mm` and `skull_s_m` change the first source and skull conductivity individually.

| Setting | Meaning |
|---|---|
| `subject`, `seed`, `seconds` | Alphanumeric virtual patient ID, RNG seed and duration. Keep one ID for variants of the same anatomy. |
| `source_hz`, `eeg_hz`, `seeg_hz` | Integer rates of at least 100 Hz. Sensor rates cannot exceed the source rate. Use whole sample counts. |
| `head` | Radius, conductivities, jitter, named montage and channel list. Supply `scalp_mm` as a name-to-position map for custom directions. Supply ordered `contacts_mm` for depth probes. |
| `eeg_reference`, `seeg_reference` | Average or one named electrode. Named references are removed from the channel output. Depth supports adjacent bipolar differences on one ordered shaft. |
| `sources`, `local_sources` | Position, orientation vector and RMS per focal or local dipole. Event paths use zero-based indices in this order. |
| `background` | Count, radius, RMS, spectral exponent, alpha frequency and relative weights. |
| `events` | Kind, onset and duration in seconds, signed amplitude in nA m, source path, delay in ms and attenuation per step. A burst also requires `frequency_hz`. |
| `noise`, `artifacts` | Sensor noise and line amplitudes in µV, line frequency and timed blink, muscle or movement transients. |

Use a source clock above 160 Hz for the 25–80 Hz muscle model. All delayed events must fit inside the recording. The sample below replaces a spike in the YAML.

```yaml
events:
  - kind: burst
    onset: 1.0
    duration: 0.5
    frequency_hz: 12
    amplitude_nam: 40
    path: [0, 1]
    delay_ms: 25
    attenuation: 0.7
```

The optional CUDA path uses CuPy for matrix multiplication. Source synthesis, forward construction, filtering and file I/O remain on the CPU. CUDA execution has not been tested on the development machine.

```bash
uv sync --locked --extra gpu
uv run --extra gpu atrix simulate configs/sample.yaml runs/gpu --backend gpu
```

## Augmentation and leakage prevention

The [augmentation pipeline](src/atrix/augment.py) uses a common gain across modalities and adds independent colored noise scaled to each channel's within-trial standard deviation. Default gain is 1.03 and the noise fraction is 0.02. The permitted ranges are 0.9–1.1 and 0–0.05. There is no temporal warping or relabeling. A channel must retain at least 0.995 correlation with its parent and a standard deviation ratio between 0.89 and 1.11.

The three generated variants retained all 24 trial labels and had minimum channel correlation above 0.9998. These checks measure numerical preservation. They cannot establish clinical label validity. [IEDnet](https://pubmed.ncbi.nlm.nih.gov/33770777/) studied learned augmentation with expert-annotated spikes. This pipeline uses conservative perturbations because the imported working-memory labels do not identify interictal discharges.

A stable SHA-256 bucket of the namespaced patient ID assigns train, validation or test. Session, trial, seed and augmentation do not change that assignment. The importer records the patient and run. Augmentation accepts only original training patients and hashes both parent files. A variant retains the patient ID, split, trial metadata, coordinates and references. Choose a different seed and output directory for additional variants.

Use the manifest to select training data. Keep all variants of a patient in the same partition, including any manually imported recordings. IDs from unrelated sources cannot detect a person enrolled in multiple studies. For the synthetic comparison, the two configurations share patient IDs and source schedules. Treat them as paired experimental conditions.

## Validation protocol

The [validator](src/atrix/validation.py) uses eight common scalp channels, F3, F4, C3, C4, O1, O2, A1 and A2. It average-references those channels and the available monopolar depth contacts separately. It excludes human trials marked with artifacts, resamples each epoch to 200 Hz and applies a zero-phase 1–45 Hz Butterworth filter. Synthetic recordings use eight-second windows. The four-second demo also works. Filtering separately avoids contamination across trial boundaries.

- **Spectra** use two-second Welch windows with 50% overlap. The report gives band fractions for 1–4, 4–8, 8–13, 13–30 and 30–45 Hz. The plots show patient means with interquartile shading.
- **Amplitude** uses median channel/epoch RMS and the 99th percentile of absolute voltage. The scatter plot uses pooled RMS per patient, which gives more weight to extreme channels.
- **Coupling** uses absolute within-modality correlations and cross-modal lag profiles over ±100 ms. A positive lag means EEG follows SEEG. Lag maxima describe association and cannot establish direction of information flow.
- **Excursions** are local maxima of the largest absolute SEEG value across channels after scaling by each channel's Gaussian-consistent median absolute deviation. The threshold is four scaled deviations and the minimum separation is 500 ms. Width is the contiguous span above half-height. The selected depth waveform is polarity-aligned and peak-normalized. Scalp RMS is averaged around the same times.
- **Signal-to-noise** uses clean-to-error energy in dB on native synthetic arrays. For both groups the report gives a separate peak-to-pre-event power contrast, using ±25 ms around an excursion and a baseline from −200 to −105 ms. Real data lack an isolated noise signal.
- **Ground truth** is evaluated separately at known simulated spike peaks. The human excursion detector provides a waveform comparison without clinical adjudication. The VEP reference uses its existing bipolar channels.
- **Variation** is summarized by patient medians and one-dimensional Wasserstein distances in the metric's native units. Each patient has equal weight. Different implantation layouts and channel counts can affect the metrics.

The largest remaining discrepancy is the distribution of depth transients. The human recordings differ in task state, montage, subject anatomy and spike burden. A paired interictal dataset with confirmed labels would help distinguish those effects. The present comparison cannot establish recoverability of a particular depth contact.

## Export and transfer

Copy an entire output directory to preserve all relationships. The NumPy bundles contain the training arrays and metadata. The adjacent BIDS dataset contains BrainVision data, event tables, channel tables, coordinates and participant provenance.

```text
output/
  manifest.json
  numpy/<split>/sub-<id>/
    metadata.json
    signals.npz
  bids/
    dataset_description.json
    participants.tsv
    sub-<id>/eeg/
    sub-<id>/ieeg/
```

Each manifest entry records patient, partition, origin, relative path and file hashes. The three origin values are `synthetic`, `original_real` and `augmented_real`. Keep exports separate by origin. The reader verifies both files before loading arrays with pickle disabled.

```python
from pathlib import Path
from atrix.cli import bundles

for folder, pair in bundles(Path("examples/paired")):
    if pair.meta["split"] == "train":
        eeg, seeg = pair.eeg.data, pair.seeg.data
        print(eeg.shape, seeg.shape, pair.events)
```

The NumPy container also works without the package.

```python
import json
from pathlib import Path
import numpy as np

root = Path("examples/paired")
entry = json.loads((root / "manifest.json").read_text())[0]
folder = root / entry["path"]
metadata = json.loads((folder / "metadata.json").read_text())
with np.load(folder / "signals.npz", allow_pickle=False) as arrays:
    scalp_uv = arrays["eeg"]
    depth_uv = arrays["seeg"]
    sources = arrays["source_nam"]
```

Arrays are channel × time, except the coordinate and direction matrices. Sample index `i` represents `i / hz` seconds. For a shared time interval, slice each modality with its own rate. The BrainVision writer takes volts and writes float32 data in µV. Markers are rounded to the native sampling grid. TSV onset times preserve the shared event clock.

| NumPy key | Content |
|---|---|
| `eeg`, `seeg` | Observed voltages in µV |
| `source_nam`, `background_nam`, `event_nam` | Total, background and event source moments |
| `source_xyz_mm`, `directions` | Source positions and unit orientations |
| `scalp_xyz_mm`, `contact_xyz_mm` | Physical electrodes before referencing |
| `eeg_gain_uv_per_nam`, `seeg_gain_uv_per_nam` | Referenced lead fields, channels × sources |
| `{eeg,seeg}_clean_uv`, `{eeg,seeg}_event_uv`, `{eeg,seeg}_noise_uv` | Neural projection, event-only projection and additive error |

Only synthetic bundles have latent arrays. Their metadata also contains the expanded configuration, event peaks, random seed, clock and backend. The same seed and locked environment reproduce the simulation on the tested CPU. Floating-point results can vary across platforms.

## Verification and limits

The test suite checks dipole polarity and units, repeatability, synchronized projection, invalid geometry, reference modes, event timing, BrainVision readback, integrity, patient splits, augmentation lineage and lag recovery. It runs offline.

```bash
uvx --from bids-validator-deno==3.1.1 bids-validator-deno examples/paired/bids
```

BIDS Validator 3.1.1 reported zero errors on the demo, both synthetic cohorts, the human export and augmented training export. Warnings include recommended metadata such as author, licensing, acquisition and electrode details. The BIDS folder contains the recording representation. The adjacent NumPy bundles preserve simulation truth and original annotation rows.

The implementation processes one patient at a time for export. Validation retains filtered arrays for plotting, so memory grows with cohort size. Acquisition is limited to the documented selections and formats. The current model uses one idealized head shape, fixed contact geometry with jitter, prescribed activity and simplified artifacts. Results are for research and platform testing.
