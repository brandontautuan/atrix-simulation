# Methods and controls

## Neural mass

The local implementation uses independent Jansen–Rit columns. The ordinary differential equations use potentials in mV and time in seconds. Define S(v) = 5 / (1 + exp(0.56(6 − v))). With L(k,x) = x″ + 2kx′ + k²x, the stored three potentials obey

- L(100,y) = 100 A S(e − i)
- L(100,e) = 100 A [p + 108 S(135 y)]
- L(50,i) = 50 × 22 × 33.75 S(33.75 y)

Initial potentials and velocities are zero. No intercolumn coupling or explicit delays are used. The output is e − i. The stimulus p is constant for each 2 ms interval, drawn independently at each sample from the stated center ±30 s⁻¹. The nine grid cells use A in {3.0,3.25,3.5} mV and centers {110,140,170} s⁻¹. Fourth-order Runge–Kutta used 1 and 0.5 ms steps with common inputs. The 2 s burn-in path starts later on the same drive than the 4 s path. Both are scored over the same last 4 seconds. The limit is 5% relative waveform error and 10% RMS change. A flat trace, nonfinite trajectory, absolute magnitude over 100 mV, sustained saturation or a single dominant spectral bin above 95% is excluded.

The central cell failed the burn-in condition. The separately labeled morphology arm uses A = 3.25 mV and drive 80–140 s⁻¹, with 2 s burn-in and a 1 ms step. It projects three columns through the first three source gains. A centered mV unit is assigned 10 nA·m. The scale is an engineering convention. Low effective rank and the extremely low amplitude in this pilot make the absolute event contrast uninterpretable as a physiology check. No mass dynamics generated the target events.

The formulation follows [Jansen and Rit](https://doi.org/10.1007/BF00199471), with population and parameter checks against the [VBI model documentation](https://github.com/ins-amu/vbi/blob/main/docs/models.rst) and [NeuroDyn-EEG](https://arxiv.org/pdf/2609.36773). The implementation is local and uses no training code. [Numerical grid](mass_grid.json)

## Backgrounds

BG0 uses the existing continuous latent generator and its 9–18 Hz packets. Its original matched A/C pilot remains the regression reference. The current factorial uses a new common nuisance schedule across every background. BG1 uses independent colored drives with exponents 1.2–2.0, 6–15 Hz oscillations with independent phases and phase perturbations, and 0.6–1.4 Hz drift. Source scales are 10 nA·m for 11 local regions and 18–36 nA·m for 24 distributed sources. BG2 adds 0.08–0.4 Hz amplitude envelopes, state modulation, four independent shared drives, and regional oscillatory packets. There are 3–11 bursts per local region, at 8–18 Hz for 0.12–0.75 s with amplitudes 20–90 nA·m. Shared neural activity is multiplied by distinct lead fields. Sensor noise is generated separately. The state proxies and source parameters are engineering ranges.

For the legacy paired assay, the 11 regional and 24 distributed persistent columns are replaced on the pinned event matrix. Dedicated event dipoles and their physical projections are tested for equality. No new visibility changes were evaluated. The old human full and matched summary is read from aggregate data. The same fixed procedure applies to 40 supplemental draws using seed 713.

## Spectral and event controls

Independent phase rotations preserve individual Fourier magnitudes. Shared rotations preserve complex cross-spectra. DC and Nyquist remain fixed. All rotations occur on latent-projected, synthetic-only scalp backgrounds before adding the target, nuisance and sensor noise. Re-referencing, filtering and crop selection follow the transform. The largest shared pre-transform relative cross-spectral error was 6.14e-16. For BG2 the processed PSD changed by 4.91% in the independent control and 2.29% in the common-phase control. The surrogate design follows [Promises & Perils](https://arxiv.org/pdf/2611.37346).

The background PSD uses 4 s Welch segments at 200 Hz with half overlap on 32 s of processed background. The fit range is 2–30 Hz. Spectral entropy is normalized by log bin count. Spatial covariance variation is mean block Frobenius deviation divided by the norm of the mean covariance. Burst occupancy uses the 8–18 Hz scalp RMS envelope above 1.5 times its RMS. This describes a synthetic transient pattern. It does not determine sleep stage. The duration estimate counts contiguous threshold crossings without smoothing. The one-second paired assay uses its own original band and estimator.

The 32 frequency mixtures used five constituents each, with half displaced by 0.13 Hz from the 0.5 Hz frequency grid. The mean off-bin energy fraction was 2.18% for grid tones and 22.91% for displaced tones after processing. Component sums agreed within 7.84e-12 µV. This tests leakage and resolution. The design was motivated by [Grieger et al.](https://www.mdpi.com/1999-4893/18/9/580).

## Sensor and nuisance stress

The 240 nuisance-only cases cover ten mechanisms and three intensity levels. Average retained RMS was 85.2% for blinks, 42.9% for muscle, 99.8% for movement, 33.9% for mains and 40.1% for impulses. The 180 Hz untapered fixture generated 13.23% interior RMS after processing. The 20 Hz alias bin itself measured only 0.0322% of input amplitude. A 50% Tukey taper reduced interior RMS to 0.0246%. This separates filter-edge ringing from aliasing. No change to the central filter was made.

The separate stress suite applies one masked channel, a gain change, ±25 µV clipping, added sensor noise, a reference round trip and an eight-channel subset. Clipping affected 5.23% of samples on average and broke linear subtraction by up to 68.4 µV. The 1–40 Hz alternative with an intermediate 250 Hz sample rate changed the whole signal by 46.7% in relative norm, with at most 5 ms shift in the physical peak. The nonlinear stress arrays are never mixed into the nominal corpus. See [stress metrics](stress.json) and [nuisance cases](artifact_stress.csv).
