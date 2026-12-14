# Calibrated noise workflow

## Units and model

Observed pixels are `gain * Poisson(signal/gain) + Gaussian(0,read_sigma^2) +
offset`. Signal is nonnegative and excludes the sensor offset. Gain zero denotes
Gaussian-only noise. All values use the same linear sensor units, without gamma,
clipping or quantization. Noise is independent across pixels. Spatial patterns,
per-pixel gains, demosaicing and compression are outside this model.

The noise wrapper returns latent signal with the offset removed. It does not
return an 8-bit display image. Matching thresholds are expressed in the stabilized
unit-noise domain: hard-stage MSE 4 and Wiener-stage MSE 0.64 by default. Other
patch/group options retain the core implementation's meanings.

## Calibration

A CSV file starts with `group,value`; subsequent rows contain a numeric flat-level
ID and a repeated observation. Each group represents one uniform illumination
level with at least three samples; at least three distinct useful levels are
needed to separate shot and read noise. The sensor offset is supplied independently.

```sh
./build/bm3d_calibrate --input flats.csv --offset 5 --output camera.profile
```

The fit uses a robust slope/intercept initialization, iteratively reweighted
nonnegative least squares and variance-aware Huber weights. Output includes
residual RMSE and iteration count. These are fit diagnostics, not confidence
intervals for noise parameters. Changes in sensor gain, exposure processing or
noise distribution require re-evaluation. The repeated-flat noise fit is separate
from residual-coverage calibration.

Profiles use a strict text schema:

```text
BM3D_NOISE_PROFILE_V1
gain=1.7
read_sigma=2
offset=5
calibration_groups=6
```

Unknown, duplicate or missing fields are rejected. A group count of zero denotes
a manually supplied model. Values are serialized at double precision.

## Denoising and audit

Floating-point image files use this structure, with exactly `height` rows and
`width` comma-separated values per row:

```text
BM3D_FLOAT_IMAGE_V1
8,8
12,13,11,12,14,11,12,13
11,12,13,12,11,14,12,12
12,11,12,13,12,12,11,14
13,12,11,12,13,11,12,12
12,13,12,11,12,14,11,12
11,12,14,12,11,12,13,12
12,11,12,13,12,11,12,13
13,12,11,12,14,12,11,12
```

Dimensions must be at least 8x8; input is limited to one million pixels and
32 MiB. Values must be finite with magnitude at most 1e6. Full runnable fixtures
are generated in the CLI integration tests.

```sh
./build/bm3d_audit --input observed.csv --profile camera.profile --output signal.csv --report audit.json
```

The report preserves model parameters, units, inverse mode, clipping counts and
backend. Output paths must be new. `--inverse algebraic` exposes the simpler
inverse as a comparison. The default numerical inverse uses an expectation table
for mean photon counts 0..512, then a continuously anchored asymptotic expression.
It requires `read_sigma/gain <= 64`. This reduces one source of low-count bias;
it does not make every denoised estimate unbiased.

For a Gaussian-only profile, `--select-risk --probes 4 --epsilon .05` compares
hard thresholds 1.8, 2.7 and 3.5 using the same Rademacher probes. Every candidate
risk is reported; a single probe has no estimated probe standard error. SURE
assumes iid Gaussian noise and uses finite differences through discontinuous
matching/thresholding, so its estimate may disagree with true error. It is not
available for a Poisson profile through this CLI. Library APIs expose all
intermediate controls and the independent held-out benchmark records true error.

## Residual regions

`calibrate_residuals` takes clean/estimated calibration image pairs from a fixed
estimator and one unique ID per image. Its score is the largest absolute pixel
error. A rank above the available sample count returns no finite radius. The
held-out audit rejects overlapping IDs and preserves every residual score.

A marginal coverage interpretation requires exchangeable calibration/test images
and a frozen estimator. The retained experiment holds one clean synthetic edge
fixed and varies independently seeded noise. Its 39/40 observed coverage is a
small experiment, not a guarantee for other scenes, sensors or shifted noise.

## Verification and reproduction

The CPU suite includes the original transform/denoising tests, 15 noise-contract
cases, calibration + audit CLI tests, and independently recomputed PSNR/coverage.
The CUDA target has separate core and noise-wrapper equivalence checks; both skip
when no device is present. A successful CUDA compilation is not GPU runtime evidence.

`tools/run_noise_panel.py` writes raw JSON, aggregate CSV, source/binary hashes,
seed/option protocol and a synthetic SVG preview. Source manifests identify the
recorded run. New CLI or test files added later do not retroactively change it.
The original Gaussian panel remains under `benchmarks/` for comparison.
