# GPU-Accelerated Denoiser

Collaborative grayscale denoising with an explicit noise model, calibration and
risk diagnostics. C++17 CPU reference + optional CUDA backend.

The core groups 8x8 patches, applies orthonormal DCT/Hadamard transforms and
reconstructs by weighted overlap-add. Hard thresholding produces a basic estimate;
a second pass performs Wiener filtering. CUDA assigns one 64-thread block per
reference group and accumulates overlapping estimates atomically.

The extension models shot noise, Gaussian read noise and sensor offset. Repeated
flat exposures fit nonnegative noise parameters with robust residual diagnostics.
A generalized variance transform wraps the Gaussian denoiser; a numerical
expectation inverse handles low counts, with a documented asymptotic extension.
Portable profiles preserve the sensor units.

For Gaussian profiles, common-probe Monte Carlo SURE compares option sets and
retains every estimate. Image-level residual calibration uses finite-sample order
statistics and returns an unbounded region when data are insufficient.

## Build and run

CMake 3.20+, a C++17 compiler and Python for integration tests:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
python tools/run_noise_panel.py --binary build/bm3d_noise_benchmark --output benchmarks/new-run
```

`bm3d_calibrate` fits a profile from repeated-flat CSV data. `bm3d_audit` reads
floating-point images and emits latent-signal estimates + JSON diagnostics.
The original PGM CLI remains available. See [usage and units](docs/NOISE_WORKFLOW.md).

## Evidence

The [retained panel](benchmarks/noise_panel_v1/README.md) contains 36 synthetic
quality cases, eight risk-selection cases and separate residual-calibration/test
seeds. Calibrated VST averages 31.625 dB PSNR versus 30.881 dB for its global-sigma
Gaussian baseline. All per-case outcomes remain visible, including baseline wins
and imperfect risk selections.

CPU numerical, CLI, report-recomputation and sanitizer checks run in CI. CUDA
13.0 compilation is checked; GPU runtime remains unmeasured. The tests establish
neither natural-image quality nor GPU speedup.

[Research sources](docs/RESEARCH.md) / [Numerical contract](implementation_notes.md) /
[Dabov et al., BM3D](https://webpages.tuni.fi/foi/GCF-BM3D/BM3D_TIP_2007.pdf) /
[Lebrun's analysis](https://www.ipol.im/pub/art/2012/l-bm3d/) / [MIT license](LICENSE).
