# Noise-aware CPU panel

Reproduce after a Release build:

```bash
python tools/run_noise_panel.py --binary build/bm3d_noise_benchmark --output benchmarks/new-run
```

Three explicit Poisson-Gaussian noise models, three 16x16 synthetic phantoms and
four noise seeds produce 36 quality rows. Six independently seeded flat levels
per model calibrate shot gain and read noise; the sensor offset is supplied.
PSNR uses peak 32 and unclipped floating-point estimates.

| Method | Mean PSNR (dB) |
|---|---:|
| Centered noisy observation |19.669|
| Global-sigma Gaussian baseline |30.881|
| Known-model numerical VST inverse |31.628|
| Independently calibrated VST model |31.625|
| Known-model algebraic VST inverse |31.225|

Known-model VST beats the global-sigma baseline in 26/36 cases. Every calibrated
estimate improves on its noisy observation in this panel. These results do not
establish a natural-image, learned-model or GPU-speed advantage.

Eight Gaussian-noise cases compare three thresholds using four common random
SURE probes. Selected true MSE averages 0.841; the fixed 2.7 threshold averages 0.982;
the oracle best averages 0.607. SURE selects the oracle winner in 4/8 cases. All
candidate estimates, probe divergences and actual errors are retained.

Image-level residual calibration uses a frozen estimator on a fixed edge phantom:
19 calibration noise seeds and 40 distinct test seeds. At alpha 0.1 the order rank
is 18 and radius 7.756 signal units; 39/40 test images fall inside that all-pixel
region. This observed fraction is one small synthetic realization, not a
conditional, shifted-distribution or empirical guarantee of 97.5% coverage.

Raw records include representative clean/noisy/estimated pixels. protocol.json
records source/binary hashes, seeds, options and compiler/runtime details.
preview.svg clips only its display to 0..32. GPU runtime was not available.
