# Noise-aware collaborative denoising

[Herbreteau and Unser, ICCV 2025](https://arxiv.org/abs/2407.17399) motivate
separating a noise transformation from a frozen Gaussian denoiser. Their
Noise2VST learns a model-free transform. This extension instead uses an explicit
Poisson-Gaussian observation model and independently calibrated parameters; it
does not implement Noise2VST or claim its real-image results.

[Mäkitalo and Foi's inversion work](https://webpages.tuni.fi/foi/invansc/index.html)
explains why directly undoing a nonlinear variance transform can be biased at
low photon counts. The numerical implementation here is independently written;
no restricted reference software is copied. Numerical truncation, interpolation
and finite-count limitations are part of the public contract.

Noise units are `observation = gain * Poisson(signal / gain) + Gaussian(0,
read_sigma^2) + offset`. Gain zero denotes Gaussian-only noise. The latent signal
excludes the offset. Simulation assumes independent pixels with no clipping,
quantization, color processing or spatially correlated noise. Seeded samples are
repeatable with the same C++ standard-library implementation; distribution
algorithms are not promised to be bit-identical across different libraries.

## Numerical inverse

The generalized Anscombe transform uses `2*sqrt(max((y-offset)/gain + 3/8 +
(read_sigma/gain)^2, 0))`. The expectation inverse uses a monotone table on mean
photon counts 0..512, a quadratic 1,025-point grid, Poisson mass truncated at
`512 + 12*sqrt(513) + 32`, and Simpson integration over +/-8 Gaussian standard
deviations (512 intervals). Tests compare independent direct sums and a finer
quadrature. Values above the table use a continuously anchored asymptotic inverse.
The numerical mode requires read_sigma/gain <=64. It corrects an expectation
mapping, not every denoising bias or arbitrary real sensor noise.

## Risk estimates

[Ramani, Blu and Unser (2008)](https://bigwww.epfl.ch/publications/ramani0803.html)
provide the black-box Monte Carlo SURE approach. Here independent Rademacher
probes use antithetic finite differences. Per-pixel SURE is residual MSE plus
`2*sigma^2*estimated_divergence_per_pixel - sigma^2`. Tests use identity, zero,
diagonal-linear and mean-projection controls. Probe standard error describes
Monte Carlo divergence variation only, not total risk-estimation uncertainty.
The Gaussian model, finite epsilon and discontinuous block matching/thresholds
limit its interpretation for BM3D. It is not an exact quality certificate.

Candidate selection uses the same probe seed and epsilon for every option set,
retains every estimated risk and returns the exact unperturbed output of its
selected option. Ties retain the earlier candidate. Selecting the minimum noisy
estimate can be optimistic; reported selected SURE is not an unbiased post-selection
MSE claim. Independent clean-data evaluation is retained separately.

## Image-level residual calibration

[Angelopoulos and Bates](https://arxiv.org/abs/2107.07511) describe split-conformal
order statistics. Each calibration image contributes its maximum absolute pixel
residual. The radius is the `ceil((n+1)*(1-alpha))`-th ordered score, with an
unbounded region when that rank exceeds n. The target event covers every pixel
of a new image. This requires exchangeable calibration/new examples and an
estimator fixed independently of those calibration examples. It is marginal
coverage, not per-scene, conditional or shifted-distribution coverage. IDs are
checked for overlap; the caller remains responsible for genuinely disjoint data.
