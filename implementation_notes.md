# Numerical and implementation contract

## Inputs

The public library accepts a finite float grayscale image at least 8x8. Sigma uses the same scale as the pixels, normally 0..255. Negative pixel samples are permitted so synthetic Gaussian noise need not be clipped. Sample magnitude, sigma, and thresholds are bounded by 1e6 to avoid unsupported floating-point overflow regimes. Width times height must fit the signed integer indexing contract.

Stride is 1..8; search radius is 0..16; maximum group size is one of 1, 2, 4, 8, 16. Reference grids always include the last legal patch origin on both axes. With positive Kaiser weights, stride at most the patch width guarantees full image coverage. Sigma zero returns the input exactly.

## Algorithm

1. Compare each reference patch with legal patches in a bounded square. Keep the reference first, rank other patches by mean squared distance and then row-major position, and retain the largest power-of-two group fitting both the match threshold and group limit.
2. Apply an orthonormal DCT to each 8x8 patch and a normalized Hadamard transform across the group. Hard threshold each coefficient at `hard_threshold * sigma` and invert the transforms.
3. Aggregate overlapping estimates with a separable Kaiser window (beta 2) and inverse retained-coefficient count. The common inverse noise variance cancels in normalized aggregation.
4. Match again on the basic estimate. Compute pilot and noisy coefficients at the same selected positions. Multiply the original noisy coefficients by `pilot_power / (pilot_power + sigma_squared)`, invert, and aggregate with inverse sum of squared gains.

Zero-support groups use unit weight. No Wiener coefficient divides by zero, including positive sigma whose square underflows. The CPU reference accumulates overlaps in double precision; CUDA uses float atomics. Atomic summation order can vary, so numerical equivalence uses absolute pixel tolerances instead of bitwise equality.

## Scope

This implementation fixes patch size, uses a single transform family, has no color conversion or video motion estimation, and does not model correlated or signal-dependent noise. It is not a reproduction of all parameter profiles of the reference BM3D implementations. Search radius and group size are deliberately bounded to make the device memory footprint and tests inspectable.

The default stage thresholds are 2500 and 400 in mean squared pixel units. Rescaling an image requires rescaling sigma and both matching thresholds appropriately; the CLI is deliberately restricted to the 0..255 convention.

## CUDA ownership

Each thread owns one spatial/transform coefficient across the group. A block-wide barrier separates every shared row/column transform and scratch-buffer reuse. Matching distances are computed in parallel; one thread selects the short ordered group. Two global buffers store atomic numerators and weights. Kernel completion precedes use of the basic estimate in the second stage and host reads of the output.

The implementation prioritizes an auditable full algorithm. Parallel top-k selection, persistent device buffers, transform reuse between nearby references, and larger-image throughput remain optimization work requiring measured GPU experiments.
