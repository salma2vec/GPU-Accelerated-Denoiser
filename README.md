# GPU-Accelerated Denoiser

A two-stage collaborative image denoiser with an inspectable C++17 reference and an optional CUDA backend. The complete pipeline is implemented: local block matching, orthonormal transforms, hard thresholding, Wiener filtering, and weighted overlap-add.

This is a compact **BM3D-style research implementation** for grayscale additive white Gaussian noise. It uses 8x8 DCT patches and a normalized Walsh-Hadamard transform across groups of up to 16 patches. These choices differ from the full published BM3D profiles; quality should be measured for the intended data.

## Build and use

The CPU build needs CMake 3.20+ and a C++17 compiler. There are no image-library or Python runtime dependencies.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
./build/bm3d_denoise noisy.pgm restored.pgm 20 cpu
./build/bm3d_benchmark cpu
```

The CLI reads grayscale P2/P5 PGM images with maxval 255, accepts fractional noise standard deviation, and writes P5. The library returns unclipped float estimates; clipping and quantization happen only when writing the image. `--basic` after the backend argument runs the first stage only.

```cpp
#include "bm3d.hpp"
bm3d::Options options;
options.search_radius = 8;
auto result = bm3d::denoise(pixels, width, height, 20.0f, options);
// result.basic: hard-threshold estimate; result.final: Wiener estimate
```

## CUDA backend

```sh
cmake -S . -B build-cuda -DBM3D_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=75 -DCMAKE_BUILD_TYPE=Release
cmake --build build-cuda --parallel
ctest --test-dir build-cuda --output-on-failure
./build-cuda/bm3d_denoise noisy.pgm restored.pgm 20 cuda
```

Set the architecture for your GPU. CUDA uses one 64-thread block per reference group, cooperative patch transforms, and atomic weighted accumulation. Device allocations have scoped cleanup, and copies, kernel launches, and synchronization are checked for errors. Requesting CUDA when it is unavailable raises an error.

The CPU/CUDA equivalence test explicitly skips when no device exists. **A successful compile or a skipped test is not GPU runtime validation.** The retained measurements currently cover CPU synthetic phantoms; no GPU speedup, OpenCV comparison, real-time throughput, or natural-image quality result is claimed.

## What is checked

- DCT orthonormality, transform energy, constant-image DC coefficients, and inverse reconstruction.
- Hadamard roundtrip for every supported group size.
- Reference-patch inclusion, deterministic match ties, power-of-two groups, and boundary coverage.
- Exact zero-noise identity, zero images, subnormal noise, and an analytic single-patch Wiener result.
- Invalid dimensions, nonfinite inputs, options, and noise values.
- A seeded known-noise phantom and the complete two-stage path.
- CLI parsing and malformed-input behavior.
- Eighteen CPU/CUDA comparisons on GPU-equipped machines, covering group sizes, odd dimensions, stride, and both stages.

Run the sanitizer build as well:

```sh
cmake -S . -B build-asan -DBM3D_SANITIZE=ON -DCMAKE_BUILD_TYPE=Debug
cmake --build build-asan --parallel
ctest --test-dir build-asan --output-on-failure
```

See [implementation notes](implementation_notes.md) for the numerical contract and [benchmarks](benchmarks/README.md) for reproducible CPU results. This implementation replaces the incomplete early CUDA sketch; all current entrypoints build from this repository.

## References

- Dabov, Foi, Katkovnik and Egiazarian, [Image denoising by sparse 3D transform-domain collaborative filtering](https://webpages.tuni.fi/foi/GCF-BM3D/BM3D_TIP_2007.pdf), IEEE TIP, 2007.
- Lebrun, [An Analysis and Implementation of the BM3D Image Denoising Method](https://www.ipol.im/pub/art/2012/l-bm3d/), IPOL, 2012.

The implementation is original code written against the described mathematical operations. License: [MIT](LICENSE).
