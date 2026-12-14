# GPU-Accelerated Denoiser

Two-stage collaborative image denoising in C++17, with a CPU reference and an optional CUDA backend.

The pipeline groups similar 8x8 patches, applies an orthonormal DCT within each patch and a normalized Hadamard transform across each group, then reconstructs by weighted overlap-add. Hard thresholding produces the basic estimate; a second pass uses it for Wiener filtering. CUDA assigns one 64-thread block per reference group and accumulates overlapping estimates atomically.

## Build and run

Requires CMake 3.20+ and a C++17 compiler:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
./build/bm3d_benchmark cpu
./build/bm3d_denoise noisy.pgm restored.pgm 20 cpu
```

The CLI reads 8-bit grayscale PGM files. Noise sigma may be fractional; `--basic` after the backend argument selects the first stage. Enable CUDA with `-DBM3D_ENABLE_CUDA=ON` and set `CMAKE_CUDA_ARCHITECTURES` for your GPU.

## Results

[Nine retained CPU runs](benchmarks/README.md) use three 48x51 synthetic phantoms, three seeds, and Gaussian noise at sigma 20. Noisy PSNR was 22.02 to 22.03 dB; final ranges were **39.57 to 41.87 dB** for constant images, **28.83 to 29.71 dB** for blocks, and **35.32 to 35.54 dB** for gradient + sine.

Eleven numerical cases, seven CLI cases, and sanitizer checks passed. The CUDA backend compiled with NVIDIA CUDA 13.0.88; GPU execution remains unmeasured. Scope: a BM3D-style grayscale implementation with these transform choices; synthetic results do not establish natural-image quality or GPU speedup.

[Numerical contract](implementation_notes.md) / [Dabov et al., BM3D](https://webpages.tuni.fi/foi/GCF-BM3D/BM3D_TIP_2007.pdf) / [Lebrun's analysis](https://www.ipol.im/pub/art/2012/l-bm3d/) / [MIT license](LICENSE).
