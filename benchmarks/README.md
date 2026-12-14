# Retained CPU experiment

Run `./build/bm3d_benchmark cpu` after the Release build. [cpu_reference.csv](cpu_reference.csv) retains all nine runs; [environment.json](environment.json) records the compiler and timing scope.

Each 48x51 phantom receives unclipped additive white Gaussian noise at sigma 20, with seeds 11, 29, and 47. No training, image selection, or parameter search is performed. The three phantoms are a constant, piecewise-constant blocks, and a smooth gradient plus sine wave.

| Phantom | Noisy PSNR (dB) | Final PSNR range (dB) |
|---|---:|---:|
| Constant | 22.02–22.03 | 39.57–41.87 |
| Blocks | 22.02–22.03 | 28.83–29.71 |
| Gradient + sine | 22.02–22.03 | 35.32–35.54 |

The Wiener stage does not improve every fixture relative to the basic stage: the constant phantom at seed 29 drops from 40.88 to 40.49 dB. Both estimates and all outcomes remain in the CSV.

These are small synthetic correctness/quality fixtures. They establish that the implemented pipeline suppresses known noise on these inputs. They do not establish natural-image performance, speedup over another implementation, video throughput, or GPU acceleration. Timings are single end-to-end measurements on a shared CPU environment, without a controlled performance comparison.

Local checks passed 11 C++ correctness cases and seven black-box CLI cases. AddressSanitizer and UndefinedBehaviorSanitizer passed with leak detection disabled because this executor runs under ptrace; the CI sanitizer job leaves leak detection enabled. CUDA 13.0.88 and GCC 14.2 compiled and linked the full backend. GPU execution and the 18 equivalence cases require a machine with a compatible NVIDIA device.
