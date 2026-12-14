#pragma once
#include "bm3d.hpp"
#include <array>
#include <cmath>
#include <vector>

namespace bm3d::detail {
constexpr int patch = 8, area = 64, max_group = 16, max_radius = 16;
using Patch = std::array<float, area>;
struct Position { int x, y; };
std::vector<int> reference_axis(int length, int stride);
std::vector<Position> references(int width, int height, int stride);
Patch dct_matrix();
Patch kaiser_window();
void dct2(Patch& values, const Patch& matrix, bool inverse = false);
void hadamard(float* values, int count);
std::vector<Position> match(const std::vector<float>& guide, int width, int height,
                            Position reference, const Options& options, float max_mse);
void validate(const std::vector<float>& image, int width, int height,
              float sigma, const Options& options);
Result denoise_cuda(const std::vector<float>& noisy, int width, int height,
                    float sigma, const Options& options);
} // namespace bm3d::detail
