#pragma once
#include <vector>

namespace bm3d {
// Pixel values and sigma use the same scale, conventionally 0..255.
struct Options {
    int stride = 3;
    int search_radius = 8;
    int max_group = 16;
    float hard_threshold = 2.7f;
    float hard_match_mse = 2500.f;
    float wiener_match_mse = 400.f;
    bool two_stage = true;
};
enum class Backend { cpu, cuda };
struct Result { std::vector<float> basic, final; };
Result denoise(const std::vector<float>& noisy, int width, int height,
               float sigma, const Options& options = {}, Backend backend = Backend::cpu);
bool cuda_available() noexcept;
double psnr(const std::vector<float>& reference, const std::vector<float>& estimate,
            double peak = 255.0);
} // namespace bm3d
