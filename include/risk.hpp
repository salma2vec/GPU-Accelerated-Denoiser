#pragma once
#include "bm3d.hpp"
#include <cstdint>
#include <functional>
#include <vector>

namespace bm3d {
using Denoiser = std::function<std::vector<float>(const std::vector<float>&)>;
struct RiskOptions { int probes = 8; double epsilon = .05; std::uint64_t seed = 1; };
struct RiskEstimate {
    double residual_mse = 0;
    double divergence_per_pixel = 0;
    double divergence_standard_error = 0;
    bool probe_variance_available = false;
    double sure_mse = 0;
    int denoiser_evaluations = 0;
    std::vector<double> probe_divergences;
};
// Gaussian iid sigma only. Finite antithetic differences estimate divergence;
// discontinuities, finite epsilon and model mismatch can bias this diagnostic.
RiskEstimate estimate_sure(const std::vector<float>& observed, double sigma,
                          const Denoiser& denoiser, const RiskOptions& options = {});
} // namespace bm3d
