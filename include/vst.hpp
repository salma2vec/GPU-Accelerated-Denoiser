#pragma once
#include "noise.hpp"
#include <vector>

namespace bm3d {
enum class InverseMode { algebraic, expectation };
class VarianceStabilizer {
public:
    explicit VarianceStabilizer(NoiseModel model, int grid_points = 1025, int gaussian_intervals = 512);
    double forward(double observation) const;
    // Returns latent signal, excluding offset. Expectation mode numerically
    // inverts E[forward(Y)|signal] on photon means 0..512, then uses an
    // asymptotic approximation. It is not an exact unbiased denoiser.
    double inverse(double stabilized, InverseMode mode = InverseMode::expectation) const;
    double expected_transform(double signal) const;
    double stabilized_sigma() const;
    bool uses_asymptotic_inverse(double value) const;
    const NoiseModel& model() const { return model_; }
private:
    NoiseModel model_;
    double normalized_read_ = 0;
    std::vector<double> photons_, expectation_;
};
Options unit_noise_options();
struct NoiseResult {
    Result estimate;
    std::size_t clipped_transform_inputs = 0;
    std::size_t asymptotic_inverse_outputs = 0;
    double stabilized_noise_sigma = 0;
};
NoiseResult denoise_noise(const std::vector<float>& observed, int width, int height,
                         const NoiseModel& model, const Options& options = unit_noise_options(),
                         Backend backend = Backend::cpu, InverseMode inverse = InverseMode::expectation);
} // namespace bm3d
