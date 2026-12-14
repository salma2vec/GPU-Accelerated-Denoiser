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
    const NoiseModel& model() const { return model_; }
private:
    NoiseModel model_;
    double normalized_read_ = 0;
    std::vector<double> photons_, expectation_;
};
} // namespace bm3d
