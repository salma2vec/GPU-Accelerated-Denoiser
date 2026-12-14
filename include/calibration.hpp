#pragma once
#include "noise.hpp"
#include <vector>

namespace bm3d {
struct FlatObservation { std::size_t samples; double mean; double variance; };
struct CalibrationResult {
    NoiseModel model;
    int iterations = 0;
    double residual_rmse = 0;
    bool gain_at_boundary = false;
    bool read_variance_at_boundary = false;
    std::vector<double> predicted_variances, residuals, weights;
};
// Repeated uniform exposures: Var(Y) = gain * (E[Y] - offset) + read_sigma^2.
// Offset is supplied independently. Robust IRLS + nonnegative weighted LS;
// residual diagnostics are not parameter-confidence intervals.
CalibrationResult fit_noise(const std::vector<FlatObservation>& observations,
                            double offset = 0, int iterations = 30, double huber = 1.5);
FlatObservation flat_observation(const std::vector<float>& repeated_samples);
} // namespace bm3d
