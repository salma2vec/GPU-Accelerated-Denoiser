#pragma once
#include "bm3d.hpp"
#include <cstddef>
#include <cstdint>
#include <vector>

namespace bm3d {
// Observation units: y = gain * Poisson(signal / gain) + N(0, read_sigma^2)
// + offset. signal is nonnegative and excludes the sensor offset. gain == 0
// denotes additive Gaussian noise. No quantization, clipping or spatial noise.
struct NoiseModel {
    double gain = 1.;
    double read_sigma = 0.;
    double offset = 0.;
    void validate() const;
    double variance(double signal) const;
};
struct Moments { std::size_t count; double mean; double variance; };
Moments sample_moments(const std::vector<float>& values);
std::vector<float> simulate_noise(const std::vector<float>& signal, const NoiseModel& model,
                                  std::uint64_t seed);
} // namespace bm3d
