#include "vst.hpp"
#include "detail.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace bm3d {
namespace {
constexpr double max_photons = 512.;
constexpr double pi = 3.1415926535897932384626433832795;
double interpolate(const std::vector<double>& x, const std::vector<double>& y, double value) {
    const auto found = std::lower_bound(x.begin(), x.end(), value);
    if (found == x.begin()) return y.front();
    if (found == x.end()) return y.back();
    const auto i = static_cast<std::size_t>(found - x.begin());
    const double ratio = (value - x[i-1]) / (x[i] - x[i-1]);
    return y[i-1] + ratio * (y[i] - y[i-1]);
}
}
VarianceStabilizer::VarianceStabilizer(NoiseModel model, int grid_points, int gaussian_intervals) : model_(model) {
    model_.validate();
    if (grid_points < 65 || grid_points > 8193 || gaussian_intervals < 32 || gaussian_intervals > 8192 || gaussian_intervals % 2)
        throw std::invalid_argument("VST grid in [65,8193]; even Gaussian intervals in [32,8192]");
    if (model_.gain == 0) return;
    normalized_read_ = model_.read_sigma / model_.gain;
    if (!std::isfinite(normalized_read_) || normalized_read_ > 64)
        throw std::invalid_argument("numerical VST supports read_sigma/gain <= 64");
    const int max_count = static_cast<int>(std::ceil(max_photons + 12 * std::sqrt(max_photons + 1) + 32));
    std::vector<double> conditional(static_cast<std::size_t>(max_count + 1));
    const double step = 16. / gaussian_intervals;
    for (int k = 0; k <= max_count; ++k) {
        if (normalized_read_ == 0) {
            conditional[k] = 2 * std::sqrt(k + .375);
            continue;
        }
        double total = 0;
        for (int j = 0; j <= gaussian_intervals; ++j) {
            const double t = -8 + j * step;
            const double weight = (j == 0 || j == gaussian_intervals) ? 1. : j % 2 ? 4. : 2.;
            const double transformed = 2 * std::sqrt(std::max(k + normalized_read_ * t + .375 + normalized_read_ * normalized_read_, 0.));
            total += weight * std::exp(-.5 * t * t) / std::sqrt(2 * pi) * transformed;
        }
        conditional[k] = total * step / 3.;
    }
    photons_.reserve(grid_points); expectation_.reserve(grid_points);
    for (int i = 0; i < grid_points; ++i) {
        const double ratio = static_cast<double>(i) / (grid_points - 1);
        const double mean = max_photons * ratio * ratio;
        double probability = std::exp(-mean), total = probability * conditional[0], mass = probability;
        for (int k = 1; k <= max_count; ++k) {
            probability *= mean / k;
            total += probability * conditional[k]; mass += probability;
        }
        if (std::abs(mass - 1.) > 1e-10) throw std::runtime_error("Poisson truncation mass check failed");
        const double expectation = total / mass;
        if (!expectation_.empty() && expectation <= expectation_.back())
            throw std::runtime_error("nonmonotone VST expectation grid");
        photons_.push_back(mean); expectation_.push_back(expectation);
    }
}
double VarianceStabilizer::forward(double observation) const {
    if (!std::isfinite(observation) || std::abs(observation) > 1e12)
        throw std::invalid_argument("observation must be finite with magnitude <=1e12");
    const double transformed = model_.gain == 0
        ? (observation - model_.offset) / (model_.read_sigma > 0 ? model_.read_sigma : 1.)
        : 2 * std::sqrt(std::max((observation - model_.offset) / model_.gain + .375 + normalized_read_ * normalized_read_, 0.));
    if (!std::isfinite(transformed)) throw std::invalid_argument("noise scale is too small for finite transformed observations");
    return transformed;
}
double VarianceStabilizer::inverse(double stabilized, InverseMode mode) const {
    if (!std::isfinite(stabilized) || std::abs(stabilized) > 1e12)
        throw std::invalid_argument("stabilized value must be finite with magnitude <=1e12");
    if (mode != InverseMode::algebraic && mode != InverseMode::expectation)
        throw std::invalid_argument("unknown inverse mode");
    if (model_.gain == 0) return stabilized * (model_.read_sigma > 0 ? model_.read_sigma : 1.);
    if (mode == InverseMode::algebraic)
        return model_.gain * std::max(stabilized * std::max(stabilized, 0.) / 4. - .375 - normalized_read_ * normalized_read_, 0.);
    if (stabilized <= expectation_.front()) return 0.;
    if (stabilized <= expectation_.back()) return model_.gain * interpolate(expectation_, photons_, stabilized);
    // Asymptotic inverse, anchored continuously at the numerical table endpoint.
    // The correction tends to zero with the ratio of endpoint/value squared.
    const double raw = stabilized * stabilized / 4. - .125 - normalized_read_ * normalized_read_;
    const double endpoint = expectation_.back() * expectation_.back() / 4. - .125 - normalized_read_ * normalized_read_;
    const double ratio = expectation_.back() / stabilized;
    return model_.gain * std::max(raw + (max_photons - endpoint) * ratio * ratio, 0.);
}
double VarianceStabilizer::expected_transform(double signal) const {
    model_.variance(signal);
    if (model_.gain == 0) {
        const double expectation = signal / (model_.read_sigma > 0 ? model_.read_sigma : 1.);
        if (!std::isfinite(expectation)) throw std::invalid_argument("noise scale is too small for a finite expectation");
        return expectation;
    }
    const double photons = signal / model_.gain;
    if (photons > max_photons) throw std::invalid_argument("expectation lookup limited to 512 mean photons");
    return interpolate(photons_, expectation_, photons);
}
double VarianceStabilizer::stabilized_sigma() const {
    return model_.gain > 0 || model_.read_sigma > 0 ? 1. : 0.;
}
bool VarianceStabilizer::uses_asymptotic_inverse(double value) const {
    return model_.gain > 0 && value > expectation_.back();
}
Options unit_noise_options() {
    Options options;
    options.hard_match_mse = 4.f;
    options.wiener_match_mse = .64f;
    return options;
}
NoiseResult denoise_noise(const std::vector<float>& observed, int width, int height,
                         const NoiseModel& model, const Options& options, Backend backend, InverseMode inverse) {
    detail::validate(observed, width, height, 0, options);
    VarianceStabilizer transform(model);
    std::vector<float> stabilized;
    stabilized.reserve(observed.size());
    NoiseResult result;
    result.stabilized_noise_sigma = transform.stabilized_sigma();
    for (float value : observed) {
        const double transformed = transform.forward(value);
        if (model.gain > 0 && transformed == 0) ++result.clipped_transform_inputs;
        stabilized.push_back(static_cast<float>(transformed));
    }
    result.estimate = denoise(stabilized, width, height, static_cast<float>(result.stabilized_noise_sigma), options, backend);
    for (auto* image : {&result.estimate.basic, &result.estimate.final}) {
        for (float& value : *image) {
            if (inverse == InverseMode::expectation && transform.uses_asymptotic_inverse(value))
                ++result.asymptotic_inverse_outputs;
            const double estimate = transform.inverse(value, inverse);
            if (!std::isfinite(estimate) || std::abs(estimate) > 1e12)
                throw std::runtime_error("inverse estimate overflow");
            value = static_cast<float>(estimate);
        }
    }
    return result;
}
} // namespace bm3d
