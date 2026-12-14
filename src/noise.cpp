#include "noise.hpp"
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>

namespace bm3d {
void NoiseModel::validate() const {
    if (!std::isfinite(gain) || gain < 0 || gain > 1e6 ||
        !std::isfinite(read_sigma) || read_sigma < 0 || read_sigma > 1e6 ||
        !std::isfinite(offset) || std::abs(offset) > 1e6)
        throw std::invalid_argument("noise parameters must be finite; gain/read sigma in [0,1e6], abs(offset)<=1e6");
}
double NoiseModel::variance(double signal) const {
    validate();
    if (!std::isfinite(signal) || signal < 0 || signal > 1e6)
        throw std::invalid_argument("signal must be finite and in [0,1e6]");
    return gain * signal + read_sigma * read_sigma;
}
Moments sample_moments(const std::vector<float>& values) {
    if (values.size() < 2) throw std::invalid_argument("sample moments require at least two observations");
    double mean = 0, m2 = 0;
    std::size_t n = 0;
    for (float value : values) {
        if (!std::isfinite(value)) throw std::invalid_argument("nonfinite observation");
        ++n;
        const double delta = value - mean;
        mean += delta / static_cast<double>(n);
        m2 += delta * (value - mean);
    }
    return {n, mean, m2 / static_cast<double>(n - 1)};
}
std::vector<float> simulate_noise(const std::vector<float>& signal, const NoiseModel& model,
                                  std::uint64_t seed) {
    model.validate();
    for (float value : signal) {
        model.variance(value);
        if (model.gain > 0 && value / model.gain > 1e7)
            throw std::invalid_argument("Poisson rate exceeds simulation limit 1e7");
    }
    std::mt19937_64 generator(seed);
    std::normal_distribution<double> gaussian(0, 1);
    std::vector<float> output;
    output.reserve(signal.size());
    for (float value : signal) {
        double sample = value;
        if (model.gain > 0) {
            sample = 0;
            if (value > 0) {
                std::poisson_distribution<long long> poisson(value / model.gain);
                sample = model.gain * static_cast<double>(poisson(generator));
            }
        }
        if (model.read_sigma > 0) sample += model.read_sigma * gaussian(generator);
        sample += model.offset;
        if (!std::isfinite(sample) || std::abs(sample) > std::numeric_limits<float>::max())
            throw std::invalid_argument("simulated observation overflow");
        output.push_back(static_cast<float>(sample));
    }
    return output;
}
} // namespace bm3d
