#include "calibration.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace bm3d {
namespace {
double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    const auto n = values.size();
    return n % 2 ? values[n / 2] : (values[n / 2 - 1] + values[n / 2]) / 2.;
}
std::pair<double,double> constrained_fit(const std::vector<double>& x, const std::vector<double>& y,
                                        const std::vector<double>& weight) {
    double sw = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        sw += weight[i]; sx += weight[i] * x[i]; sy += weight[i] * y[i];
        sxx += weight[i] * x[i] * x[i]; sxy += weight[i] * x[i] * y[i];
    }
    std::vector<std::pair<double,double>> candidates{{0., std::max(0., sy / sw)}};
    if (sxx > 0) candidates.emplace_back(std::max(0., sxy / sxx), 0.);
    const double determinant = sw * sxx - sx * sx;
    if (determinant > std::numeric_limits<double>::epsilon() * sw * sxx * 16) {
        const double a = (sw * sxy - sx * sy) / determinant;
        const double b = (sy - a * sx) / sw;
        if (a >= 0 && b >= 0) candidates.emplace_back(a, b);
    }
    double best = std::numeric_limits<double>::infinity();
    std::pair<double,double> selected;
    for (auto candidate : candidates) {
        double objective = 0;
        for (std::size_t i = 0; i < x.size(); ++i) {
            const double residual = y[i] - candidate.first * x[i] - candidate.second;
            objective += weight[i] * residual * residual;
        }
        if (objective < best) { best = objective; selected = candidate; }
    }
    return selected;
}
}
FlatObservation flat_observation(const std::vector<float>& samples) {
    const auto moments = sample_moments(samples);
    return {moments.count, moments.mean, moments.variance};
}
CalibrationResult fit_noise(const std::vector<FlatObservation>& observations, double offset,
                            int iterations, double huber) {
    NoiseModel{0,0,offset}.validate();
    if (observations.size() < 3 || observations.size() > 512 || iterations < 1 || iterations > 100 ||
        !std::isfinite(huber) || huber <= 0)
        throw std::invalid_argument("calibration requires 3..512 groups, 1..100 iterations and positive Huber threshold");
    std::vector<double> x, y, slopes, intercepts;
    for (const auto& row : observations) {
        if (row.samples < 3 || row.samples > 1000000000 || !std::isfinite(row.mean) ||
            !std::isfinite(row.variance) || row.variance < 0 || row.variance > 1e12 || std::abs(row.mean) > 1e6)
            throw std::invalid_argument("invalid repeated-flat observation");
        x.push_back(std::max(row.mean - offset, 0.)); y.push_back(row.variance);
    }
    const auto limits = std::minmax_element(x.begin(), x.end());
    if (*limits.second - *limits.first < 1e-6 * std::max(1., *limits.second))
        throw std::invalid_argument("flat levels do not identify separate shot and read noise");
    for (std::size_t i = 0; i < x.size(); ++i) for (std::size_t j = i+1; j < x.size(); ++j)
        if (std::abs(x[i] - x[j]) > 1e-10) slopes.push_back((y[i]-y[j])/(x[i]-x[j]));
    double gain = std::max(0., median(slopes));
    for (std::size_t i = 0; i < x.size(); ++i) intercepts.push_back(y[i] - gain*x[i]);
    double read_variance = std::max(0., median(intercepts));
    const double floor = std::max(1e-12, median(y) * .01);
    CalibrationResult result;
    std::vector<double> weights(x.size());
    for (int step = 0; step < iterations; ++step) {
        for (std::size_t i = 0; i < x.size(); ++i) {
            const double predicted = std::max(gain * x[i] + read_variance, floor);
            const double standard_error = predicted * std::sqrt(2. / (observations[i].samples - 1));
            const double standardized = std::abs(y[i] - gain * x[i] - read_variance) / standard_error;
            const double robust = standardized > huber ? huber / standardized : 1.;
            weights[i] = robust / (standard_error * standard_error);
        }
        const auto fitted = constrained_fit(x, y, weights);
        const double change = std::abs(fitted.first - gain) + std::abs(fitted.second - read_variance);
        gain = fitted.first; read_variance = fitted.second; result.iterations = step + 1;
        if (change < 1e-10 * (1 + gain + read_variance)) break;
    }
    result.model = {gain, std::sqrt(read_variance), offset}; result.model.validate();
    result.gain_at_boundary = gain == 0; result.read_variance_at_boundary = read_variance == 0;
    result.weights = weights;
    double squared = 0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        const double prediction = gain * x[i] + read_variance;
        result.predicted_variances.push_back(prediction);
        result.residuals.push_back(y[i] - prediction);
        squared += (y[i]-prediction)*(y[i]-prediction);
    }
    result.residual_rmse = std::sqrt(squared / x.size());
    return result;
}
} // namespace bm3d
