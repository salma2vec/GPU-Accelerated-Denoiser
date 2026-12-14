#include "risk.hpp"
#include "detail.hpp"
#include <set>
#include <cmath>
#include <random>
#include <stdexcept>

namespace bm3d {
RiskEstimate estimate_sure(const std::vector<float>& observed, double sigma,
                          const Denoiser& denoiser, const RiskOptions& options) {
    if (observed.empty() || !denoiser || !std::isfinite(sigma) || sigma < 0 || sigma > 1e6 ||
        options.probes < 1 || options.probes > 1024 || !std::isfinite(options.epsilon) || options.epsilon <= 0 || options.epsilon > 1e6)
        throw std::invalid_argument("invalid SURE image, Gaussian sigma or probe configuration");
    for (float value : observed) if (!std::isfinite(value) || std::abs(value) > 1e6)
        throw std::invalid_argument("SURE observations must be finite with magnitude <=1e6");
    RiskEstimate result;
    auto evaluate = [&](const std::vector<float>& values) {
        auto output = denoiser(values); ++result.denoiser_evaluations;
        if (output.size() != observed.size()) throw std::invalid_argument("denoiser changed image shape");
        for (float value : output) if (!std::isfinite(value) || std::abs(value) > 1e12)
            throw std::invalid_argument("denoiser returned invalid values");
        return output;
    };
    const auto estimate = evaluate(observed);
    const double count = static_cast<double>(observed.size());
    for (std::size_t i = 0; i < observed.size(); ++i) {
        const double difference = estimate[i] - static_cast<double>(observed[i]);
        result.residual_mse += difference * difference / count;
    }
    std::mt19937_64 generator(options.seed);
    double mean = 0, m2 = 0;
    for (int probe = 0; probe < options.probes; ++probe) {
        auto plus = observed, minus = observed;
        std::vector<int> signs(observed.size());
        for (std::size_t i = 0; i < observed.size(); ++i) {
            signs[i] = generator() & 1 ? 1 : -1;
            plus[i] = static_cast<float>(observed[i] + options.epsilon * signs[i]);
            minus[i] = static_cast<float>(observed[i] - options.epsilon * signs[i]);
            const double realized = signs[i] * (static_cast<double>(plus[i]) - minus[i]);
            if (std::abs(realized / (2*options.epsilon) - 1.) > .01)
                throw std::invalid_argument("SURE epsilon is too small for observation float resolution");
        }
        const auto high = evaluate(plus), low = evaluate(minus);
        double divergence = 0;
        for (std::size_t i = 0; i < observed.size(); ++i)
            divergence += signs[i] * (static_cast<double>(high[i]) - low[i]) / (2 * options.epsilon * count);
        result.probe_divergences.push_back(divergence);
        const double delta = divergence - mean;
        mean += delta / (probe + 1); m2 += delta * (divergence - mean);
    }
    result.divergence_per_pixel = mean;
    result.probe_variance_available = options.probes > 1;
    result.divergence_standard_error = options.probes > 1 ? std::sqrt(m2 / (options.probes - 1) / options.probes) : 0.;
    result.sure_mse = result.residual_mse + 2*sigma*sigma*mean - sigma*sigma;
    if (!std::isfinite(result.sure_mse)) throw std::runtime_error("nonfinite SURE result");
    return result;
}
RiskSelection select_options(const std::vector<float>& observed, int width, int height, float sigma,
                             const std::vector<OptionCandidate>& candidates, const RiskOptions& risk, Backend backend) {
    if (candidates.empty() || candidates.size() > 64) throw std::invalid_argument("need 1..64 candidate option sets");
    std::set<std::string> labels;
    for (const auto& candidate : candidates) {
        if (candidate.label.empty() || candidate.label.size() > 80 || !labels.insert(candidate.label).second)
            throw std::invalid_argument("candidate labels must be unique nonempty strings of at most 80 bytes");
        detail::validate(observed, width, height, sigma, candidate.options);
    }
    RiskSelection selection;
    double best = 0;
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        Result base;
        bool first = true;
        auto denoiser = [&](const auto& image) {
            auto output = denoise(image, width, height, sigma, candidates[i].options, backend);
            if (first) { base = output; first = false; }
            return output.final;
        };
        // Reset the same seed for every candidate: common random probes.
        const auto estimate = estimate_sure(observed, sigma, denoiser, risk);
        selection.candidates.push_back({candidates[i].label, candidates[i].options, estimate});
        selection.denoiser_evaluations += estimate.denoiser_evaluations;
        if (i == 0 || estimate.sure_mse < best) {
            best = estimate.sure_mse; selection.selected_index = i; selection.selected_result = std::move(base);
        }
    }
    return selection;
}
} // namespace bm3d
