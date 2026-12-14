#include "coverage.hpp"
#include <algorithm>
#include <cmath>
#include <set>
#include <stdexcept>

namespace bm3d {
double maximum_residual(const std::vector<float>& truth, const std::vector<float>& estimate) {
    if (truth.empty() || truth.size() != estimate.size()) throw std::invalid_argument("residual images require equal nonempty shapes");
    double result = 0;
    for (std::size_t i = 0; i < truth.size(); ++i) {
        if (!std::isfinite(truth[i]) || !std::isfinite(estimate[i])) throw std::invalid_argument("nonfinite residual image");
        result = std::max(result, std::abs(static_cast<double>(truth[i]) - estimate[i]));
    }
    return result;
}
ResidualCalibration calibrate_residuals(const std::vector<ResidualExample>& examples, double alpha) {
    if (!std::isfinite(alpha) || alpha <= 0 || alpha >= 1 || examples.size() > 1000000)
        throw std::invalid_argument("alpha must be in (0,1); at most one million calibration images");
    ResidualCalibration output;
    output.alpha = alpha; output.calibration_count = examples.size();
    std::set<std::string> ids;
    for (const auto& example : examples) {
        if (example.id.empty() || !ids.insert(example.id).second) throw std::invalid_argument("calibration IDs must be unique and nonempty");
        output.calibration_ids.push_back(example.id);
        output.sorted_scores.push_back(maximum_residual(example.truth, example.estimate));
    }
    std::sort(output.sorted_scores.begin(), output.sorted_scores.end());
    const long double rank = std::ceil((static_cast<long double>(examples.size()) + 1) * (1 - static_cast<long double>(alpha)));
    output.order_rank = static_cast<std::size_t>(rank);
    if (output.order_rank <= examples.size()) output.radius = output.sorted_scores[output.order_rank - 1];
    return output;
}
CoverageAudit audit_coverage(const ResidualCalibration& calibration, const std::vector<ResidualExample>& heldout) {
    if (heldout.empty()) throw std::invalid_argument("held-out audit must not be empty");
    if (!std::isfinite(calibration.alpha) || calibration.alpha <= 0 || calibration.alpha >= 1 ||
        calibration.calibration_count != calibration.sorted_scores.size() ||
        calibration.calibration_count != calibration.calibration_ids.size())
        throw std::invalid_argument("invalid residual calibration record");
    const auto rank = static_cast<std::size_t>(std::ceil((static_cast<long double>(calibration.calibration_count) + 1) * (1 - static_cast<long double>(calibration.alpha))));
    if (calibration.order_rank != rank || (calibration.radius.has_value() != (rank <= calibration.calibration_count)))
        throw std::invalid_argument("calibration rank/radius inconsistency");
    if (!std::is_sorted(calibration.sorted_scores.begin(), calibration.sorted_scores.end())) throw std::invalid_argument("unsorted residual scores");
    for (double score : calibration.sorted_scores) if (!std::isfinite(score) || score < 0) throw std::invalid_argument("invalid residual score");
    if (calibration.radius && *calibration.radius != calibration.sorted_scores[rank - 1]) throw std::invalid_argument("calibration radius differs from order statistic");
    std::set<std::string> ids(calibration.calibration_ids.begin(), calibration.calibration_ids.end());
    if (ids.size() != calibration.calibration_count || ids.count("")) throw std::invalid_argument("invalid calibration IDs");
    CoverageAudit audit;
    audit.bounded = calibration.radius.has_value();
    for (const auto& example : heldout) {
        if (example.id.empty() || !ids.insert(example.id).second) throw std::invalid_argument("held-out IDs overlap calibration or each other");
        const double score = maximum_residual(example.truth, example.estimate);
        audit.scores.push_back(score); ++audit.count;
        if (!calibration.radius || score <= *calibration.radius) ++audit.covered;
    }
    return audit;
}
} // namespace bm3d
