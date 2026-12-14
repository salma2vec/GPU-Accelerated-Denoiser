#pragma once
#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace bm3d {
struct ResidualExample {
    std::string id;
    std::vector<float> truth, estimate;
};
struct ResidualCalibration {
    std::size_t calibration_count = 0;
    std::size_t order_rank = 0;
    double alpha = .1;
    std::optional<double> radius;
    std::vector<std::string> calibration_ids;
    std::vector<double> sorted_scores;
};
double maximum_residual(const std::vector<float>& truth, const std::vector<float>& estimate);
// One score per image: max absolute pixel residual. The finite-sample order
// statistic requires exchangeable calibration/new examples and a frozen
// estimator. No claim of conditional or distribution-shift coverage.
ResidualCalibration calibrate_residuals(const std::vector<ResidualExample>& examples, double alpha);
struct CoverageAudit { std::size_t count = 0, covered = 0; bool bounded = false; std::vector<double> scores; };
CoverageAudit audit_coverage(const ResidualCalibration& calibration, const std::vector<ResidualExample>& heldout);
} // namespace bm3d
