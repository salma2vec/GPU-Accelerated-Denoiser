#pragma once
#include "calibration.hpp"
#include <istream>
#include <ostream>

namespace bm3d {
struct NoiseProfile { NoiseModel model; std::size_t calibration_groups = 0; };
void write_profile(std::ostream& stream, const NoiseProfile& profile);
NoiseProfile read_profile(std::istream& stream);
std::vector<FlatObservation> read_flat_csv(std::istream& stream);
} // namespace bm3d
