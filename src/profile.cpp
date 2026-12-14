#include "profile.hpp"
#include <cmath>
#include <iomanip>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>

namespace bm3d {
namespace {
double number(const std::string& value) {
    std::size_t used = 0;
    double result;
    try { result = std::stod(value, &used); }
    catch (const std::exception&) { throw std::invalid_argument("invalid profile/CSV number"); }
    if (used != value.size() || !std::isfinite(result)) throw std::invalid_argument("invalid profile/CSV number");
    return result;
}
void strip_cr(std::string& line) { if (!line.empty() && line.back() == '\r') line.pop_back(); }
}
void write_profile(std::ostream& stream, const NoiseProfile& profile) {
    profile.model.validate();
    if (profile.calibration_groups > 512) throw std::invalid_argument("too many profile calibration groups");
    stream << "BM3D_NOISE_PROFILE_V1\n" << std::setprecision(17)
           << "gain=" << profile.model.gain << '\n' << "read_sigma=" << profile.model.read_sigma << '\n'
           << "offset=" << profile.model.offset << '\n' << "calibration_groups=" << profile.calibration_groups << '\n';
    if (!stream) throw std::runtime_error("failed to write noise profile");
}
NoiseProfile read_profile(std::istream& stream) {
    std::string line;
    if (!std::getline(stream, line)) throw std::invalid_argument("empty noise profile");
    strip_cr(line);
    if (line != "BM3D_NOISE_PROFILE_V1") throw std::invalid_argument("unsupported noise profile version");
    std::map<std::string, double> fields;
    std::size_t bytes = line.size();
    while (std::getline(stream, line)) {
        bytes += line.size() + 1;
        if (bytes > 65536) throw std::invalid_argument("noise profile exceeds 64 KiB");
        strip_cr(line);
        const auto split = line.find('=');
        if (split == std::string::npos) throw std::invalid_argument("invalid noise profile field");
        const auto key = line.substr(0, split);
        if (key != "gain" && key != "read_sigma" && key != "offset" && key != "calibration_groups")
            throw std::invalid_argument("unknown noise profile field");
        if (!fields.emplace(key, number(line.substr(split + 1))).second)
            throw std::invalid_argument("duplicate noise profile field");
    }
    if (fields.size() != 4) throw std::invalid_argument("missing noise profile field");
    const double groups = fields.at("calibration_groups");
    if (groups < 0 || groups > 512 || std::floor(groups) != groups) throw std::invalid_argument("invalid calibration group count");
    NoiseProfile result{{fields.at("gain"), fields.at("read_sigma"), fields.at("offset")}, static_cast<std::size_t>(groups)};
    result.model.validate(); return result;
}
std::vector<FlatObservation> read_flat_csv(std::istream& stream) {
    std::string line;
    if (!std::getline(stream, line)) throw std::invalid_argument("empty calibration CSV");
    strip_cr(line);
    if (line != "group,value") throw std::invalid_argument("CSV header must be group,value");
    std::map<unsigned, std::vector<float>> groups;
    std::size_t bytes = line.size(), rows = 0;
    while (std::getline(stream, line)) {
        bytes += line.size() + 1;
        if (bytes > 32 * 1024 * 1024 || ++rows > 1000000) throw std::invalid_argument("calibration CSV size limit exceeded");
        strip_cr(line);
        const auto comma = line.find(',');
        if (comma == std::string::npos || line.find(',', comma + 1) != std::string::npos)
            throw std::invalid_argument("CSV rows need exactly group,value");
        const double group = number(line.substr(0, comma));
        const double value = number(line.substr(comma + 1));
        if (group < 0 || group > 1000000 || std::floor(group) != group || std::abs(value) > 1e6)
            throw std::invalid_argument("invalid calibration group or observation");
        groups[static_cast<unsigned>(group)].push_back(static_cast<float>(value));
        if (groups.size() > 512) throw std::invalid_argument("too many calibration groups");
    }
    std::vector<FlatObservation> output;
    for (const auto& group : groups) output.push_back(flat_observation(group.second));
    if (output.size() < 3) throw std::invalid_argument("calibration needs at least three flat levels");
    return output;
}
} // namespace bm3d
