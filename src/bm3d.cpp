#include "detail.hpp"
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <tuple>

namespace bm3d::detail {
void validate(const std::vector<float>& image, int width, int height, float sigma,
              const Options& o) {
    if (width < patch || height < patch ||
        static_cast<unsigned long long>(width) * height > std::numeric_limits<int>::max() ||
        image.size() != static_cast<std::size_t>(width) * height)
        throw std::invalid_argument("expected an image at least 8x8 with matching dimensions");
    if (!std::isfinite(sigma) || sigma < 0 || sigma > 1e6f)
        throw std::invalid_argument("sigma must be finite and in [0, 1e6]");
    if (o.stride < 1 || o.stride > patch || o.search_radius < 0 || o.search_radius > max_radius ||
        o.max_group < 1 || o.max_group > max_group || (o.max_group & (o.max_group - 1)))
        throw std::invalid_argument("stride: 1..8, radius: 0..16, group: 1,2,4,8,16");
    for (float value : {o.hard_threshold, o.hard_match_mse, o.wiener_match_mse})
        if (!std::isfinite(value) || value < 0 || value > 1e6f)
            throw std::invalid_argument("thresholds must be finite and in [0, 1e6]");
    for (float value : image)
        if (!std::isfinite(value) || std::abs(value) > 1e6f)
            throw std::invalid_argument("image samples must be finite with magnitude <= 1e6");
}
std::vector<int> reference_axis(int length, int stride) {
    std::vector<int> positions;
    for (int x = 0; x <= length - patch; x += stride) positions.push_back(x);
    if (positions.back() != length - patch) positions.push_back(length - patch);
    return positions;
}
std::vector<Position> references(int width, int height, int stride) {
    std::vector<Position> positions;
    for (int y : reference_axis(height, stride))
        for (int x : reference_axis(width, stride)) positions.push_back({x, y});
    return positions;
}
Patch dct_matrix() {
    Patch matrix{};
    const double pi = std::acos(-1.0);
    for (int k = 0; k < patch; ++k)
        for (int n = 0; n < patch; ++n)
            matrix[k * patch + n] = static_cast<float>(
                (k == 0 ? std::sqrt(1.0 / patch) : std::sqrt(2.0 / patch)) *
                std::cos(pi * (2 * n + 1) * k / (2 * patch)));
    return matrix;
}
static double bessel_i0(double x) {
    double term = 1, sum = 1;
    for (int k = 1; k < 40; ++k) {
        term *= x * x / (4.0 * k * k);
        sum += term;
        if (term < sum * 1e-15) break;
    }
    return sum;
}
Patch kaiser_window() {
    Patch window{};
    std::array<double, patch> axis{};
    for (int i = 0; i < patch; ++i) {
        const double t = 2.0 * i / (patch - 1) - 1;
        axis[i] = bessel_i0(2.0 * std::sqrt(std::max(0.0, 1 - t * t))) / bessel_i0(2.0);
    }
    for (int y = 0; y < patch; ++y)
        for (int x = 0; x < patch; ++x) window[y * patch + x] = static_cast<float>(axis[y] * axis[x]);
    return window;
}
void dct2(Patch& a, const Patch& c, bool inverse) {
    Patch temp{}, out{};
    if (!inverse) {
        for (int y = 0; y < patch; ++y)
            for (int u = 0; u < patch; ++u)
                for (int x = 0; x < patch; ++x) temp[y * patch + u] += a[y * patch + x] * c[u * patch + x];
        for (int v = 0; v < patch; ++v)
            for (int u = 0; u < patch; ++u)
                for (int y = 0; y < patch; ++y) out[v * patch + u] += c[v * patch + y] * temp[y * patch + u];
    } else {
        for (int y = 0; y < patch; ++y)
            for (int u = 0; u < patch; ++u)
                for (int v = 0; v < patch; ++v) temp[y * patch + u] += c[v * patch + y] * a[v * patch + u];
        for (int y = 0; y < patch; ++y)
            for (int x = 0; x < patch; ++x)
                for (int u = 0; u < patch; ++u) out[y * patch + x] += temp[y * patch + u] * c[u * patch + x];
    }
    a = out;
}
void hadamard(float* a, int count) {
    for (int step = 1; step < count; step *= 2)
        for (int i = 0; i < count; i += step * 2)
            for (int j = 0; j < step; ++j) {
                const float left = a[i + j], right = a[i + j + step];
                a[i + j] = left + right; a[i + j + step] = left - right;
            }
    const float scale = 1.f / std::sqrt(static_cast<float>(count));
    for (int i = 0; i < count; ++i) a[i] *= scale;
}
std::vector<Position> match(const std::vector<float>& guide, int w, int h, Position ref,
                            const Options& o, float max_mse) {
    struct Candidate { float distance; int index; };
    std::vector<Candidate> candidates;
    for (int y = std::max(0, ref.y - o.search_radius); y <= std::min(h - patch, ref.y + o.search_radius); ++y)
        for (int x = std::max(0, ref.x - o.search_radius); x <= std::min(w - patch, ref.x + o.search_radius); ++x) {
            if (x == ref.x && y == ref.y) continue;
            float distance = 0;
            for (int py = 0; py < patch; ++py)
                for (int px = 0; px < patch; ++px) {
                    const float delta = guide[(y + py) * w + x + px] - guide[(ref.y + py) * w + ref.x + px];
                    distance += delta * delta;
                }
            distance /= area;
            if (distance <= max_mse) candidates.push_back({distance, y * w + x});
        }
    std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
        return std::tie(a.distance, a.index) < std::tie(b.distance, b.index);
    });
    const int available = std::min(o.max_group, static_cast<int>(candidates.size()) + 1);
    int count = 1;
    while (count * 2 <= available) count *= 2;
    std::vector<Position> positions{ref};
    for (int i = 0; i < count - 1; ++i) positions.push_back({candidates[i].index % w, candidates[i].index / w});
    return positions;
}
static std::vector<float> stage(const std::vector<float>& noisy, const std::vector<float>& guide,
                               int w, int h, float sigma, const Options& o, bool wiener) {
    const auto matrix = dct_matrix(), window = kaiser_window();
    std::vector<double> numerator(noisy.size()), denominator(noisy.size());
    for (const auto ref : references(w, h, o.stride)) {
        const auto positions = match(guide, w, h, ref, o, wiener ? o.wiener_match_mse : o.hard_match_mse);
        const int count = static_cast<int>(positions.size());
        std::array<Patch, max_group> group{}, pilot{};
        for (int p = 0; p < count; ++p) {
            for (int y = 0; y < patch; ++y)
                for (int x = 0; x < patch; ++x) {
                    const auto index = (positions[p].y + y) * w + positions[p].x + x;
                    group[p][y * patch + x] = noisy[index];
                    pilot[p][y * patch + x] = guide[index];
                }
            dct2(group[p], matrix);
            if (wiener) dct2(pilot[p], matrix);
        }
        float support = 0;
        for (int coefficient = 0; coefficient < area; ++coefficient) {
            float values[max_group]{}, basic[max_group]{};
            for (int p = 0; p < count; ++p) { values[p] = group[p][coefficient]; basic[p] = pilot[p][coefficient]; }
            hadamard(values, count);
            if (wiener) hadamard(basic, count);
            for (int p = 0; p < count; ++p) {
                if (wiener) {
                    const float power = basic[p] * basic[p];
                    const float divisor = power + sigma * sigma;
                    const float gain = divisor > 0 ? power / divisor : 0;
                    values[p] *= gain;
                    support += gain * gain;
                } else if (std::abs(values[p]) > o.hard_threshold * sigma) support += 1;
                else values[p] = 0;
            }
            hadamard(values, count);
            for (int p = 0; p < count; ++p) group[p][coefficient] = values[p];
        }
        // The common sigma^-2 cancels in normalized overlap-add.
        const float weight = support > 1e-12f ? 1.f / support : 1.f;
        for (int p = 0; p < count; ++p) {
            dct2(group[p], matrix, true);
            for (int y = 0; y < patch; ++y)
                for (int x = 0; x < patch; ++x) {
                    const auto index = (positions[p].y + y) * w + positions[p].x + x;
                    const float weighted = weight * window[y * patch + x];
                    numerator[index] += weighted * group[p][y * patch + x];
                    denominator[index] += weighted;
                }
        }
    }
    std::vector<float> out(noisy.size());
    for (std::size_t i = 0; i < out.size(); ++i) {
        if (denominator[i] <= 0) throw std::runtime_error("uncovered pixel in overlap-add");
        out[i] = static_cast<float>(numerator[i] / denominator[i]);
    }
    return out;
}
} // namespace bm3d::detail

namespace bm3d {
Result denoise(const std::vector<float>& noisy, int width, int height, float sigma,
               const Options& options, Backend backend) {
    detail::validate(noisy, width, height, sigma, options);
    if (backend != Backend::cpu && backend != Backend::cuda) throw std::invalid_argument("invalid backend");
    if (backend == Backend::cuda) {
        if (!cuda_available()) throw std::runtime_error("CUDA backend unavailable; request CPU explicitly");
        if (sigma == 0) return {noisy, noisy};
        return detail::denoise_cuda(noisy, width, height, sigma, options);
    }
    if (sigma == 0) return {noisy, noisy};
    Result result;
    result.basic = detail::stage(noisy, noisy, width, height, sigma, options, false);
    result.final = options.two_stage ? detail::stage(noisy, result.basic, width, height, sigma, options, true) : result.basic;
    return result;
}
double psnr(const std::vector<float>& ref, const std::vector<float>& estimate, double peak) {
    if (ref.empty() || ref.size() != estimate.size() || !std::isfinite(peak) || peak <= 0)
        throw std::invalid_argument("PSNR needs equal nonempty images and a positive finite peak");
    double squared = 0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(ref[i]) || !std::isfinite(estimate[i])) throw std::invalid_argument("PSNR input is nonfinite");
        const double delta = static_cast<double>(ref[i]) - estimate[i];
        squared += delta * delta;
    }
    return squared == 0 ? std::numeric_limits<double>::infinity()
        : 20 * std::log10(peak) - 10 * std::log10(squared / ref.size());
}
#ifndef BM3D_WITH_CUDA
bool cuda_available() noexcept { return false; }
namespace detail {
Result denoise_cuda(const std::vector<float>&, int, int, float, const Options&) {
    throw std::runtime_error("built without CUDA support");
}
}
#endif
} // namespace bm3d
