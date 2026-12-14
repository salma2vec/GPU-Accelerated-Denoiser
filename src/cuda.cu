#include "detail.hpp"
#include <cuda_runtime.h>
#include <math_constants.h>
#include <algorithm>
#include <stdexcept>
#include <string>

namespace bm3d {
bool cuda_available() noexcept {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}
namespace detail {
namespace {
void checked(cudaError_t error, const char* operation) {
    if (error != cudaSuccess) throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(error));
}
template<class T> class DeviceBuffer {
public:
    T* data = nullptr;
    explicit DeviceBuffer(std::size_t count) { checked(cudaMalloc(reinterpret_cast<void**>(&data), count * sizeof(T)), "cudaMalloc"); }
    ~DeviceBuffer() { if (data) cudaFree(data); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};
// Every thread calls these routines; barriers protect shared-memory reuse.
__device__ void forward(float* group, float* temp, int count, const float* c, int tid) {
    const int y = tid / patch, u = tid % patch;
    for (int p = 0; p < count; ++p) {
        float sum = 0;
        for (int x = 0; x < patch; ++x) sum += group[p * area + y * patch + x] * c[u * patch + x];
        temp[p * area + tid] = sum;
    }
    __syncthreads();
    for (int p = 0; p < count; ++p) {
        float sum = 0;
        for (int k = 0; k < patch; ++k) sum += c[y * patch + k] * temp[p * area + k * patch + u];
        group[p * area + tid] = sum;
    }
    __syncthreads();
}
__device__ void inverse(float* group, float* temp, int count, const float* c, int tid) {
    const int y = tid / patch, x = tid % patch;
    for (int p = 0; p < count; ++p) {
        float sum = 0;
        for (int v = 0; v < patch; ++v) sum += c[v * patch + y] * group[p * area + v * patch + x];
        temp[p * area + tid] = sum;
    }
    __syncthreads();
    for (int p = 0; p < count; ++p) {
        float sum = 0;
        for (int u = 0; u < patch; ++u) sum += temp[p * area + y * patch + u] * c[u * patch + x];
        group[p * area + tid] = sum;
    }
    __syncthreads();
}
__device__ void group_transform(float* values, int count) {
    for (int step = 1; step < count; step *= 2)
        for (int i = 0; i < count; i += step * 2)
            for (int j = 0; j < step; ++j) {
                const float a = values[i + j], b = values[i + j + step];
                values[i + j] = a + b; values[i + j + step] = a - b;
            }
    const float scale = 1.f / sqrtf(static_cast<float>(count));
    for (int p = 0; p < count; ++p) values[p] *= scale;
}
__global__ void collaborative(const float* noisy, const float* guide, int w, int h,
                              float sigma, Options o, bool wiener, const Position* refs,
                              const float* c, const float* window, float* numerator, float* denominator) {
    const int tid = threadIdx.x;
    const Position ref = refs[blockIdx.x];
    constexpr int candidates_max = (2 * max_radius + 1) * (2 * max_radius + 1);
    __shared__ float distances[candidates_max];
    __shared__ int ids[max_group], count;
    __shared__ float group[max_group * area], pilot[max_group * area], temp[max_group * area];
    __shared__ float partial[area], weight;
    const int x0 = max(0, ref.x - o.search_radius), x1 = min(w - patch, ref.x + o.search_radius);
    const int y0 = max(0, ref.y - o.search_radius), y1 = min(h - patch, ref.y + o.search_radius);
    const int nx = x1 - x0 + 1, candidates = nx * (y1 - y0 + 1);
    const float limit = wiener ? o.wiener_match_mse : o.hard_match_mse;
    for (int candidate = tid; candidate < candidates; candidate += area) {
        const int x = x0 + candidate % nx, y = y0 + candidate / nx;
        float distance = 0;
        for (int py = 0; py < patch; ++py)
            for (int px = 0; px < patch; ++px) {
                const float delta = guide[(y + py) * w + x + px] - guide[(ref.y + py) * w + ref.x + px];
                distance += delta * delta;
            }
        distance /= area;
        distances[candidate] = (x == ref.x && y == ref.y) || distance > limit ? CUDART_INF_F : distance;
    }
    __syncthreads();
    if (tid == 0) {
        ids[0] = ref.y * w + ref.x;
        int selected = 1;
        while (selected < o.max_group) {
            int best = -1; float distance = CUDART_INF_F;
            // Row-major traversal implements the CPU tie break.
            for (int candidate = 0; candidate < candidates; ++candidate)
                if (distances[candidate] < distance) { distance = distances[candidate]; best = candidate; }
            if (best < 0) break;
            ids[selected++] = (y0 + best / nx) * w + x0 + best % nx;
            distances[best] = CUDART_INF_F;
        }
        count = 1;
        while (2 * count <= selected) count *= 2;
    }
    __syncthreads();
    for (int p = 0; p < count; ++p) {
        const int index = ids[p] + (tid / patch) * w + tid % patch;
        group[p * area + tid] = noisy[index];
        pilot[p * area + tid] = guide[index];
    }
    __syncthreads();
    forward(group, temp, count, c, tid);
    if (wiener) forward(pilot, temp, count, c, tid);
    float values[max_group], basic[max_group], support = 0;
    for (int p = 0; p < count; ++p) { values[p] = group[p * area + tid]; basic[p] = pilot[p * area + tid]; }
    group_transform(values, count);
    if (wiener) group_transform(basic, count);
    for (int p = 0; p < count; ++p) {
        if (wiener) {
            const float power = basic[p] * basic[p], divisor = power + sigma * sigma;
            const float gain = divisor > 0 ? power / divisor : 0;
            values[p] *= gain; support += gain * gain;
        } else if (fabsf(values[p]) > o.hard_threshold * sigma) support += 1;
        else values[p] = 0;
    }
    partial[tid] = support;
    group_transform(values, count);
    for (int p = 0; p < count; ++p) group[p * area + tid] = values[p];
    __syncthreads();
    if (tid == 0) {
        float sum = 0;
        for (int k = 0; k < area; ++k) sum += partial[k];
        weight = sum > 1e-12f ? 1.f / sum : 1.f;
    }
    __syncthreads();
    inverse(group, temp, count, c, tid);
    for (int p = 0; p < count; ++p) {
        const int index = ids[p] + (tid / patch) * w + tid % patch;
        const float weighted = weight * window[tid];
        atomicAdd(numerator + index, weighted * group[p * area + tid]);
        atomicAdd(denominator + index, weighted);
    }
}
__global__ void normalize(const float* numerator, const float* denominator, float* output, int count) {
    const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < static_cast<unsigned>(count)) output[index] = numerator[index] / denominator[index];
}
} // namespace
Result denoise_cuda(const std::vector<float>& noisy, int w, int h, float sigma, const Options& o) {
    const auto refs = references(w, h, o.stride);
    const auto matrix = dct_matrix(), window = kaiser_window();
    const std::size_t bytes = noisy.size() * sizeof(float);
    DeviceBuffer<float> input(noisy.size()), basic(noisy.size()), final(noisy.size());
    DeviceBuffer<float> numerator(noisy.size()), denominator(noisy.size()), c(area), win(area);
    DeviceBuffer<Position> positions(refs.size());
    checked(cudaMemcpy(input.data, noisy.data(), bytes, cudaMemcpyHostToDevice), "copy image");
    checked(cudaMemcpy(c.data, matrix.data(), area * sizeof(float), cudaMemcpyHostToDevice), "copy DCT basis");
    checked(cudaMemcpy(win.data, window.data(), area * sizeof(float), cudaMemcpyHostToDevice), "copy window");
    checked(cudaMemcpy(positions.data, refs.data(), refs.size() * sizeof(Position), cudaMemcpyHostToDevice), "copy positions");
    auto stage = [&](const float* guide, float* output, bool wiener) {
        checked(cudaMemset(numerator.data, 0, bytes), "clear numerator");
        checked(cudaMemset(denominator.data, 0, bytes), "clear denominator");
        collaborative<<<static_cast<unsigned>(refs.size()), area>>>(input.data, guide, w, h, sigma, o, wiener,
            positions.data, c.data, win.data, numerator.data, denominator.data);
        checked(cudaGetLastError(), "collaborative kernel launch");
        normalize<<<static_cast<unsigned>((noisy.size() + 255) / 256), 256>>>(
            numerator.data, denominator.data, output, static_cast<int>(noisy.size()));
        checked(cudaGetLastError(), "normalization kernel launch");
        checked(cudaDeviceSynchronize(), "denoising kernels");
    };
    stage(input.data, basic.data, false);
    if (o.two_stage) stage(basic.data, final.data, true);
    Result result;
    result.basic.resize(noisy.size()); result.final.resize(noisy.size());
    checked(cudaMemcpy(result.basic.data(), basic.data, bytes, cudaMemcpyDeviceToHost), "copy basic estimate");
    if (o.two_stage) checked(cudaMemcpy(result.final.data(), final.data, bytes, cudaMemcpyDeviceToHost), "copy final estimate");
    else result.final = result.basic;
    for (float value : result.final) if (!std::isfinite(value)) throw std::runtime_error("nonfinite CUDA output");
    return result;
}
} // namespace detail
} // namespace bm3d
