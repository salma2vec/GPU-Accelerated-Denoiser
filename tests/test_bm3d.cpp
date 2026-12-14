#include "bm3d.hpp"
#include "detail.hpp"
#include <algorithm>
#include <cmath>
#include <functional>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>

static void check(bool condition, const char* message) { if (!condition) throw std::runtime_error(message); }
static void close(float a, float b, float tolerance = 3e-4f) { check(std::abs(a - b) <= tolerance, "numerical mismatch"); }
static void rejects(const std::function<void()>& f) {
    try { f(); } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid argument was accepted");
}
static std::vector<float> noisy_image(int w, int h, unsigned seed) {
    std::mt19937 rng(seed); std::normal_distribution<float> noise(0, 20);
    std::vector<float> image(w * h);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) image[y * w + x] = 70.f + 100.f * ((x / 8 + y / 8) % 2) + noise(rng);
    return image;
}
int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--cuda") {
            if (!bm3d::cuda_available()) { std::cout << "SKIP: no CUDA device/backend\n"; return 77; }
            int cases = 0;
            for (int size : {8, 17, 35}) for (int group : {1, 4, 16}) for (bool two : {false, true}) {
                const auto image = noisy_image(size, size + 3, 300 + size);
                bm3d::Options o; o.max_group = group; o.two_stage = two;
                o.stride = size == 17 ? 8 : 3; o.search_radius = size == 8 ? 0 : 5;
                const auto cpu = bm3d::denoise(image, size, size + 3, 20, o);
                const auto gpu = bm3d::denoise(image, size, size + 3, 20, o, bm3d::Backend::cuda);
                for (std::size_t i = 0; i < image.size(); ++i) {
                    close(cpu.basic[i], gpu.basic[i], 0.01f);
                    close(cpu.final[i], gpu.final[i], 0.02f);
                }
                ++cases;
            }
            std::cout << "PASS " << cases << " CPU/CUDA equivalence cases\n"; return 0;
        }
        int cases = 0;
        auto test = [&](const char* name, const std::function<void()>& run) {
            run(); ++cases; std::cout << "PASS " << name << '\n';
        };
        test("DCT orthonormality, energy and inverse", [] {
            const auto matrix = bm3d::detail::dct_matrix();
            for (int a = 0; a < 8; ++a) for (int b = 0; b < 8; ++b) {
                float dot = 0;
                for (int n = 0; n < 8; ++n) dot += matrix[a * 8 + n] * matrix[b * 8 + n];
                close(dot, a == b ? 1.f : 0.f, 1e-6f);
            }
            bm3d::detail::Patch patch{};
            for (int i = 0; i < 64; ++i) patch[i] = static_cast<float>((i * 17) % 53);
            const auto original = patch;
            bm3d::detail::dct2(patch, matrix);
            double before = 0, after = 0;
            for (int i = 0; i < 64; ++i) { before += original[i] * original[i]; after += patch[i] * patch[i]; }
            check(std::abs(before - after) / before < 1e-6, "DCT does not preserve energy");
            bm3d::detail::dct2(patch, matrix, true);
            for (int i = 0; i < 64; ++i) close(original[i], patch[i]);
        });
        test("DCT constant has only expected DC component", [] {
            bm3d::detail::Patch patch{}; patch.fill(7.f);
            bm3d::detail::dct2(patch, bm3d::detail::dct_matrix());
            close(patch[0], 56.f);
            for (int i = 1; i < 64; ++i) close(patch[i], 0.f);
        });
        test("Hadamard orthonormal roundtrip at all group sizes", [] {
            for (int n : {1, 2, 4, 8, 16}) {
                float values[16]{};
                for (int i = 0; i < n; ++i) values[i] = static_cast<float>(i - 3);
                bm3d::detail::hadamard(values, n); bm3d::detail::hadamard(values, n);
                for (int i = 0; i < n; ++i) close(values[i], static_cast<float>(i - 3), 1e-5f);
            }
        });
        test("matching keeps reference, tie order and power-of-two size", [] {
            const std::vector<float> flat(10 * 8, 100);
            bm3d::Options o;
            const auto positions = bm3d::detail::match(flat, 10, 8, {2, 0}, o, 0);
            check(positions.size() == 2 && positions[0].x == 2 && positions[1].x == 0, "invalid matching group");
            o.search_radius = 0;
            check(bm3d::detail::match(flat, 10, 8, {2, 0}, o, 0).size() == 1, "radius zero must contain only reference");
        });
        test("zero sigma exact identity", [] {
            const auto image = noisy_image(17, 21, 9);
            const auto output = bm3d::denoise(image, 17, 21, 0);
            check(output.basic == image && output.final == image, "zero sigma changed image");
        });
        test("zero threshold reconstructs every boundary pixel", [] {
            const auto image = noisy_image(17, 21, 9);
            bm3d::Options o; o.stride = 8; o.hard_threshold = 0; o.two_stage = false;
            const auto output = bm3d::denoise(image, 17, 21, 25, o);
            for (std::size_t i = 0; i < image.size(); ++i) close(output.final[i], image[i], 6e-4f);
        });
        test("zero images and subnormal noise stay finite", [] {
            for (float sigma : {25.f, 1e-30f}) {
                const auto output = bm3d::denoise(std::vector<float>(17 * 13), 17, 13, sigma);
                for (float value : output.final) check(value == 0, "zero input did not remain zero");
            }
        });
        test("single-patch Wiener gain matches analytic constant", [] {
            const auto output = bm3d::denoise(std::vector<float>(64, 128), 8, 8, 25);
            const float expected = 128.f * (1024.f * 1024.f) / (1024.f * 1024.f + 625.f);
            for (float value : output.basic) close(value, 128.f);
            for (float value : output.final) close(value, expected);
        });
        test("known-noise phantom improves without clipping", [] {
            const int w = 32, h = 35;
            auto noisy = noisy_image(w, h, 42);
            std::vector<float> clean(w * h);
            for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x)
                clean[y * w + x] = 70.f + 100.f * ((x / 8 + y / 8) % 2);
            const auto output = bm3d::denoise(noisy, w, h, 20);
            check(bm3d::psnr(clean, output.basic) > bm3d::psnr(clean, noisy) + 3, "basic estimate quality regressed");
            check(bm3d::psnr(clean, output.final) > bm3d::psnr(clean, noisy) + 3, "final estimate quality regressed");
        });
        test("input and option contracts reject malformed values", [] {
            const std::vector<float> valid(64, 100);
            rejects([&] { bm3d::denoise(valid, 7, 8, 20); });
            rejects([&] { bm3d::denoise(valid, 8, 9, 20); });
            rejects([&] { bm3d::denoise(valid, 8, 8, -1); });
            rejects([&] { bm3d::denoise(valid, 8, 8, std::numeric_limits<float>::quiet_NaN()); });
            auto invalid = valid; invalid[2] = std::numeric_limits<float>::infinity();
            rejects([&] { bm3d::denoise(invalid, 8, 8, 20); });
            bm3d::Options o; o.stride = 9; rejects([&] { bm3d::denoise(valid, 8, 8, 20, o); });
            o = {}; o.max_group = 3; rejects([&] { bm3d::denoise(valid, 8, 8, 20, o); });
            o = {}; o.search_radius = 17; rejects([&] { bm3d::denoise(valid, 8, 8, 20, o); });
            rejects([&] { bm3d::psnr(valid, {}, 255); });
        });
        test("PSNR uses supplied dynamic range", [] {
            check(std::isinf(bm3d::psnr({1, 2}, {1, 2})), "identical PSNR is not infinite");
            check(std::abs(bm3d::psnr({0, 0}, {1, 1}, 10) - 20) < 1e-12, "PSNR scale incorrect");
            check(std::abs(bm3d::psnr({0}, {1}, 1e200) - 4000) < 1e-9, "PSNR peak overflow");
            check(std::abs(bm3d::psnr({0}, {1}, 1e-200) + 4000) < 1e-9, "PSNR peak underflow");
        });
        std::cout << "PASS " << cases << " CPU correctness cases\n";
    } catch (const std::exception& error) { std::cerr << "FAIL: " << error.what() << '\n'; return 1; }
}
