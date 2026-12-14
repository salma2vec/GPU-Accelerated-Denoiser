#include "bm3d.hpp"
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>

int main(int argc, char** argv) {
    try {
        if (argc > 2 || (argc == 2 && std::string(argv[1]) != "cpu" && std::string(argv[1]) != "cuda"))
            throw std::invalid_argument("usage: bm3d_benchmark [cpu|cuda]");
        const auto backend = argc == 2 && std::string(argv[1]) == "cuda" ? bm3d::Backend::cuda : bm3d::Backend::cpu;
        const char* name = backend == bm3d::Backend::cpu ? "cpu" : "cuda";
        std::cout << "backend,phantom,width,height,sigma,seed,noisy_psnr,basic_psnr,final_psnr,elapsed_ms\n";
        for (int pattern = 0; pattern < 3; ++pattern) for (unsigned seed : {11, 29, 47}) {
            const int w = 48, h = 51; const float sigma = 20;
            std::mt19937 rng(seed); std::normal_distribution<float> noise(0, sigma);
            std::vector<float> clean(w * h), noisy(w * h);
            for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) {
                float value = 128;
                if (pattern == 1) value = 60.f + 120.f * ((x / 8 + y / 8) % 2);
                if (pattern == 2) value = 80.f + 90.f * x / (w - 1) + 20.f * std::sin(2.f * 3.14159265f * y / 17.f);
                clean[y * w + x] = value; noisy[y * w + x] = value + noise(rng);
            }
            const auto start = std::chrono::steady_clock::now();
            const auto result = bm3d::denoise(noisy, w, h, sigma, {}, backend);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
            std::cout << std::fixed << std::setprecision(6) << name << ','
                      << (pattern == 0 ? "constant" : pattern == 1 ? "blocks" : "gradient_sine") << ','
                      << w << ',' << h << ',' << sigma << ',' << seed << ',' << bm3d::psnr(clean, noisy) << ','
                      << bm3d::psnr(clean, result.basic) << ',' << bm3d::psnr(clean, result.final) << ',' << ms << '\n';
        }
    } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
