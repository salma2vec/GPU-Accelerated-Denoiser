#include "noise.hpp"
#include "vst.hpp"
#include <cmath>
#include <functional>
#include <iostream>
#include <limits>
#include <stdexcept>

static void check(bool condition, const char* message) { if (!condition) throw std::runtime_error(message); }
static void rejects(const std::function<void()>& fn) {
    try { fn(); } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid argument accepted");
}
int main() {
    try {
        int count = 0;
        auto test = [&](const char* name, const std::function<void()>& fn) { fn(); ++count; std::cout << "PASS " << name << '\n'; };
        test("Poisson Gaussian mean variance and seeded repeatability", [] {
            bm3d::NoiseModel model{2., 3., 7.};
            const auto values = bm3d::simulate_noise(std::vector<float>(60000, 80), model, 42);
            const auto moments = bm3d::sample_moments(values);
            check(std::abs(moments.mean - 87) < .25, "mean inconsistent with model");
            check(std::abs(moments.variance / 169 - 1) < .025, "variance inconsistent with model");
            check(values == bm3d::simulate_noise(std::vector<float>(60000, 80), model, 42), "seed not repeatable");
        });
        test("Gaussian only and zero count limits", [] {
            const auto gaussian = bm3d::sample_moments(bm3d::simulate_noise(std::vector<float>(50000, 10), {0., 2., 0.}, 8));
            check(std::abs(gaussian.variance - 4) < .1, "Gaussian variance mismatch");
            const auto zero = bm3d::simulate_noise(std::vector<float>(64, 0), {3., 0., -2.}, 1);
            for (auto value : zero) check(value == -2, "zero photon count changed");
            check(bm3d::simulate_noise({1, 2}, {0, 0, 3}, 1) == std::vector<float>({4, 5}), "noiseless offset mismatch");
        });
        test("noise and moment contracts", [] {
            rejects([] { bm3d::NoiseModel{-1, 2, 0}.validate(); });
            rejects([] { bm3d::NoiseModel{1, std::numeric_limits<double>::infinity(), 0}.validate(); });
            rejects([] { bm3d::simulate_noise({-1}, {}, 0); });
            rejects([] { bm3d::simulate_noise({1}, {1e-12, 0, 0}, 0); });
            rejects([] { bm3d::sample_moments({1}); });
            const auto moments = bm3d::sample_moments({1, 2, 3});
            check(moments.mean == 2 && moments.variance == 1, "unbiased sample variance mismatch");
        });
        test("low-count expectation inverse and algebraic bias", [] {
            bm3d::VarianceStabilizer transform({1., 0., 0.});
            for (double mean : {0., .05, .2, .8, 2., 10., 80., 500.}) {
                // Independent direct Poisson summation at the requested mean.
                double probability = std::exp(-mean), expectation = probability * 2 * std::sqrt(.375);
                for (int k = 1; k < 900; ++k) {
                    probability *= mean / k;
                    expectation += probability * 2 * std::sqrt(k + .375);
                }
                check(std::abs(transform.inverse(expectation) - mean) < .001, "expectation inverse error");
            }
            const double z = transform.expected_transform(.8);
            check(std::abs(transform.inverse(z) - .8) < 1e-10, "table inversion mismatch");
            check(std::abs(transform.inverse(z, bm3d::InverseMode::algebraic) - .8) > .1, "low-count algebraic bias missing");
            check(transform.inverse(-1) == 0, "negative stabilized estimate was not clamped");
        });
        test("Gaussian quadrature convergence and monotone inverse", [] {
            bm3d::VarianceStabilizer coarse({2., 1., 7.}, 1025, 512);
            bm3d::VarianceStabilizer fine({2., 1., 7.}, 2049, 2048);
            for (double signal : {0., .1, 1., 10., 100., 900.}) {
                check(std::abs(coarse.inverse(fine.expected_transform(signal)) - signal) < .003, "quadrature convergence failed");
            }
            double previous = 0;
            for (int i = 0; i <= 600; ++i) {
                const double value = coarse.inverse(i / 10.);
                check(value >= previous, "inverse not monotone"); previous = value;
            }
            rejects([] { bm3d::VarianceStabilizer invalid({.01, 10, 0}); });
            bm3d::VarianceStabilizer gaussian({0., 2., 3.});
            check(gaussian.inverse(gaussian.forward(13)) == 10, "Gaussian offset/scale mismatch");
        });
        std::cout << "PASS " << count << " noise-contract cases\n";
    } catch (const std::exception& error) { std::cerr << "FAIL: " << error.what() << '\n'; return 1; }
}
