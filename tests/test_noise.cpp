#include "noise.hpp"
#include "vst.hpp"
#include "calibration.hpp"
#include "profile.hpp"
#include "risk.hpp"
#include "coverage.hpp"
#include <sstream>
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
int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--cuda") {
            if (!bm3d::cuda_available()) { std::cout << "SKIP: no CUDA device/backend\n"; return 77; }
            for (auto model : {bm3d::NoiseModel{1., .5, 2.}, bm3d::NoiseModel{2., 1., 7.}, bm3d::NoiseModel{0., 3., 0.}}) {
                const auto noisy = bm3d::simulate_noise(std::vector<float>(17 * 19, 20), model, 37);
                auto options = bm3d::unit_noise_options(); options.search_radius = 3;
                const auto cpu = bm3d::denoise_noise(noisy, 17, 19, model, options);
                const auto gpu = bm3d::denoise_noise(noisy, 17, 19, model, options, bm3d::Backend::cuda);
                for (std::size_t i = 0; i < noisy.size(); ++i) {
                    check(std::abs(cpu.estimate.basic[i] - gpu.estimate.basic[i]) < .05, "noise basic CPU/CUDA mismatch");
                    check(std::abs(cpu.estimate.final[i] - gpu.estimate.final[i]) < .05, "noise final CPU/CUDA mismatch");
                }
            }
            std::cout << "PASS 3 noise-aware CPU/CUDA cases\n"; return 0;
        }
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
            rejects([] { bm3d::VarianceStabilizer({1e-320, 0, 0}).forward(1); });
            rejects([] { bm3d::VarianceStabilizer({0, 1e-320, 0}).forward(1); });
            rejects([] { bm3d::VarianceStabilizer({0, 1e-320, 0}).expected_transform(1); });
            bm3d::VarianceStabilizer gaussian({0., 2., 3.});
            check(gaussian.inverse(gaussian.forward(13)) == 10, "Gaussian offset/scale mismatch");
        });
        test("noise wrapper Gaussian equivalence and offset units", [] {
            const auto observed = bm3d::simulate_noise(std::vector<float>(64, 25), {0, 2, 5}, 16);
            auto normalized = observed;
            for (float& x : normalized) x = (x - 5) / 2;
            const auto reference = bm3d::denoise(normalized, 8, 8, 1, bm3d::unit_noise_options());
            const auto result = bm3d::denoise_noise(observed, 8, 8, {0, 2, 5});
            for (std::size_t i = 0; i < observed.size(); ++i)
                check(std::abs(result.estimate.final[i] - 2 * reference.final[i]) < 1e-5, "Gaussian wrapper units mismatch");
            const auto identity = bm3d::denoise_noise(std::vector<float>(64, 30), 8, 8, {0, 0, 5});
            check(identity.estimate.final == std::vector<float>(64, 25), "noiseless offset removal failed");
        });
        test("Poisson Gaussian wrapper finite and improves fixed phantom", [] {
            const std::vector<float> clean(16 * 16, 12);
            const auto observed = bm3d::simulate_noise(clean, {1., .5, 2.}, 47);
            const auto result = bm3d::denoise_noise(observed, 16, 16, {1., .5, 2.});
            auto centered = observed; for (auto& x : centered) x -= 2;
            check(bm3d::psnr(clean, result.estimate.final, 32) > bm3d::psnr(clean, centered, 32) + 3, "fixed phantom did not improve");
            for (float x : result.estimate.final) check(std::isfinite(x) && x >= 0, "invalid latent signal");
            rejects([&] { bm3d::denoise_noise(observed, 8, 8, {1., .5, 2.}); });
        });
        test("nonnegative robust shot/read calibration and held-out flat", [] {
            std::vector<bm3d::FlatObservation> exact;
            for (double signal : {0., 2., 10., 30., 60., 120.}) exact.push_back({10000, signal + 5, 2*signal + 9});
            auto fit = bm3d::fit_noise(exact, 5);
            check(std::abs(fit.model.gain - 2) < 1e-9 && std::abs(fit.model.read_sigma - 3) < 1e-9, "linear noise fit mismatch");
            exact[3].variance += 1000;
            fit = bm3d::fit_noise(exact, 5);
            check(std::abs(fit.model.gain - 2) < .1 && std::abs(fit.model.read_sigma - 3) < .1, "outlier dominated robust fit");
            std::vector<bm3d::FlatObservation> measured;
            unsigned seed = 110;
            for (float signal : {0.f, 2.f, 10.f, 40.f, 100.f})
                measured.push_back(bm3d::flat_observation(bm3d::simulate_noise(std::vector<float>(10000, signal), {1.7, 2., 5.}, seed++)));
            fit = bm3d::fit_noise(measured, 5);
            check(std::abs(fit.model.gain - 1.7) < .12, "measured gain inaccurate");
            check(std::abs(fit.model.read_sigma - 2) < .15, "measured read noise inaccurate");
            const auto held = bm3d::sample_moments(bm3d::simulate_noise(std::vector<float>(15000, 70), {1.7, 2., 5.}, 999));
            check(std::abs(fit.model.variance(70) / held.variance - 1) < .06, "held-out variance prediction inaccurate");
        });
        test("calibration boundaries and identifiability", [] {
            const auto fit = bm3d::fit_noise({{1000,0,4},{1000,10,4},{1000,20,4}});
            check(fit.gain_at_boundary && std::abs(fit.model.read_sigma - 2) < 1e-10, "Gaussian boundary fit failed");
            rejects([] { bm3d::fit_noise({{100,2,4},{100,2,4},{100,2,4}}); });
            rejects([] { bm3d::fit_noise({{1,0,1},{100,1,2},{100,2,3}}); });
            rejects([] { bm3d::fit_noise({{100,0,-1},{100,1,2},{100,2,3}}); });
        });
        test("portable profile roundtrip and strict schema", [] {
            std::stringstream stream;
            bm3d::write_profile(stream, {{1.7, 2.3, -4.}, 5});
            const auto loaded = bm3d::read_profile(stream);
            check(loaded.model.gain == 1.7 && loaded.model.read_sigma == 2.3 && loaded.model.offset == -4 && loaded.calibration_groups == 5, "profile roundtrip failed");
            for (const auto& value : {std::string("BM3D_NOISE_PROFILE_V1\ngain=1\ngain=2\n"),
                                      std::string("BM3D_NOISE_PROFILE_V1\nunknown=1\n")}) {
                rejects([&] { std::istringstream invalid(value); bm3d::read_profile(invalid); });
            }
        });
        test("SURE identity zero and linear analytic controls", [] {
            const std::vector<float> image{1,2,3,4};
            const bm3d::RiskOptions options{4, .5, 17};
            const auto identity = bm3d::estimate_sure(image, 2, [](const auto& x) { return x; }, options);
            check(std::abs(identity.sure_mse - 4) < 1e-12 && identity.divergence_per_pixel == 1, "identity SURE mismatch");
            const auto zero = bm3d::estimate_sure(image, 2, [](const auto& x) { return std::vector<float>(x.size()); }, options);
            check(zero.sure_mse == 3.5 && zero.divergence_per_pixel == 0, "zero SURE mismatch");
            const auto half = bm3d::estimate_sure(image, 2, [](const auto& x) { auto y=x; for(auto& v:y) v*=.5; return y; }, options);
            check(half.sure_mse == 1.875 && half.divergence_per_pixel == .5, "linear SURE mismatch");
            check(half.denoiser_evaluations == 9 && half.probe_divergences.size() == 4, "SURE work accounting mismatch");
            check(half.divergence_standard_error == 0, "diagonal linear probes should agree");
        });
        test("SURE repeatability shape and finite perturbation guards", [] {
            std::vector<float> input(64, 8);
            auto smooth = [](const auto& x) { double mean=0; for(auto v:x) mean+=v/x.size(); return std::vector<float>(x.size(),static_cast<float>(mean)); };
            const bm3d::RiskOptions options{64, .5, 13};
            const auto a=bm3d::estimate_sure(input, 1, smooth, options), b=bm3d::estimate_sure(input, 1, smooth, options);
            check(a.probe_divergences == b.probe_divergences, "SURE probes not repeatable");
            check(std::abs(a.divergence_per_pixel - 1./64) < .01, "nondiagonal linear trace inaccurate");
            rejects([&] { bm3d::estimate_sure(input, 1, [](const auto&) { return std::vector<float>{1}; }); });
            rejects([&] { bm3d::estimate_sure(std::vector<float>(8,1e6), 1, smooth, {2,1e-9,1}); });
            rejects([&] { bm3d::estimate_sure(input, -1, smooth); });
        });
        test("risk selection uses common probes and retains every candidate", [] {
            auto options = bm3d::unit_noise_options(); options.search_radius=0; options.max_group=1;
            auto second=options; second.hard_threshold=3.5;
            const auto observed=bm3d::simulate_noise(std::vector<float>(64,10), {0,1,0}, 37);
            const auto selection=bm3d::select_options(observed,8,8,1,{{"first",options},{"second",second}}, {3,.1,42});
            check(selection.candidates.size()==2 && selection.denoiser_evaluations==14, "selection accounting mismatch");
            const auto expected=bm3d::denoise(observed,8,8,1,selection.candidates[selection.selected_index].options);
            check(selection.selected_result.final==expected.final, "selected estimate differs from recorded options");
            check(selection.candidates[selection.selected_index].risk.sure_mse <= selection.candidates[1-selection.selected_index].risk.sure_mse, "selection not minimum estimated risk");
            const auto duplicate=bm3d::select_options(observed,8,8,1,{{"a",options},{"b",options}}, {3,.1,42});
            check(duplicate.selected_index==0, "tie order changed");
            check(duplicate.candidates[0].risk.probe_divergences==duplicate.candidates[1].risk.probe_divergences, "common probes not reused");
            rejects([&] { bm3d::select_options(observed,8,8,1,{{"same",options},{"same",second}}); });
        });
        test("finite-sample image-level residual quantile and held-out audit", [] {
            std::vector<bm3d::ResidualExample> examples;
            for (int i=1; i<=9; ++i) examples.push_back({std::to_string(i),{0,0},{0,static_cast<float>(i)}});
            const auto calibration=bm3d::calibrate_residuals(examples,.2);
            check(calibration.order_rank==8 && calibration.radius && *calibration.radius==8, "finite-sample rank incorrect");
            const auto audit=bm3d::audit_coverage(calibration,{{"held1",{0,0},{0,8}},{"held2",{0,0},{0,9}}});
            check(audit.bounded && audit.count==2 && audit.covered==1, "coverage outcome incorrect");
            rejects([&] { bm3d::audit_coverage(calibration,{{"1",{0},{0}}}); });
            auto changed=calibration; changed.radius=7;
            rejects([&] { bm3d::audit_coverage(changed,{{"held",{0},{0}}}); });
        });
        test("insufficient calibration returns unbounded region", [] {
            const auto calibration=bm3d::calibrate_residuals({{"one",{0},{1}},{"two",{0},{2}}},.1);
            check(calibration.order_rank==3 && !calibration.radius, "insufficient data should be unbounded");
            const auto audit=bm3d::audit_coverage(calibration,{{"held",{0},{1000}}});
            check(!audit.bounded && audit.covered==1, "unbounded audit mislabeled");
            check(!bm3d::calibrate_residuals({},.1).radius, "empty calibration should be unbounded");
            rejects([] { bm3d::calibrate_residuals({{"x",{0},{1}},{"x",{0},{2}}},.1); });
            rejects([] { bm3d::maximum_residual({0},{1,2}); });
        });
        std::cout << "PASS " << count << " noise-contract cases\n";
    } catch (const std::exception& error) { std::cerr << "FAIL: " << error.what() << '\n'; return 1; }
}
