#include "profile.hpp"
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>

int main(int argc, char** argv) {
    try {
        std::map<std::string,std::string> args;
        for (int i = 1; i < argc; i += 2) {
            const std::string key = argv[i];
            if (i + 1 >= argc || (key != "--input" && key != "--output" && key != "--offset") || !args.emplace(key, argv[i+1]).second)
                throw std::invalid_argument("usage: bm3d_calibrate --input flats.csv --output camera.profile [--offset 0]");
        }
        if (!args.count("--input") || !args.count("--output")) throw std::invalid_argument("--input and --output are required");
        std::size_t used = 0;
        const std::string offset_text = args.count("--offset") ? args.at("--offset") : "0";
        const double offset = std::stod(offset_text, &used);
        if (used != offset_text.size()) throw std::invalid_argument("invalid offset");
        std::ifstream input(args.at("--input"));
        if (!input) throw std::runtime_error("cannot open calibration input");
        const auto observations = bm3d::read_flat_csv(input);
        const auto fitted = bm3d::fit_noise(observations, offset);
        std::ofstream output(args.at("--output"));
        if (!output) throw std::runtime_error("cannot open profile output");
        bm3d::write_profile(output, {fitted.model, observations.size()});
        std::cout << std::setprecision(17) << "{\"groups\":" << observations.size()
                  << ",\"gain\":" << fitted.model.gain << ",\"read_sigma\":" << fitted.model.read_sigma
                  << ",\"offset\":" << offset << ",\"residual_rmse\":" << fitted.residual_rmse
                  << ",\"iterations\":" << fitted.iterations << "}\n";
        return 0;
    } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 2; }
}
