#include "bm3d.hpp"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

static std::string token(std::istream& in) {
    while (true) {
        in >> std::ws;
        if (in.peek() != '#') break;
        in.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
    }
    std::string value;
    while (in.good() && in.peek() != EOF && !std::isspace(static_cast<unsigned char>(in.peek())) && in.peek() != '#')
        value += static_cast<char>(in.get());
    if (value.empty()) throw std::runtime_error("truncated PGM header or raster");
    return value;
}
static int integer(const std::string& text) {
    std::size_t used = 0;
    const int value = std::stoi(text, &used);
    if (used != text.size()) throw std::runtime_error("invalid integer in PGM");
    return value;
}
int main(int argc, char** argv) {
    try {
        if (argc < 4 || argc > 6) {
            std::cerr << "Usage: bm3d_denoise input.pgm output.pgm sigma [cpu|cuda] [--basic]\n";
            return 2;
        }
        std::size_t used = 0;
        const float sigma = std::stof(argv[3], &used);
        if (used != std::string(argv[3]).size()) throw std::runtime_error("invalid sigma");
        bm3d::Backend backend = bm3d::Backend::cpu;
        if (argc >= 5) {
            const std::string name = argv[4];
            if (name == "cuda") backend = bm3d::Backend::cuda;
            else if (name != "cpu") throw std::runtime_error("backend must be cpu or cuda");
        }
        bm3d::Options options;
        if (argc == 6) {
            if (std::string(argv[5]) != "--basic") throw std::runtime_error("unknown option");
            options.two_stage = false;
        }
        std::ifstream in(argv[1], std::ios::binary);
        if (!in) throw std::runtime_error("cannot open input");
        const auto magic = token(in);
        if (magic != "P5" && magic != "P2") throw std::runtime_error("expected P5 or P2 grayscale PGM");
        const int w = integer(token(in)), h = integer(token(in));
        if (w < 8 || h < 8 || static_cast<unsigned long long>(w) * h > 100000000)
            throw std::runtime_error("image dimensions must be at least 8x8 and at most 100 million pixels");
        if (integer(token(in)) != 255) throw std::runtime_error("PGM maxval must be 255");
        std::vector<float> noisy(static_cast<std::size_t>(w) * h);
        if (magic == "P5") {
            const int delimiter = in.get();
            if (delimiter == EOF || !std::isspace(static_cast<unsigned char>(delimiter)))
                throw std::runtime_error("missing PGM raster delimiter");
            if (delimiter == '\r' && in.peek() == '\n') in.get();
            for (float& value : noisy) {
                const int byte = in.get();
                if (byte == EOF) throw std::runtime_error("truncated PGM raster");
                value = static_cast<float>(byte);
            }
        } else for (float& value : noisy) {
            const int pixel = integer(token(in));
            if (pixel < 0 || pixel > 255) throw std::runtime_error("PGM sample outside 0..255");
            value = static_cast<float>(pixel);
        }
        const auto result = bm3d::denoise(noisy, w, h, sigma, options, backend);
        std::ofstream out(argv[2], std::ios::binary);
        if (!out) throw std::runtime_error("cannot open output");
        out << "P5\n" << w << ' ' << h << "\n255\n";
        for (float value : result.final) out.put(static_cast<char>(std::lround(std::clamp(value, 0.f, 255.f))));
        out.close();
        if (!out) throw std::runtime_error("failed writing output");
        std::cout << "Wrote " << w << 'x' << h << " image using " << (backend == bm3d::Backend::cpu ? "CPU" : "CUDA") << '\n';
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n'; return 1;
    }
}
