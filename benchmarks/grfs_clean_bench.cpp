#include "gaussian_surface/grfs_clean.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;

double milliseconds(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

int main(int argc, char** argv) {
    using namespace surface_grfs;
    if (argc != 6 && argc != 7) {
        std::cerr << "grfs_clean_bench nx ny threads exponential|spherical extent [output.bin]\n";
        return 2;
    }
    const Grid grid{std::stoul(argv[1]), std::stoul(argv[2]), 0, 0, 25, 25};
    Options options;
    options.fft_threads = std::stoul(argv[3]);
    options.simulation_extent_factor = std::stod(argv[5]);
    const std::string name = argv[4];
    if (name != "spherical" && name != "exponential") return 2;
    const auto kernel = name == "spherical" ? Kernel::spherical : Kernel::exponential;
    const Covariance model{0.05, {{kernel, 0.95, 300., 150., 30.}}};
    std::vector<Point> points;
    for (int y = 0; y < 8; ++y)
        for (int x = 0; x < 8; ++x)
            points.push_back({((2*x+1)*grid.nx/16 + 0.25)*grid.dx,
                              ((2*y+1)*grid.ny/16 + 0.5)*grid.dy,
                              2*std::cos(0.4*x)*std::sin(0.8*y)});

    const auto start = Clock::now();
    const Simulator sim(grid, model, points, {}, options);
    const double preparation = milliseconds(start);
    double cold = 0, repeat = 0, error = 0;
    for (int run = 0; run < 3; ++run) {
        const auto begin = Clock::now();
        const auto field = sim.generate(41 + run);
        if (!run) cold = milliseconds(start);
        else repeat += milliseconds(begin) / 2;
        if (field.size() != grid.nx * grid.ny) return 3;
        for (const auto& p : points) {
            const auto i = std::size_t(p.x/grid.dx) + grid.nx*std::size_t(p.y/grid.dy);
            const double z = .375*(field[i]+field[i+grid.nx]) + .125*(field[i+1]+field[i+grid.nx+1]);
            if (!std::isfinite(z)) return 3;
            error = std::max(error, std::abs(z-p.value));
        }
        if (argc == 7) {
            std::ofstream out(argv[6], std::ios::binary | (run ? std::ios::app : std::ios::trunc));
            out.write(reinterpret_cast<const char*>(field.data()), field.size()*sizeof(double));
            if (!out) return 4;
        }
    }
    std::ifstream status("/proc/self/status");
    std::string line;
    while (std::getline(status, line) && line.compare(0, 6, "VmHWM:") != 0) {}
    if (!status || error > 1e-8) return 3;
    const double peak_mib = std::stod(line.substr(6)) / 1024.;
    const auto info = sim.info();
    std::cout << std::setprecision(10) << info.embedding_nx << ',' << info.embedding_ny << ','
              << (info.compact_correction ? "direct" : "fft") << ',' << preparation << ','
              << cold << ',' << repeat << ',' << peak_mib << ',' << error << '\n';
}
