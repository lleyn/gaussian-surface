// Output is CSV. All timers exclude input conversion,
// correctness checks and CSV I/O. Cold calls include preparation and the first draw.
#include "gaussian_surface/sgs.hpp"
#include "gaussian_surface/simulator.h"
#include "gaussian_surface/surface_grfs.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
using gaussian_surface::Point;
using gaussian_surface::Surface;
constexpr double spacing = 25;
constexpr int repetitions = 3;

struct Case {
    std::size_t side;
    unsigned points_per_axis;
    bool off_grid;
    bool exponential = false;
};

struct Inputs {
    Surface surface;
    std::vector<Point> points;
    sgs::Grid grid;
    std::vector<sgs::CellData> hard;
    gaussian_surface::CovarianceParameters covariance;
};

Inputs make_inputs(Case c) {
    Inputs in;
    in.surface.nx = in.surface.ny = c.side;
    in.surface.maxx = in.surface.maxy = static_cast<double>(c.side - 1) * spacing;
    in.surface.grid.assign(c.side * c.side, 0);
    in.grid = {c.side, c.side, 1, {}, {spacing, spacing, 1}};
    for (unsigned y = 0; y < c.points_per_axis; ++y) {
        for (unsigned x = 0; x < c.points_per_axis; ++x) {
            const auto i = (2 * x + 1) * c.side / (2 * c.points_per_axis);
            const auto j = (2 * y + 1) * c.side / (2 * c.points_per_axis);
            const double z = 2 * std::cos(0.4 * x) * std::sin(0.8 * y);
            in.points.push_back({(static_cast<double>(i) + (c.off_grid ? 0.25 : 0.)) * spacing,
                                 (static_cast<double>(j) + (c.off_grid ? 0.50 : 0.)) * spacing, z, 1});
            if (!c.off_grid)
                in.hard.push_back({in.grid.index(i, j, 0), z});
        }
    }
    in.covariance.variogram = c.exponential ? gaussian_surface::VariogramType::Exponential
                                            : gaussian_surface::VariogramType::Spherical;
    in.covariance.standardDeviation = 1.;
    in.covariance.nugget = 0.05;
    in.covariance.range = 300.;
    in.covariance.anisotropyRatio = 0.5;
    in.covariance.azimuthDegrees = 60.; // 30 degrees clockwise from north in SGS
    return in;
}

template<class Values>
double max_error(const Inputs& in, const Values& values) {
    if (values.size() != in.surface.grid.size() ||
        !std::all_of(values.begin(), values.end(), [](double v) { return std::isfinite(v); }))
        throw std::runtime_error("Invalid output field");
    double result = 0;
    for (const auto& p : in.points) {
        const double x = p.x / spacing, y = p.y / spacing;
        const auto i = static_cast<std::size_t>(x), j = static_cast<std::size_t>(y);
        const auto row = in.surface.nx;
        const double dx = x - static_cast<double>(i), dy = y - static_cast<double>(j);
        const auto pos = i + j * row;
        const double value = (1 - dy) * ((1 - dx) * values[pos] + dx * values[pos + 1]) +
                             dy * ((1 - dx) * values[pos + row] + dx * values[pos + row + 1]);
        result = std::max(result, std::abs(value - p.value));
    }
    if (result > 1.e-8)
        throw std::runtime_error("Hard-data error exceeds benchmark tolerance");
    return result;
}

double seconds(Clock::time_point begin, Clock::time_point end) {
    return std::chrono::duration<double>(end - begin).count();
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v.at(v.size() / 2);
}

struct Measurements {
    std::vector<double> prepare, cold, repeat;
    double error = 0;
    std::size_t embedding_x = 0, embedding_y = 0;
    const char* correction = "";
};

void record_embedding(Measurements& m, const gaussian_surface::Simulator& model) {
    const auto info = model.info();
    m.embedding_x = info.embeddingNx;
    m.embedding_y = info.embeddingNy;
    m.correction = "fft";
}

void record_embedding(Measurements& m, const surface_grfs::Simulator& model) {
    const auto info = model.info();
    m.embedding_x = info.embedding_nx;
    m.embedding_y = info.embedding_ny;
    m.correction = info.compact_correction ? "direct" : "fft";
}

void report(Case c, const char* method, std::size_t threads, const Measurements& m) {
    std::cout << c.side << ',' << c.points_per_axis * c.points_per_axis << ','
              << (c.off_grid ? "off_grid" : "on_grid") << ','
              << (c.exponential ? "exponential" : "spherical") << ',' << method << ',' << threads << ',';
    if (m.embedding_x) std::cout << m.embedding_x;
    std::cout << ',';
    if (m.embedding_y) std::cout << m.embedding_y;
    std::cout << ',' << m.correction << ','
              << median(m.prepare) << ',' << median(m.cold) << ',' << median(m.repeat) << ','
              << std::scientific << m.error << std::fixed << std::endl;
}

void benchmark_sgs(Case c, const Inputs& in) {
    const auto kernel = c.exponential ? sgs::Kernel::exponential : sgs::Kernel::spherical;
    const sgs::Covariance covariance{0.05, {{kernel, 0.95, {{300., 150., 1.}, 30.}}}};
    sgs::Options options;
    options.search = {{400., 200., 1.}, 30.};
    options.max_neighbors = 16;
    Measurements m;
    for (int n = 0; n < repetitions; ++n) {
        options.seed = 41 + n;
        const auto start = Clock::now();
        const auto field = sgs::simulate(in.grid, covariance, options, in.hard);
        const auto end = Clock::now();
        m.error = std::max(m.error, max_error(in, field));
        m.prepare.push_back(0.);
        m.cold.push_back(seconds(start, end));
        m.repeat.push_back(seconds(start, end)); // this API builds its index on every call
    }
    report(c, "SGS", 1, m);
}

template<class Prepare, class Draw>
void benchmark_prepared(Case c, const Inputs& in, const char* name, std::size_t threads,
                        Prepare prepare, Draw draw) {
    Measurements m;
    for (int n = 0; n < repetitions; ++n) {
        const auto start = Clock::now();
        const auto model = prepare();
        const auto ready = Clock::now();
        {
            const auto field = draw(model, 41 + n);
            const auto done = Clock::now();
            m.prepare.push_back(seconds(start, ready));
            m.cold.push_back(seconds(start, done));
            m.error = std::max(m.error, max_error(in, field));
        }
        // Reuse the final preparation for three draws just as for a real ensemble.
        if (n == repetitions - 1) {
            record_embedding(m, model);
            for (int i = 0; i < repetitions; ++i) {
                const auto begin = Clock::now();
                const auto field = draw(model, 51 + i);
                const auto done = Clock::now();
                m.repeat.push_back(seconds(begin, done));
                m.error = std::max(m.error, max_error(in, field));
            }
        }
    }
    report(c, name, threads, m);
}

void run_case(Case c) {
    const auto in = make_inputs(c);
    if (!c.off_grid)
        benchmark_sgs(c, in);
    benchmark_prepared(c, in, "FFT_original", 1,
        [&] { return gaussian_surface::Simulator(in.surface, in.points, in.covariance); },
        [](const auto& m, std::uint64_t seed) { return m.generate(seed).grid; });

    const surface_grfs::Grid grid{c.side, c.side, 0, 0, spacing, spacing};
    const auto kernel = c.exponential ? surface_grfs::Kernel::exponential : surface_grfs::Kernel::spherical;
    const surface_grfs::Covariance covariance{0.05, {{kernel, 0.95, 300., 150., 30.}}};
    std::vector<surface_grfs::Point> points;
    for (const auto& p : in.points)
        points.push_back({p.x, p.y, p.value});
    surface_grfs::Options options;
    options.mean = 0.;
    auto benchmark_grfs = [&](std::size_t threads) {
        options.fft_threads = threads;
        benchmark_prepared(c, in, "GRFS", threads,
            [&] { return surface_grfs::Simulator(grid, covariance, points, {}, options); },
            [](const auto& m, std::uint64_t seed) { return m.generate(seed); });
    };
    benchmark_grfs(1);
    if (c.side == 1000 && !c.exponential && !c.off_grid)
        benchmark_grfs(4);
}
} // namespace

int main() {
    try {
        std::cout << "side,points,placement,kernel,method,threads,embedding_nx,embedding_ny,correction,"
                     "prepare_s,cold_total_s,repeat_s,max_z_error_m\n"
                  << std::fixed << std::setprecision(6);
        for (const auto side : {100u, 256u, 512u, 1000u})
            run_case({side, 10, false});
        run_case({256, 20, true});
        run_case({256, 10, false, true});
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
