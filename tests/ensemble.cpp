// Проверка закона ансамбля на малой сетке. Эталон не вызывает ядра SGS и GRFS.
#include <gaussian_surface/grfs_compact.h>
#include <gaussian_surface/sgs_compact.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <future>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace grfs = surface_grfs;
constexpr std::size_t draws = 4096;
constexpr double expected_mean = .75;
constexpr double partial_sill = .9;
constexpr double major = 3.;
constexpr double minor = 1.5;
constexpr std::size_t nx = 4;
constexpr std::size_t ny = 3;

double spherical(double r) {
    return r < 1. ? partial_sill * (1. - 1.5 * r + .5 * r * r * r) : 0.;
}

void check_moment(const std::string& model, const char* metric, double value, double expected, double se) {
    // Шесть стандартных ошибок с запасом на одновременную проверку нескольких моментов.
    if (!(std::abs(value - expected) <= 6. * se)) {
        throw std::runtime_error(model + " " + metric + ": " + std::to_string(value) + " vs " +
                                 std::to_string(expected));
    }
}

template <class Draw> void check_ensemble(const std::string& name, Draw draw) {
    double sum = 0.;
    double square = 0.;
    std::array<double, 2> products{};
    std::array<double, 2> variograms{};
    std::vector<double> field;
    for (std::uint64_t seed = 0; seed < draws; ++seed) {
        draw(seed, field);
        const double center = field.at(0) - expected_mean;
        sum += center;
        square += center * center;
        for (std::size_t axis = 0; axis < 2; ++axis) {
            const double neighbor = field.at(axis == 0 ? 1 : nx) - expected_mean;
            const double delta = neighbor - center;
            products[axis] += center * neighbor;
            variograms[axis] += .5 * delta * delta;
        }
    }

    // При дисперсии 1 имеем Var(XY) = 1 + C² и Var((X−Y)²/2) = 2γ².
    const double se = 1. / std::sqrt(static_cast<double>(draws));
    const double bias = sum / draws;
    const double variance = (square - draws * bias * bias) / (draws - 1);
    check_moment(name, "E[X]", bias + expected_mean, expected_mean, se);
    check_moment(name, "Var[X]", variance, 1., std::sqrt(2. / (draws - 1)));
    std::cout << name << " mean=" << bias + expected_mean << " var=" << variance;
    for (std::size_t axis = 0; axis < 2; ++axis) {
        // Азимут 0°, большая полуось направлена по Y. Самородок входит только в C(0).
        const double c = spherical(1. / (axis == 0 ? minor : major));
        check_moment(name, "C", products[axis] / draws, c, std::sqrt(1. + c * c) * se);
        check_moment(name, "gamma", variograms[axis] / draws, 1. - c, std::sqrt(2.) * (1. - c) * se);
        std::cout << " C" << axis << '=' << products[axis] / draws << " gamma" << axis << '='
                  << variograms[axis] / draws;
    }
    std::cout << '\n';
}

// Внутренние потоки FFT проверяем отдельно от параллельной серии реализаций.
void check_threads() {
    const grfs::Grid grid{91, 73};
    const grfs::Covariance model{.1, {{grfs::Kernel::exponential, .9, 8., 4., 25.}}};
    const std::vector<grfs::Point> points{{0., 0., 1.}, {3.5, 6., 0.}};
    const grfs::Simulator plan(grid, model, points);
    grfs::Options parallel;
    parallel.fft_threads = 4;
    const grfs::Simulator threaded(grid, model, points, {}, parallel);
    std::vector<double> serial, parallel_field;
    threaded.generate(71, parallel_field);
    plan.generate(71, serial);
    if (parallel_field != serial) {
        throw std::runtime_error("GRFS: число потоков FFT повлияло на результат");
    }

    constexpr std::array<std::uint64_t, 4> seeds{18, 0, 71, 3};
    std::array<std::future<std::vector<double>>, seeds.size()> results;
    for (std::size_t i = 0; i < seeds.size(); ++i) {
        results[i] = std::async(std::launch::async, [plan, seed = seeds[i]] {
            std::vector<double> field;
            plan.generate(seed, field);
            return field;
        });
    }
    grfs::Workspace work;
    for (std::size_t i = seeds.size(); i > 0; --i) {
        plan.generate(seeds[i - 1], serial, work);
        if (results[i - 1].get() != serial) {
            throw std::runtime_error("GRFS: порядок генерации повлиял на результат");
        }
    }
}

void check_fft() {
    grfs::Options options;
    options.optimize_fft_size = true;
    const grfs::Covariance model{0., {{grfs::Kernel::gaussian, 1., 12., 8., 35.}}};
    // На 12×12 короткое вложение 24×24 не проходит проверку спектра.
    const grfs::Simulator expanded({12, 12}, model, {}, {}, options);
    std::vector<double> field;
    expanded.generate(71, field);
    if (field.size() != 12 * 12 ||
        !std::all_of(field.begin(), field.end(), [](double x) { return std::isfinite(x); })) {
        throw std::runtime_error("GRFS: некорректное поле после расширения FFT");
    }
    options.max_embedding_nodes = 24 * 24;
    try {
        const grfs::Simulator impossible({12, 12}, model, {}, {}, options);
        throw std::logic_error("GRFS: игнорируется ограничение на расширение FFT");
    } catch (const std::runtime_error&) {
    }
}

} // namespace

int main() {
    try {
        check_fft();
        check_threads();
        const sgs::Covariance model{.1, {{sgs::Kernel::spherical, partial_sill, {{major, minor, 1.}}}}};
        sgs::Options options;
        options.mean = expected_mean;
        options.max_neighbors = nx * ny;
        check_ensemble("SGS", [&](std::uint64_t seed, std::vector<double>& field) {
            options.seed = seed;
            sgs::simulate({nx, ny, 1}, model, field, options);
        });
        const grfs::Covariance covariance{.1, {{grfs::Kernel::spherical, partial_sill, major, minor, 0.}}};
        for (bool optimize : {false, true}) {
            grfs::Options settings;
            settings.mean = expected_mean;
            settings.optimize_fft_size = optimize;
            const grfs::Simulator simulator({nx, ny}, covariance, {}, {}, settings);
            grfs::Workspace work;
            check_ensemble(optimize ? "GRFS optimized" : "GRFS",
                           [&](std::uint64_t seed, std::vector<double>& field) {
                               simulator.generate(seed, field, work);
                           });
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
