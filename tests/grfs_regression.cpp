#include <gaussian_surface/grfs_compact.h>
#include <gaussian_surface/sgs_compact.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <future>
#include <iostream>
#include <stdexcept>
#include <vector>

void check_sgs();

namespace {
namespace grfs = surface_grfs;

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

// Независимая билинейная интерполяция на сетке с единичным шагом.
void check_binding(const grfs::Grid& grid, const grfs::Covariance& model, const grfs::Options& options,
                   const std::vector<grfs::Point>& points, double trend = 0.) {
    std::vector<double> base;
    if (trend != 0.) base.assign(grid.nx * grid.ny, trend);
    const grfs::Simulator simulator(grid, model, points, base, options);
    grfs::Workspace work;
    for (std::uint64_t seed = 1; seed <= 100; ++seed) {
        const auto field = simulator.generate(seed, work);
        for (const auto& p : points) {
            const auto i = static_cast<std::size_t>(p.x);
            const auto j = static_cast<std::size_t>(p.y);
            const auto index = i + grid.nx * j;
            const double dx = p.x - static_cast<double>(i);
            const double dy = p.y - static_cast<double>(j);
            if (dx == 0. && dy == 0.) check(field.at(index) == p.value, "GRFS: изменено значение в узле");

            const auto row = [&](std::size_t start) {
                if (dx == 0.) return field.at(start);
                return (1. - dx) * field.at(start) + dx * field.at(start + 1);
            };
            double value = row(index);
            if (dy != 0.) value = (1. - dy) * value + dy * row(index + grid.nx);
            check(std::abs(value - p.value) <= 1.e-12, "GRFS: ошибка привязки между узлами");
        }
    }
}

void check_observations() {
    for (auto kind : {grfs::Kriging::simple, grfs::Kriging::ordinary}) {
        grfs::Options options;
        options.kriging = kind;
        const grfs::Covariance exponential{.1, {{grfs::Kernel::exponential, .9, 5., 4., 0.}}};
        for (const auto& model : {grfs::Covariance{}, exponential}) {
            for (double x : {2., 2.001, 2.01, 2.5}) {
                check_binding({32, 32}, model, options, {{x, 2., 0.}});
            }
            check_binding({2, 1}, model, options, {{0., 0., 0.}, {.5, 0., 0.}});
            check_binding({2, 1}, model, options, {{0., 0., 1.}, {.5, 0., 0.}});
            check_binding({32, 32}, model, options, {{2., 2., 0.}, {2.1, 2.5, 0.}, {2.23, 2., 0.}});
            check_binding({32, 32}, model, options, {{2.001, 2., 0.}}, 10000.);
        }
    }
    try {
        grfs::Simulator invalid({2, 1}, {}, {{.5, 0., 0.}, {.5, 0., 1.}});
        throw std::runtime_error("GRFS: пропущен конфликт значений");
    } catch (const std::invalid_argument&) {}
}

void check_padding() {
    const grfs::Grid grid{15, 1};
    const grfs::Covariance model{0., {{grfs::Kernel::spherical, 1., 5., 5., 0.}}};
    for (double factor : {1., .9, .1, 0.}) {
        grfs::Options options;
        options.mean = 0.;
        options.simulation_extent_factor = factor;
        const grfs::Simulator a(grid, model, {{0., 0., 0.}}, {}, options);
        const grfs::Simulator b(grid, model, {{0., 0., 10.}}, {}, options);
        // Для .9 отступ после округления тоже достаточен. Для .1 период равен 16,
        // и последний узел видит первый на расстоянии 2 вместо 14.
        check(a.diagnostics().periodic_aliasing_possible == (factor < .9),
              "GRFS: неверный признак наложения краёв FFT");
        if (factor != 0.) {
            const double difference = b.generate(42).back() - a.generate(42).back();
            const double expected = factor == .1 ? 4.32 : 0.;
            check(std::abs(difference - expected) < 1.e-12, "GRFS: неверное влияние противоположного края");
        }
    }
}

void check_reuse() {
    grfs::Options options;
    options.search_mode = grfs::SearchMode::local;
    options.max_neighbors = 2;
    options.cache_local_weights = true;
    const grfs::Simulator simulator({16, 16}, {}, {{1., 2., 1.}, {2., 3., 0.}, {4., 5., 2.}}, {}, options);
    check(simulator.diagnostics().correction == grfs::Correction::cached, "GRFS: не используется кэш");
    const auto reference = simulator.generate(42);
    auto task = std::async(std::launch::async, [&] { return simulator.generate(42); });
    grfs::Workspace work;
    check(simulator.generate(43, work) != reference, "GRFS: не учитывается seed");
    check(simulator.generate(42, work) == reference && task.get() == reference,
          "GRFS: нарушена воспроизводимость независимых запусков");
}
} // namespace

int main() {
    try {
        check_sgs();
        std::cout << "SGS OK\n";
        check_observations();
        check_padding();
        check_reuse();
        std::cout << "GRFS OK\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
