#include "gaussian_surface/grfs_clean.h"
#include "gaussian_surface/grfs_no_comments.h"
#include "gaussian_surface/surface_grfs.h"

#include <algorithm>
#include <cmath>
#include <future>
#include <iostream>
#include <stdexcept>
#include <type_traits>

namespace {
using namespace surface_grfs;

#ifdef GAUSSIAN_SURFACE_USE_COMPACT_GRFS
static_assert(std::is_same_v<Simulator, surface_grfs::compact::Simulator>);
#endif

static_assert(!std::is_constructible_v<Simulator, Grid, Covariance, std::vector<Point>,
                                        std::vector<double>, Options, std::vector<double>>);

// Положительная, но почти нулевая опора в разложении должна приводить к ошибке.
void near_singular() {
    try {
        Simulator invalid({2, 1, 0, 0, 1, 1}, {1., {}}, {{0, 0, 1}, {5.e-8, 0, 2}});
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("Две почти зависимые точки приняты");
}

// Для каждого узла решаем задачу заново по трём ближайшим точкам.
// Так проверяем перенос ковариаций при частичной смене соседей.
void changing_neighbors() {
    const Grid grid{9, 5, 0, 0, 1, 1};
    const Covariance cov{.1, {{Kernel::exponential, .9, 6, 4, 15}}};
    const std::vector<Point> samples{{0, 0, 5}, {0, 4, 3}, {2, 1, 7}, {4, 4, 1}, {6, 2, 9}, {8, 0, 2}};
    for (auto type : {Kriging::simple, Kriging::ordinary}) {
        Options options;
        options.mean = 2.;
        options.kriging = type;
        options.search_mode = SearchMode::local;
        options.max_neighbors = 3;
        const auto local = Simulator(grid, cov, samples, {}, options).generate(12);
        options.search_mode = SearchMode::global;
        for (std::size_t i = 0; i < local.size(); ++i) {
            auto nearest = samples;
            auto distance = [&](const Point& p) {
                return std::hypot(p.x - double(i % grid.nx), p.y - double(i / grid.nx));
            };
            std::stable_sort(nearest.begin(), nearest.end(), [&](const Point& a, const Point& b) {
                return distance(a) < distance(b);
            });
            nearest.resize(options.max_neighbors);
            const auto reference = Simulator(grid, cov, nearest, {}, options).generate(12);
            if (!(std::abs(local[i] - reference[i]) < 1.e-10))
                throw std::runtime_error("При смене соседей изменилась поправка кригинга");
        }
    }
}

// Достаточно большая матрица для блочного разложения Eigen.
// Все вызовы одной модели должны использовать независимые рабочие массивы.
void reuse_system() {
    const Grid grid{32, 32, 0, 0, 1, 1};
    const Covariance cov{.1, {{Kernel::exponential, .9, 6, 4, 15}}};
    std::vector<Point> samples;
    for (int y = 0; y < 32; y += 2)
        for (int x = 0; x < 32; x += 2)
            samples.push_back({x + .5, y + .5, std::sin(x + 2. * y)});
    for (auto mode : {SearchMode::global, SearchMode::local}) {
        Options options;
        options.kriging = Kriging::ordinary;
        options.search_mode = mode;
        const Simulator sim(grid, cov, samples, {}, options);
        auto other = std::async(std::launch::async, [&] { return sim.generate(12); });
        const auto field = sim.generate(13);
        if (sim.generate(12) != other.get()) throw std::runtime_error("Различие при параллельном запуске");
        for (const auto& p : samples) {
            const auto i = std::size_t(p.x) + grid.nx * std::size_t(p.y);
            const auto z = (field[i] + field[i + 1] + field[i + grid.nx] + field[i + grid.nx + 1]) / 4.;
            if (!(std::abs(z - p.value) < 1.e-10)) throw std::runtime_error("Нарушена точная привязка");
        }
    }
}
} // namespace

int main() {
    try {
        near_singular();
        changing_neighbors();
        reuse_system();
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
