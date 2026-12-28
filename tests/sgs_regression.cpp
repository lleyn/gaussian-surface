#include <gaussian_surface/sgs_compact.h>
#include <gaussian_surface/grfs_compact.h>

#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void check_grid() {
    for (double origin : {1.e16, -1.e16}) {
        const sgs::Grid grid{5, 1, 1, {origin, 0., 0.}, {2., 1., 1.}};
        for (std::size_t i = 0; i < grid.nx; ++i) {
            const double x = std::fma(static_cast<double>(i), grid.spacing.x, origin);
            check(grid.cell_at({x, 0., 0.}) == i, "SGS: центр попал в соседнюю ячейку");
        }
    }

    const sgs::Grid grid{3, 1, 1};
    check(grid.cell_at({-.5, 0., 0.}) == 0, "SGS: потеряна левая граница");
    check(grid.cell_at({.5, 0., 0.}) == 1, "SGS: середина должна относиться к правой ячейке");
    try {
        grid.cell_at({2.5, 0., 0.});
        throw std::runtime_error("SGS: принята точка за правой границей");
    } catch (const std::out_of_range&) {}

    // После перехода через 2^53 две соседние координаты округляются к одному числу.
    try {
        sgs::Grid{4, 1, 1, {0x1p53 - 1., 0., 0.}, {2., 1., 1.}}.validate();
        throw std::runtime_error("SGS: принята сетка с совпадающими центрами");
    } catch (const std::invalid_argument&) {}
}

void check_secondary() {
    sgs::Options options;
    options.colocated_cokriging = true;
    options.correlation_coefficient = 1.;
    // При единичной корреляции дисперсия равна нулю независимо от seed.
    for (double offset : {0., 1.e16, -1.e16}) {
        const auto field = sgs::simulate({2, 1, 1}, {1., {}}, options, {}, {}, nullptr,
                                         {offset, offset + 2.});
        check(std::abs(field.at(0) + 1.) < 1.e-12 && std::abs(field.at(1) - 1.) < 1.e-12,
              "SGS: сдвиг дополнительной карты изменил стандартные баллы");
    }
}

void check_weights() {
    const sgs::SurfaceCellGrid grid{1, 1, 0., 1., 0., 1.};
    for (double w : {1., (std::numeric_limits<double>::max)()}) {
        const auto stats = sgs::estimate_statistics(grid, {0.}, {
            {.2, .5, -1.e20, w}, {.5, .5, 1., w}, {.8, .5, 1.e20, w}
        });
        check(std::abs(stats.mean - 1. / 3.) < 1.e-12, "SGS: потеряно малое слагаемое");
    }
    const auto field = sgs::simulate_surface_cells({2, 1, 0., 1., 0., 1.}, {0., 0.}, {
        {0., 0., 1.e20, 1.}, {0., 0., 2., 3.}, {0., 0., -5.e19, 2.}, {0., 0., 888., 0.},
        {1., 0., 6., 2.}, {1., 0., 8., 3.}
    }, {});
    check(std::abs(field.at(0) - 1.) < 1.e-12 && std::abs(field.at(1) - 7.2) < 1.e-12,
          "SGS: неверное взвешенное среднее");
}

// Внешний тип поиска позволяет сравнить таблицу смещений с полным поиском по дереву.
struct TreeSearch : sgs::DefaultSearch {};

void check_regions() {
    const sgs::Grid grid{13, 11, 2};
    const sgs::Covariance model{.05, {{sgs::Kernel::spherical, .95, {{8., 4., 1.}}}}};
    sgs::Options options;
    options.search = {{5., 3., 1.}, 37.};
    options.max_neighbors = 8;
    std::vector<int> regions(grid.size(), 12);
    for (std::size_t i = 0; i < regions.size(); i += 7) regions[i] = -1;
    const auto field = sgs::simulate(grid, model, options, {{1, 5.}}, regions);
    const auto reference = sgs::simulate<TreeSearch>(grid, model, options, {{1, 5.}}, regions);
    for (std::size_t i = 0; i < regions.size(); ++i) {
        if (regions[i] < 0) {
            check(std::isnan(field.at(i)), "SGS: заполнена неактивная ячейка");
        } else {
            check(field.at(i) == reference.at(i), "SGS: таблица смещений и дерево выбрали разных соседей");
        }
    }

    // Изменение данных соседнего региона не должно менять поле в первом регионе.
    regions[1] = 15;
    const auto a = sgs::simulate(grid, model, options, {{1, 5.}}, regions);
    const auto b = sgs::simulate(grid, model, options, {{1, -8.}}, regions);
    for (std::size_t i = 0; i < regions.size(); ++i) {
        if (regions[i] == 12) check(a.at(i) == b.at(i), "SGS: нарушена изоляция регионов");
    }
}

} // namespace

void check_sgs() {
    check_grid();
    check_secondary();
    check_weights();
    check_regions();
}
