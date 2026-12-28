#include <gaussian_surface/sgs_compact.h>
#include <gaussian_surface/grfs_compact.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cmath>
#include <cstddef>
#include <future>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

void check(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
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
        static_cast<void>(grid.cell_at({2.5, 0., 0.}));
        throw std::runtime_error("SGS: принята точка за правой границей");
    } catch (const std::out_of_range&) {
    }

    // После перехода через 2^53 две соседние координаты округляются к одному числу.
    try {
        sgs::Grid{4, 1, 1, {0x1p53 - 1., 0., 0.}, {2., 1., 1.}}.validate();
        throw std::runtime_error("SGS: принята сетка с совпадающими центрами");
    } catch (const std::invalid_argument&) {
    }
}

void check_secondary() {
    sgs::Options options;
    options.colocated_cokriging = true;
    options.correlation_coefficient = 1.;
    // При единичной корреляции дисперсия равна нулю независимо от seed.
    for (double offset : {0., 1.e16, -1.e16}) {
        const auto field =
            sgs::simulate({2, 1, 1}, {1., {}}, options, {}, {}, nullptr, {offset, offset + 2.});
        check(std::abs(field.at(0) + 1.) < 1.e-12 && std::abs(field.at(1) - 1.) < 1.e-12,
              "SGS: сдвиг дополнительной карты изменил стандартные баллы");
    }
}

void check_weights() {
    const sgs::SurfaceCellGrid grid{1, 1, 0., 1., 0., 1.};
    for (double w : {1., (std::numeric_limits<double>::max)()}) {
        const auto stats =
            sgs::estimate_statistics(grid, {0.}, {{.2, .5, -1.e20, w}, {.5, .5, 1., w}, {.8, .5, 1.e20, w}});
        check(std::abs(stats.mean - 1. / 3.) < 1.e-12, "SGS: потеряно малое слагаемое");
    }
    const auto field = sgs::simulate_surface_cells({2, 1, 0., 1., 0., 1.}, {0., 0.},
                                                   {{0., 0., 1.e20, 1.},
                                                    {0., 0., 2., 3.},
                                                    {0., 0., -5.e19, 2.},
                                                    {0., 0., 888., 0.},
                                                    {1., 0., 6., 2.},
                                                    {1., 0., 8., 3.}},
                                                   {});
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
    for (std::size_t i = 0; i < regions.size(); i += 7) {
        regions[i] = -1;
    }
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
        if (regions[i] == 12) {
            check(a.at(i) == b.at(i), "SGS: нарушена изоляция регионов");
        }
    }
}

void check_neighbor_search() {
    // Одни и те же данные проверяют таблицу и два независимых способа обхода дерева.
    sgs::SimulationInput input;
    input.grid = {16, 16, 3};
    input.covariance = {.1, {{sgs::Kernel::exponential, .9, {{6., 4., 2.}}}}};
    input.options.search = {{4., 3., 1.}, 17.};
    input.options.max_neighbors = 7;
    input.regions.resize(input.grid.size());
    for (int count : {1, 2, 8, 24}) {
        for (std::size_t i = 0; i < input.regions.size(); ++i) {
            input.regions[i] = i % 11 == 0 ? -1 : static_cast<int>(i % static_cast<std::size_t>(count));
        }
        // Одна из областей состоит всего из одного контрольного узла.
        input.regions[1] = count - 1;
        if (count > 1) {
            for (std::size_t i = 2; i < input.regions.size(); ++i) {
                if (input.regions[i] == count - 1) {
                    input.regions[i] = 0;
                }
            }
        }
        input.hard = {{1, -3.}, {3, 5.}};
        sgs::Diagnostics actual_info;
        sgs::Diagnostics reference_info;
        const auto actual = sgs::simulate(input, actual_info);
        const auto reference = sgs::simulate<TreeSearch>(input, reference_info);
        const auto expected = count > 8 ? sgs::SearchMethod::kd_tree : sgs::SearchMethod::offsets;
        check(actual_info.preparation.search == expected, "SGS: неверный путь поиска");
        check(reference_info.preparation.search == sgs::SearchMethod::external,
              "SGS: не вызван внешний поиск");
        check(actual_info.generation.mean_neighbors == reference_info.generation.mean_neighbors,
              "SGS: изменилось число соседей");
        for (std::size_t i = 0; i < input.regions.size(); ++i) {
            if (input.regions[i] < 0) {
                check(std::isnan(actual[i]), "SGS: неактивная ячейка");
            } else {
                check(actual[i] == reference[i], "SGS: регрессия в выборе соседей");
            }
        }
    }
}

void check_diagnostics() {
    sgs::SimulationInput input;
    input.grid = {4, 1, 1};
    input.options.max_neighbors = (std::numeric_limits<std::size_t>::max)();
    input.regions = {0, 0, 0, -1};
    input.covariance = {1., {}};
    sgs::Diagnostics info;
    const auto simulated = sgs::simulate(input, info);
    const auto memory = sgs::estimate_memory(input.grid, input.options, input.regions);
    check(info.preparation.active_cells == 3 && info.preparation.control_cells == 0 &&
              info.generation.simulated_cells == 3 && info.generation.unconditional_cells == 1,
          "SGS: неверное число смоделированных ячеек");
    check(info.generation.minimum_neighbors == 0 && info.generation.maximum_neighbors == 2 &&
              info.generation.mean_neighbors == 1.,
          "SGS: неверная статистика соседей");
    check(info.generation.minimum_conditional_variance == 1. && info.generation.variance_corrections == 0,
          "SGS: неверная дисперсия белого шума");
    check(memory.peak_bytes() == info.preparation.memory.peak_bytes() &&
              memory.cache_bytes == 7 * sizeof(double),
          "SGS: неверная оценка памяти");
    const auto plain = sgs::simulate(input.grid, input.covariance, input.options, {}, input.regions);
    check(std::equal(plain.begin(), plain.begin() + 3, simulated.begin()),
          "SGS: диагностика повлияла на seed");

    input.hard = {{0, 4.}, {0, 4.}, {2, -2.}};
    const auto constrained = sgs::simulate(input, info);
    check(info.preparation.control_cells == 2 && info.generation.simulated_cells == 1 &&
              info.generation.unconditional_cells == 0 && info.generation.maximum_control_error == 0. &&
              constrained[0] == 4. && constrained[2] == -2.,
          "SGS: неверная диагностика повторных точек");

    input.hard.clear();
    std::fill(input.regions.begin(), input.regions.end(), -1);
    const auto empty = sgs::simulate(input, info);
    check(std::isnan(empty[0]) && info.preparation.search == sgs::SearchMethod::none &&
              info.generation.simulated_cells == 0 && info.preparation.memory.cache_bytes == 0 &&
              info.generation.minimum_conditional_variance == 0.,
          "SGS: не очищена диагностика пустой маски");

    sgs::SurfaceInput layer;
    layer.grid = {3, 1};
    layer.base = {12., 13., 14.};
    layer.options.distribution = sgs::Distribution::normal;
    layer.options.standard_deviation = 0.;
    const auto constant = sgs::simulate_surface(layer, info);
    check(constant == layer.base && constant == sgs::simulate_surface(layer) &&
              info.preparation.search == sgs::SearchMethod::none,
          "SGS: постоянная поверхность");

    sgs::SurfaceCellsInput cells;
    cells.grid = {2, 1, 0., 1., 0., 1.};
    cells.base = {10., 15.};
    cells.points = {{0., 0., 5.}, {0., 0., 7.}};
    const auto result = sgs::simulate_surface_cells(cells, info);
    check(result == sgs::simulate_surface_cells(cells) && result[0] == 6. &&
              info.preparation.control_cells == 1,
          "SGS: именованный ввод по ячейкам");
}

void check_failures() {
    sgs::SimulationInput input;
    input.grid = {3, 1, 1};
    input.hard = {{0, 1.}, {2, 2.}};
    // При таких дальностях R округляется до матрицы из единиц.
    input.covariance = {0., {{sgs::Kernel::gaussian, 1., {{1.e20, 1.e20, 1.e20}}}}};
    try {
        static_cast<void>(sgs::simulate(input));
        throw std::logic_error("SGS: не обнаружена вырожденная матрица");
    } catch (const std::runtime_error&) {
    }

    input.hard = {{3, 1.}};
    try {
        static_cast<void>(sgs::simulate(input));
        throw std::runtime_error("SGS: принята несуществующая ячейка");
    } catch (const std::out_of_range&) {
    }

    input.hard.clear();
    input.options.estimate_correlation = true;
    try {
        static_cast<void>(sgs::simulate(input));
        throw std::runtime_error("SGS: оценка корреляции без совместного кригинга");
    } catch (const std::invalid_argument&) {
    }

    try {
        static_cast<void>(sgs::estimate_memory({1u << 25, 1u << 25, 1u << 12}));
        throw std::runtime_error("SGS: пропущено переполнение размера буферов");
    } catch (const std::length_error&) {
    }
}

// Для трёх узлов на прямой E[Y₁|Y₀=2] = 2c₁, Var[Y₁|Y₀] = 1 − c₁².
// При простой и обычной постановке решаем разные системы с одной ковариацией.
void check_conditioning() {
    sgs::SimulationInput input;
    input.grid = {3, 1, 1};
    input.covariance = {.1, {{sgs::Kernel::spherical, .9, {{4., 4., 1.}}}}};
    constexpr double c1 = .9 * .6328125;
    constexpr double c2 = .9 * .3125;
    constexpr std::size_t draws = 4096;
    for (const bool ordinary : {false, true}) {
        input.options.kriging = ordinary ? sgs::Kriging::ordinary : sgs::Kriging::simple;
        input.hard = {{0, 2.}};
        if (ordinary) {
            input.hard.push_back({2, 4.});
        }
        const double mean = ordinary ? 3. : 2. * c1;
        const double variance = ordinary ? 1. + .5 * (1. + c2) - 2. * c1 : 1. - c1 * c1;
        double sum = 0.;
        double square = 0.;
        for (std::size_t k = 0; k < draws; ++k) {
            input.options.seed = k;
            const auto field = sgs::simulate(input);
            check(field[0] == 2. && (!ordinary || field[2] == 4.), "SGS: нарушены точные условия");
            const double deviation = field[1] - mean;
            sum += deviation;
            square += deviation * deviation;
        }
        check(std::abs(sum / draws) < 6. * std::sqrt(variance / draws), "SGS: смещение условного среднего");
        check(std::abs(square / draws - variance) < 6. * variance * std::sqrt(2. / draws),
              "SGS: ошибка условной дисперсии");
    }
}

void check_axes() {
    const double longest = (std::numeric_limits<double>::max)();
    const double shortest = std::numeric_limits<double>::denorm_min();
    for (double angle : {-450., -90., 90., 270., 450.}) {
        const sgs::Covariance model{0., {{sgs::Kernel::gaussian, 1., {{longest, shortest, 1.}, angle}}}};
        check(std::abs(model.value({longest, 0., 0.}) - .05) < 1.e-15, "SGS: поворот большой полуоси");
        check(std::abs(model.value({longest, shortest, 0.}) - .0025) < 1.e-15,
              "SGS: потеря малой компоненты при масштабировании");
    }
}

void check_threads() {
    sgs::SimulationInput input;
    input.grid = {17, 19, 3};
    input.covariance = {.1, {{sgs::Kernel::gaussian, .9, {{8., 4., 2.}}}}};
    input.options.seed = 1234;
    const auto run = [&] {
        sgs::Diagnostics info;
        return sgs::simulate(input, info);
    };
    auto concurrent = std::async(std::launch::async, run);
    const auto expected = sgs::simulate(input);
    check(run() == expected && concurrent.get() == expected, "SGS: параллельный вызов изменил реализацию");
}

} // namespace

void check_sgs() {
    check_grid();
    check_secondary();
    check_weights();
    check_regions();
    check_neighbor_search();
    check_diagnostics();
    check_failures();
    check_conditioning();
    check_axes();
    check_threads();
}
