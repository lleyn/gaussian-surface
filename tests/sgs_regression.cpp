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
        std::vector<double> field;
        sgs::simulate({2, 1, 1}, {1., {}}, field, options, {}, {}, nullptr, {offset, offset + 2.});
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
    std::vector<double> field;
    sgs::simulate_surface_cells({2, 1, 0., 1., 0., 1.}, {0., 0.},
                                {{0., 0., 1.e20, 1.},
                                 {0., 0., 2., 3.},
                                 {0., 0., -5.e19, 2.},
                                 {0., 0., 888., 0.},
                                 {1., 0., 6., 2.},
                                 {1., 0., 8., 3.}},
                                {}, field);
    check(std::abs(field.at(0) - 1.) < 1.e-12 && std::abs(field.at(1) - 7.2) < 1.e-12,
          "SGS: неверное взвешенное среднее");
}

// Внешний тип поиска позволяет сравнить таблицу смещений с полным поиском по дереву.
struct TreeSearch : sgs::DefaultSearch {};

struct InvalidSearch : TreeSearch {
    void nearest(const neighbor_search::Position<3>&, neighbor_search::Query query,
                 neighbor_search::Candidates& out) const {
        out.emplace_back(0., query.count);
    }
};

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
    std::vector<double> field, reference;
    sgs::simulate(grid, model, field, options, {{1, 5.}}, regions);
    sgs::simulate<TreeSearch>(grid, model, reference, options, {{1, 5.}}, regions);
    try {
        std::vector<double> invalid;
        sgs::simulate<InvalidSearch>(grid, model, invalid, options, {{1, 5.}}, regions);
        throw std::runtime_error("SGS: принят индекс соседа за пределами сетки");
    } catch (const std::invalid_argument&) {
    }
    for (std::size_t i = 0; i < regions.size(); ++i) {
        if (regions[i] < 0) {
            check(std::isnan(field.at(i)), "SGS: заполнена неактивная ячейка");
        } else {
            check(field.at(i) == reference.at(i), "SGS: таблица смещений и дерево выбрали разных соседей");
        }
    }

    // Изменение данных соседнего региона не должно менять поле в первом регионе.
    regions[1] = 15;
    sgs::simulate(grid, model, field, options, {{1, 5.}}, regions);
    sgs::simulate(grid, model, reference, options, {{1, -8.}}, regions);
    for (std::size_t i = 0; i < regions.size(); ++i) {
        if (regions[i] == 12) {
            check(field.at(i) == reference.at(i), "SGS: нарушена изоляция регионов");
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
    std::vector<double> actual, reference;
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
        sgs::simulate(input, actual);
        sgs::simulate<TreeSearch>(input, reference);
        for (std::size_t i = 0; i < input.regions.size(); ++i) {
            if (input.regions[i] < 0) {
                check(std::isnan(actual[i]), "SGS: неактивная ячейка");
            } else {
                check(actual[i] == reference[i], "SGS: регрессия в выборе соседей");
            }
        }
    }
}

// Совпадение выхода и входа должно обнаруживаться до записи первого значения.
template <class Function> void check_alias(std::vector<double>& data, Function simulate) {
    const auto before = data;
    try {
        simulate();
        throw std::runtime_error("SGS: выходной массив совпадает с входной картой");
    } catch (const std::invalid_argument&) {
        check(data == before, "SGS: испорчены входные данные");
    }
}

void check_output() {
    sgs::SimulationInput input;
    input.grid = {4, 1, 1};
    input.options.max_neighbors = (std::numeric_limits<std::size_t>::max)();
    input.regions = {0, 0, 0, -1};
    input.covariance = {1., {}};
    std::vector<double> out(8, 42.), reference;
    const auto* storage = out.data();
    sgs::simulate(input, out);
    sgs::simulate(input.grid, input.covariance, reference, input.options, {}, input.regions);
    check(out.data() == storage && out.size() == 4 && std::isnan(out[3]), "SGS: выходной массив или маска");
    check(std::equal(out.begin(), out.begin() + 3, reference.begin()),
          "SGS: именованный ввод изменил результат");

    input.hard = {{0, 4.}, {0, 4.}, {2, -2.}};
    sgs::simulate(input, out);
    check(out[0] == 4. && std::isfinite(out[1]) && out[2] == -2. && std::isnan(out[3]),
          "SGS: повторные точки");

    input.options.colocated_cokriging = true;
    input.secondary = {1., 2., 3., 4.};
    check_alias(input.secondary, [&] { sgs::simulate(input, input.secondary); });
    input.options.colocated_cokriging = false;
    input.secondary.clear();
    input.hard.clear();
    std::fill(input.regions.begin(), input.regions.end(), -1);
    sgs::simulate(input, out);
    check(out.size() == 4 &&
              std::all_of(out.begin(), out.end(), [](double value) { return std::isnan(value); }),
          "SGS: после смены маски остались старые значения");

    sgs::SurfaceInput layer;
    layer.grid = {3, 1};
    layer.base = {12., 13., 14.};
    layer.options.distribution = sgs::Distribution::normal;
    layer.options.standard_deviation = 0.;
    sgs::simulate_surface(layer, out);
    check(out == layer.base && out.data() == storage, "SGS: постоянная поверхность");
    check_alias(layer.base, [&] { sgs::simulate_surface(layer, layer.base); });

    sgs::SurfaceCellsInput cells;
    cells.grid = {2, 1, 0., 1., 0., 1.};
    cells.base = {10., 15.};
    cells.points = {{0., 0., 5.}, {0., 0., 7.}};
    std::vector<sgs::CellData> hard{{1, 0.}};
    const auto grid = sgs::prepare_surface_cells(cells.grid, cells.points, hard);
    check(hard.size() == 1 && grid.x0 == .25 && grid.y0 == .5 && grid.dx == .5 && grid.dy == 1.,
          "SGS: подготовка центров и контрольных точек");
    for (std::uint64_t seed : {1u, 42u}) {
        cells.options.seed = seed;
        sgs::simulate_surface_cells(cells, out);
        sgs::simulate_surface(grid, cells.base, cells.covariance, reference, cells.options, hard);
        check(out.data() == storage && out.size() == 2 && out[0] == 6. && out == reference,
              "SGS: повторная симуляция по подготовленным ячейкам");
    }
    check_alias(cells.base, [&] { sgs::simulate_surface_cells(cells, cells.base); });
    cells.options.colocated_cokriging = true;
    cells.secondary = {1., 2.};
    check_alias(cells.secondary, [&] { sgs::simulate_surface_cells(cells, cells.secondary); });
}

void check_failures() {
    std::vector<double> field;
    sgs::SimulationInput input;
    input.grid = {3, 1, 1};
    input.hard = {{0, 1.}, {2, 2.}};
    // При таких дальностях R округляется до матрицы из единиц.
    input.covariance = {0., {{sgs::Kernel::gaussian, 1., {{1.e20, 1.e20, 1.e20}}}}};
    try {
        sgs::simulate(input, field);
        throw std::logic_error("SGS: не обнаружена вырожденная матрица");
    } catch (const std::runtime_error&) {
    }

    input.hard = {{3, 1.}};
    try {
        sgs::simulate(input, field);
        throw std::runtime_error("SGS: принята несуществующая ячейка");
    } catch (const std::out_of_range&) {
    }

    sgs::Options fixed;
    fixed.distribution = sgs::Distribution::normal;
    fixed.mean = 1.e308;
    fixed.standard_deviation = 0.;
    try {
        sgs::simulate_surface({1, 1}, {1.e308}, {}, field, fixed);
        throw std::runtime_error("SGS: принято несовместимое с базой постоянное смещение");
    } catch (const std::invalid_argument&) {
    }

    input.hard.clear();
    input.options.estimate_correlation = true;
    try {
        sgs::simulate(input, field);
        throw std::runtime_error("SGS: оценка корреляции без совместного кригинга");
    } catch (const std::invalid_argument&) {
    }

    try {
        sgs::simulate({1u << 25, 1u << 25, 1u << 15}, {}, field);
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
    std::vector<double> field;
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
            sgs::simulate(input, field);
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

void check_progress() {
    struct Cancelled {};
    sgs::SimulationInput input;
    input.grid = {32, 16, 1};
    input.hard = {{0, 1.}};
    input.options.seed = 42;
    std::vector<double> field, expected;
    sgs::simulate(input, expected);

    std::size_t steps = 511, previous = 0, calls = 0;
    bool cancel = true;
    input.options.progress = [&](std::size_t done, std::size_t total) {
        check(total == steps && done <= total && (calls ? done > previous : done == 0),
              "SGS: нарушен порядок прогресса");
        previous = done;
        ++calls;
        if (cancel && done >= total / 2 && done < total) {
            throw Cancelled{};
        }
    };
    try {
        sgs::simulate(input, field);
        throw std::runtime_error("SGS: пропущена отмена в середине расчёта");
    } catch (const Cancelled&) {
    }
    cancel = false;
    calls = 0;
    sgs::simulate(input, field);
    check(previous == steps && calls <= 201 && field == expected,
          "SGS: неверный результат или прогресс после отмены");

    input.options.distribution = sgs::Distribution::normal;
    input.options.mean = 1.;
    input.options.standard_deviation = 0.;
    calls = 0;
    sgs::simulate(input, field);
    check(previous == steps && calls > 2, "SGS: пропущен прогресс постоянного поля");

    input.grid = {2, 1, 1};
    input.regions = {0, -1};
    steps = 1;
    calls = 0;
    sgs::simulate(input, field);
    check(previous == steps && calls == 2, "SGS: неверный прогресс без свободных ячеек");
}

void check_threads() {
    sgs::SimulationInput input;
    input.grid = {17, 19, 3};
    input.covariance = {.1, {{sgs::Kernel::gaussian, .9, {{8., 4., 2.}}}}};
    input.options.seed = 1234;
    const auto run = [&] {
        std::vector<double> result;
        sgs::simulate(input, result);
        return result;
    };
    auto concurrent = std::async(std::launch::async, run);
    const auto expected = run();
    check(run() == expected && concurrent.get() == expected, "SGS: параллельный вызов изменил реализацию");
}

} // namespace

void check_sgs() {
    check_grid();
    check_secondary();
    check_weights();
    check_regions();
    check_neighbor_search();
    check_output();
    check_failures();
    check_conditioning();
    check_axes();
    check_progress();
    check_threads();
}
