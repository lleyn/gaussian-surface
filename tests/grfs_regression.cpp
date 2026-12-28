#include <gaussian_surface/grfs_compact.h>
#include <gaussian_surface/sgs_compact.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <future>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

void check_sgs();

namespace {
namespace grfs = surface_grfs;

void check(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

// Независимая билинейная интерполяция на сетке с единичным шагом.
void check_binding(const grfs::Grid& grid, const grfs::Covariance& model, const grfs::Options& options,
                   const std::vector<grfs::Point>& points, double trend = 0.) {
    std::vector<double> base;
    if (trend != 0.) {
        base.assign(grid.nx * grid.ny, trend);
    }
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
            if (dx == 0. && dy == 0.) {
                check(field.at(index) == p.value, "GRFS: изменено значение в узле");
            }

            const auto row = [&](std::size_t start) {
                if (dx == 0.) {
                    return field.at(start);
                }
                return (1. - dx) * field.at(start) + dx * field.at(start + 1);
            };
            double value = row(index);
            if (dy != 0.) {
                value = (1. - dy) * value + dy * row(index + grid.nx);
            }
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
    // Верхняя граница фиксирует всю опору, включая четыре узла внутри ячейки.
    for (double scale : {1., std::ldexp(1., -400)}) {
        grfs::Options limits;
        limits.distribution = grfs::Distribution::normal;
        limits.minimum = -2. * scale;
        limits.maximum = 0.;
        limits.mean = -scale;
        limits.standard_deviation = scale;
        const grfs::Simulator single({2, 2}, {}, {{.25, .75, 0.}}, {}, limits);
        const grfs::Simulator block({3, 1}, {}, {{.5, 0., 0.}, {1.5, 0., -scale}}, {}, limits);
        for (std::uint64_t seed = 1; seed <= 8; ++seed) {
            check(single.generate(seed) == std::vector<double>(4, 0.), "GRFS: опора на верхней границе");
            const auto field = block.generate(seed);
            check(field[0] == 0. && field[1] == 0. && std::abs(field[2] / scale + 2.) < 1.e-13,
                  "GRFS: общая опора на верхней границе");
        }
    }
    try {
        grfs::Simulator invalid({2, 1}, {}, {{.5, 0., 0.}, {.5, 0., 1.}});
        throw std::runtime_error("GRFS: пропущен конфликт значений");
    } catch (const std::invalid_argument&) {
    }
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
        check(a.diagnostics().periodic == (factor == 0.), "GRFS: неверный признак периодического режима");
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

template <class Error, class Operation> void rejects(Operation operation, const char* message) {
    try {
        operation();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error(message);
}

// Копия симулятора не должна копировать даже предоставленный извне индекс.
struct NonCopyableTree : grfs::DefaultSearch {
    NonCopyableTree() = default;
    NonCopyableTree(const NonCopyableTree&) = delete;
    NonCopyableTree& operator=(const NonCopyableTree&) = delete;
};

void check_copy_and_buffers() {
    using Simulator = grfs::BasicSimulator<NonCopyableTree>;
    static_assert(std::is_nothrow_copy_constructible_v<Simulator>);
    static_assert(std::is_nothrow_move_constructible_v<Simulator>);
    const grfs::Grid grid{12, 16};
    const std::vector<grfs::Point> points{{2., 2., 1.}, {3., 1., 0.}, {6., 6., 3.}};
    grfs::Options options;
    options.search_mode = grfs::SearchMode::local;
    options.max_neighbors = 2;
    const Simulator local(grid, {}, points, {}, options);
    const auto reference = local.generate(15);
    auto copy = local;
    const auto moved = std::move(copy);
    check(copy.info().embedding_nx == 0, "GRFS: состояние после перемещения");
    rejects<std::logic_error>([&] { (void)copy.generate(15); }, "GRFS: использован перемещённый план");
    grfs::Workspace work;
    check(moved.generate(15, work) == reference, "GRFS: копирование изменило поле");
    check(work.support_before.empty(), "GRFS: лишние данные без запроса диагностики");
    // У другого плана те же ID, но меняется матрица соседей.
    const grfs::Covariance other_model{.05, {{grfs::Kernel::spherical, .95, 10., 4., 25.}}};
    const Simulator other(grid, other_model, points, {}, options);
    const auto other_field = other.generate(15);
    check(other_field != reference && other.generate(15, work) == other_field,
          "GRFS: Workspace сохранил веса предыдущего плана");
    options.max_neighbors = 1;
    const Simulator smaller(grid, other_model, points, {}, options);
    check(smaller.generate(16, work) == smaller.generate(16), "GRFS: смена числа соседей");
    check(moved.generate(15, work) == reference, "GRFS: повторное использование буферов");
    auto task = std::async(std::launch::async, [moved] { return moved.generate(15); });
    check(local.generate(15) == reference && task.get() == reference,
          "GRFS: параллельные копии используют общий рабочий буфер");
}

// Некомпактное гладкое ядро даёт отрицательные частоты на короткой
// сетке. Проверяем, что оптимизация сохраняет путь к расширению степенями 2.
void check_fft_fallback() {
    const grfs::Grid grid{3, 1};
    const grfs::Covariance model{0., {{grfs::Kernel::gaussian, 1., 5., 5., 0.}}};
    grfs::Options options;
    options.optimize_fft_size = true;
    const auto estimate = grfs::estimate_memory(grid, model, 0, options);
    const grfs::Simulator simulator(grid, model, {}, {}, options);
    const auto info = simulator.diagnostics();
    check(info.fft_fallback && info.memory.embedding_nx > estimate.embedding_nx &&
              info.memory.embedding_nx == simulator.info().embedding_nx && !info.periodic_aliasing_possible,
          "GRFS: пропущено расширение спектральной сетки");
    const grfs::Simulator standard(grid, model);
    check(standard.generate(42) == simulator.generate(42),
          "GRFS: изменился seed после возврата к обычному FFT");
}

void check_memory() {
    const grfs::Grid grid{12, 10};
    const std::vector<grfs::Point> points{{2., 2., 1.}, {3., 1., 0.}, {6., 6., 3.}};
    grfs::Options options;
    options.search_mode = grfs::SearchMode::local;
    options.max_neighbors = 2;
    options.cache_local_weights = true;
    const auto before = grfs::estimate_memory(grid, {}, points.size(), options);
    const auto expected =
        grid.nx * grid.ny * options.max_neighbors * (sizeof(std::uint16_t) + sizeof(double));
    check(before.cache_bytes == expected, "GRFS: неверный размер кэша");
    const grfs::Simulator cached(grid, {}, points, {}, options);
    const auto actual = cached.diagnostics().memory;
    check(actual.cache_bytes == expected && actual.prepared_bytes >= expected &&
              actual.preparation_peak_bytes >= actual.prepared_bytes &&
              actual.generation_bytes >= grid.nx * grid.ny * sizeof(double),
          "GRFS: пропущены буферы в оценке памяти");
    check(before.prepared_bytes == actual.prepared_bytes &&
              before.generation_bytes == actual.generation_bytes,
          "GRFS: при той же FFT-сетке изменилась оценка памяти");
    const auto trend = grfs::estimate_memory(grid, {}, points.size(), options, true);
    check(trend.prepared_bytes == before.prepared_bytes + grid.nx * grid.ny * sizeof(double),
          "GRFS: не учтена память тренда");
    options.max_cache_bytes = expected - 1;
    rejects<std::length_error>([&] { (void)grfs::Simulator(grid, {}, points, {}, options); },
                               "GRFS: пропущено превышение лимита кэша");
    options = {};
    options.max_control_points = (std::numeric_limits<std::size_t>::max)();
    rejects<std::length_error>(
        [&] { (void)grfs::estimate_memory(grid, {}, options.max_control_points, options); },
        "GRFS: пропущено переполнение оценки памяти");
}

void check_diagnostics() {
    const grfs::Simulator simulator({32, 32}, {}, {{2.001, 2., 0.}});
    grfs::Workspace work;
    grfs::GenerationDiagnostics report;
    bool corrected = false;
    for (std::uint64_t seed = 1; seed <= 100; ++seed) {
        const auto field = simulator.generate(seed, work, report);
        check(field == simulator.generate(seed), "GRFS: диагностика изменила реализацию");
        const double dx = 2.001 - 2.;
        const double error = std::abs((1. - dx) * field.at(66) + dx * field.at(67));
        check(report.max_binding_error == error && error < 1.e-12, "GRFS: неверная невязка в диагностике");
        corrected = corrected || (report.refinement_steps > 0 && report.max_binding_correction > 0.);
    }
    check(corrected, "GRFS: в диагностике отсутствуют численные уточнения");
    const grfs::Simulator unconditional({8, 8}, {});
    check(unconditional.generate(1, report) == unconditional.generate(1) && report.refinement_steps == 0 &&
              report.max_binding_error == 0. && report.max_binding_correction == 0.,
          "GRFS: не сброшена диагностика предыдущей реализации");

    grfs::Options options;
    options.distribution = grfs::Distribution::empirical;
    const grfs::Simulator bounded({4, 1}, {}, {{.5, 0., 1.}, {2.5, 0., 3.}}, {}, options);
    const auto field = bounded.generate(13, work, report);
    check(field == bounded.generate(13) && report.max_binding_error < 1.e-12 &&
              report.max_binding_correction <= 2. && std::abs(field[0] + field[1] - 2.) < 1.e-12 &&
              std::abs(field[2] + field[3] - 6.) < 1.e-12,
          "GRFS: привязка с ограничениями");
    const grfs::Simulator constant({2, 1}, {}, {{0., 0., 7.}}, {2., 3.}, options);
    check(constant.generate(12, work, report) == std::vector<double>({7., 8.}) &&
              report.max_binding_correction == 0. && constant.diagnostics().memory.embedding_nx == 0,
          "GRFS: вырожденное распределение с трендом");
}

void check_validation() {
    const grfs::Grid grid{8, 8};
    grfs::Options options;
    options.minimum_relative = true;
    rejects<std::invalid_argument>([&] { (void)grfs::Simulator(grid, {}, {}, {}, options); },
                                   "GRFS: относительный минимум без границы");
    const std::vector<grfs::Point> points{{1., 1., 0.}, {3., 2., 1.}};
    options = {};
    options.mean = 10.;
    options.kriging = grfs::Kriging::ordinary;
    options.approximate_search = true;
    options.standard_deviation = 2.;
    const auto ignored = grfs::Simulator(grid, {}, points, {}, options).diagnostics();
    check(ignored.ignored_local_options && ignored.ignored_distribution_options && ignored.ignored_mean &&
              !ignored.approximate_search,
          "GRFS: не указаны неиспользуемые параметры");
    options.search_mode = grfs::SearchMode::local;
    options.max_neighbors = 1;
    const auto active = grfs::Simulator(grid, {}, points, {}, options).diagnostics();
    check(active.approximate_search && active.local_approximation && !active.ignored_local_options,
          "GRFS: не указан приближённый поиск");
    rejects<std::runtime_error>(
        [] { (void)grfs::Simulator({2, 1}, {}, {{.25, 0., 1.}, {.25 + 1.e-10, 0., 1.}}); },
        "GRFS: не отклонены почти зависимые наблюдения");
    rejects<std::runtime_error>(
        [] { (void)grfs::Simulator({2, 1}, {}, {{.1, 0., 1.}, {.5, 0., 1.}, {.9, 0., 1.}}); },
        "GRFS: не отклонены линейно зависимые наблюдения");
}
} // namespace

int main() {
    try {
        check_sgs();
        std::cout << "SGS OK\n";
        check_observations();
        check_padding();
        check_reuse();
        check_copy_and_buffers();
        check_memory();
        check_fft_fallback();
        check_diagnostics();
        check_validation();
        std::cout << "GRFS OK\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
