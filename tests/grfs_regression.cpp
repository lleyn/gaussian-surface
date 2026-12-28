#include <gaussian_surface/grfs_compact.h>
#include <gaussian_surface/sgs_compact.h>

#if defined(EIGEN_WORLD_VERSION) || defined(POCKETFFT_HDRONLY_H)
#error "The public SGS and GRFS headers must not include Eigen or PocketFFT"
#endif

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

// Эталонный запуск с пустым выходным вектором и новым рабочим буфером.
template <class Plan> std::vector<double> sample(const Plan& plan, std::uint64_t seed) {
    std::vector<double> field;
    plan.generate(seed, field);
    return field;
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
    std::vector<double> field;
    for (std::uint64_t seed = 1; seed <= 100; ++seed) {
        simulator.generate(seed, field, work);
        check(field.size() == grid.nx * grid.ny, "GRFS: размер поля");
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
            check(sample(single, seed) == std::vector<double>(4, 0.), "GRFS: опора на верхней границе");
            const auto field = sample(block, seed);
            check(field.size() == 3 && field[0] == 0. && field[1] == 0. &&
                      std::abs(field[2] / scale + 2.) < 1.e-13,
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
        // При периодах 15 и 16 расстояние до последнего узла равно 1 и 2.
        // Для .9 и 1 отступ достаточен, противоположный край вне радиуса ядра.
        const double difference = sample(b, 42).at(14) - sample(a, 42).at(14);
        const double expected = factor == 0. ? 7.04 : (factor == .1 ? 4.32 : 0.);
        check(std::abs(difference - expected) < 1.e-12, "GRFS: неверное влияние противоположного края");
    }
}

void check_reuse() {
    grfs::Options options;
    options.search_mode = grfs::SearchMode::local;
    options.max_neighbors = 2;
    options.cache_local_weights = true;
    const grfs::Simulator simulator({16, 16}, {}, {{1., 2., 1.}, {2., 3., 0.}, {4., 5., 2.}}, {}, options);
    const auto reference = sample(simulator, 42);
    auto task = std::async(std::launch::async, [&] { return sample(simulator, 42); });
    grfs::Workspace work;
    std::vector<double> field;
    simulator.generate(43, field, work);
    check(field != reference, "GRFS: не учитывается seed");
    simulator.generate(42, field, work);
    check(field == reference && task.get() == reference,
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

// Для GRFS достаточно add, build и nearest. Нет наследования, activate и копирования.
struct NonCopyableTree {
    using Position = neighbor_search::Position<2>;
    neighbor_search::KdTree<2> tree;

    NonCopyableTree() = default;
    NonCopyableTree(const NonCopyableTree&) = delete;
    NonCopyableTree& operator=(const NonCopyableTree&) = delete;

    void add(const Position& p, std::size_t id, bool active) { tree.add(p, id, active); }
    void build() { tree.build(); }
    void nearest(const Position& p, neighbor_search::Query query, neighbor_search::Candidates& out) const {
        tree.nearest(p, query, out);
    }
};

struct DuplicateTree : NonCopyableTree {
    void nearest(const Position&, neighbor_search::Query query, neighbor_search::Candidates& out) const {
        out.assign(query.count, neighbor_search::Candidate{0., 0});
    }
};

void check_copy_and_buffers() {
    using Simulator = grfs::BasicSimulator<NonCopyableTree>;
    static_assert(std::is_nothrow_copy_constructible_v<Simulator>);
    static_assert(std::is_nothrow_move_constructible_v<Simulator>);
    static_assert(!std::is_constructible_v<Simulator, grfs::Grid, grfs::Covariance, std::vector<grfs::Point>,
                                           const std::vector<double>&&>);
    const grfs::Grid grid{12, 16};
    const std::vector<grfs::Point> points{{2., 2., 1.}, {3., 1., 0.}, {6., 6., 3.}};
    grfs::Options options;
    options.search_mode = grfs::SearchMode::local;
    options.max_neighbors = 2;
    const Simulator local(grid, {}, points, {}, options);
    const auto reference = sample(local, 15);
    check(reference == sample(grfs::Simulator(grid, {}, points, {}, options), 15),
          "GRFS: внешний индекс изменил поле");
    rejects<std::invalid_argument>(
        [&] { sample(grfs::BasicSimulator<DuplicateTree>(grid, {}, points, {}, options), 15); },
        "GRFS: принят повтор индекса соседа");
    auto copy = local;
    const auto moved = std::move(copy);
    std::vector<double> field;
    rejects<std::logic_error>([&] { copy.generate(15, field); }, "GRFS: использован перемещённый план");
    grfs::Workspace work;
    moved.generate(15, field, work);
    check(field == reference, "GRFS: копирование изменило поле");
    // У другого плана те же ID, но меняется матрица соседей.
    const grfs::Covariance other_model{.05, {{grfs::Kernel::spherical, .95, 10., 4., 25.}}};
    const Simulator other(grid, other_model, points, {}, options);
    other.generate(15, field, work);
    check(field != reference && field == sample(other, 15),
          "GRFS: Workspace сохранил веса предыдущего плана");
    options.max_neighbors = 1;
    const Simulator smaller(grid, other_model, points, {}, options);
    smaller.generate(16, field, work);
    check(field == sample(smaller, 16), "GRFS: смена числа соседей");
    moved.generate(15, field, work);
    check(field == reference, "GRFS: повторное использование буферов");
    auto task = std::async(std::launch::async, [moved] { return sample(moved, 15); });
    check(sample(local, 15) == reference && task.get() == reference,
          "GRFS: параллельные копии используют общий рабочий буфер");
}

// Некомпактное гладкое ядро даёт отрицательные частоты на короткой
// сетке. Проверяем, что оптимизация сохраняет путь к расширению степенями 2.
void check_fft_fallback() {
    const grfs::Grid grid{3, 1};
    const grfs::Covariance model{0., {{grfs::Kernel::gaussian, 1., 5., 5., 0.}}};
    grfs::Options options;
    options.optimize_fft_size = true;
    const grfs::Simulator simulator(grid, model, {}, {}, options);
    const grfs::Simulator standard(grid, model);
    check(sample(standard, 42) == sample(simulator, 42),
          "GRFS: изменился seed после возврата к обычному FFT");
    options.max_embedding_nodes = 8;
    rejects<std::runtime_error>([&] { (void)grfs::Simulator(grid, model, {}, {}, options); },
                                "GRFS: принят отрицательный спектр при запрете расширения сетки");
}

void check_cache_limit() {
    const grfs::Grid grid{12, 10};
    const std::vector<grfs::Point> points{{2., 2., 1.}, {3., 1., 0.}, {6., 6., 3.}};
    grfs::Options options;
    options.search_mode = grfs::SearchMode::local;
    options.max_neighbors = 2;
    const grfs::Simulator local(grid, {}, points, {}, options);
    options.cache_local_weights = true;
    options.max_cache_bytes =
        grid.nx * grid.ny * options.max_neighbors * (sizeof(std::uint16_t) + sizeof(double));
    const grfs::Simulator cached(grid, {}, points, {}, options);
    check(sample(cached, 17) == sample(local, 17), "GRFS: кэш изменил поле с независимыми узлами");
    --options.max_cache_bytes;
    rejects<std::length_error>([&] { (void)grfs::Simulator(grid, {}, points, {}, options); },
                               "GRFS: пропущено превышение лимита кэша");
}

void check_output() {
    const grfs::Simulator simulator({32, 32}, {}, {{2.001, 2., 0.}});
    grfs::Workspace work;
    // Начинаем с запаса, чтобы обнаружить даже замену буфера в первом вызове.
    std::vector<double> field(1100, std::numeric_limits<double>::quiet_NaN());
    const auto* data = field.data();
    const auto capacity = field.capacity();
    const auto check_storage = [&](std::size_t size) {
        check(field.size() == size && field.data() == data && field.capacity() == capacity,
              "GRFS: нарушен размер поля или заменён выходной буфер");
    };
    for (std::uint64_t seed = 1; seed <= 100; ++seed) {
        simulator.generate(seed, field, work);
        check_storage(32 * 32);
        check(field == sample(simulator, seed), "GRFS: состояние буфера изменило реализацию");
        const double dx = 2.001 - 2.;
        const double error = std::abs((1. - dx) * field.at(66) + dx * field.at(67));
        check(error < 1.e-12, "GRFS: невязка вблизи узла");
    }
    const grfs::Simulator unconditional({8, 8}, {});
    unconditional.generate(1, field);
    check_storage(8 * 8);
    check(field == sample(unconditional, 1), "GRFS: неверное безусловное поле после уменьшения сетки");

    grfs::Options options;
    options.distribution = grfs::Distribution::empirical;
    const grfs::Simulator bounded({4, 1}, {}, {{.5, 0., 1.}, {2.5, 0., 3.}}, {}, options);
    bounded.generate(13, field, work);
    check_storage(4);
    check(field == sample(bounded, 13) && std::abs(field[0] + field[1] - 2.) < 1.e-12 &&
              std::abs(field[2] + field[3] - 6.) < 1.e-12,
          "GRFS: привязка с ограничениями");
    for (double value : field) {
        check(value >= 1. && value <= 3., "GRFS: выход за границы распределения");
    }
    const grfs::Simulator constant({2, 1}, {}, {{0., 0., 7.}}, {2., 3.}, options);
    constant.generate(12, field, work);
    check_storage(2);
    check(field == std::vector<double>({7., 8.}), "GRFS: вырожденное распределение с трендом");
    simulator.generate(1, field, work);
    check_storage(32 * 32);
    check(field == sample(simulator, 1), "GRFS: неверное поле после увеличения сетки");
}

void check_aliasing() {
    std::vector<double> trend{2., 3., 4., 5.};
    const grfs::Simulator borrowed({2, 2}, {}, {}, trend);
    const grfs::Simulator owned({2, 2}, {}, {}, std::vector<double>(trend));
    grfs::Workspace work;
    std::vector<double> field;
    rejects<std::invalid_argument>([&] { borrowed.generate(3, trend); },
                                   "GRFS: принята запись поверх тренда");
    rejects<std::invalid_argument>([&] { borrowed.generate(3, trend, work); },
                                   "GRFS: принята запись поверх тренда с Workspace");
    for (auto* buffer : {&work.rows, &work.projection_nodes, &work.residuals, &work.local.alpha,
                         &work.local.pair_covariance, &work.local.next_pairs}) {
        rejects<std::invalid_argument>([&] { borrowed.generate(3, *buffer, work); },
                                       "GRFS: принята запись поверх рабочего буфера");
        *buffer = trend;
        const grfs::Simulator overlapping({2, 2}, {}, {}, *buffer);
        rejects<std::invalid_argument>([&] { overlapping.generate(3, field, work); },
                                       "GRFS: рабочий буфер совпал с трендом");
        check(*buffer == trend, "GRFS: рабочий буфер изменил тренд до отказа");
    }
    borrowed.generate(3, field, work);
    check(field == sample(owned, 3), "GRFS: повреждён тренд или временный вектор не сохранён");
    // Уничтожаем исходный план и перемещённый вектор до генерации по копии.
    const auto copy = [&] {
        auto source = trend;
        const grfs::Simulator original({2, 2}, {}, {}, std::move(source));
        return grfs::Simulator(original);
    }();
    check(field == sample(copy, 3), "GRFS: копия плана потеряла перемещённый тренд");
    trend.pop_back();
    rejects<std::invalid_argument>([&] { borrowed.generate(3, field, work); },
                                   "GRFS: пропущено изменение размера заимствованного тренда");
}

void check_progress() {
    struct Cancelled {};
    const grfs::Grid grid{16, 16};
    const std::vector<grfs::Point> points{{1., 1., 1.}, {4., 3., 2.}, {7., 6., 3.}};
    for (int mode = 0; mode < 3; ++mode) {
        grfs::Options options;
        options.search_mode = mode == 0 ? grfs::SearchMode::global : grfs::SearchMode::local;
        options.max_neighbors = 2;
        options.cache_local_weights = mode == 2;
        const auto expected = sample(grfs::Simulator(grid, {}, points, {}, options), 42);
        int preparation = -1, generation = -1;
        const auto advance = [](int& last, int percent) {
            check((last < 0 ? percent == 0 : percent > last) && percent <= 100,
                  "GRFS: нарушен порядок прогресса");
            last = percent;
        };

        bool cancel = true;
        options.progress = [&](int percent) {
            advance(preparation, percent);
            if (cancel && percent > (options.cache_local_weights ? 65 : 15) && percent < 100) {
                throw Cancelled{};
            }
        };
        rejects<Cancelled>([&] { (void)grfs::Simulator(grid, {}, points, {}, options); },
                           "GRFS: пропущена отмена подготовки");
        preparation = -1;
        cancel = false;
        const grfs::Simulator plan(grid, {}, points, {}, options);
        check(preparation == 100, "GRFS: подготовка не завершена");

        grfs::Workspace work;
        std::vector<double> field;
        cancel = true;
        work.progress = [&](int percent) {
            advance(generation, percent);
            if (cancel && percent > 40 && percent < 85) {
                throw Cancelled{};
            }
        };
        auto concurrent = std::async(std::launch::async, [&] { return sample(plan, 42); });
        rejects<Cancelled>([&] { plan.generate(42, field, work); }, "GRFS: пропущена отмена генерации");
        cancel = false;
        generation = -1;
        plan.generate(42, field, work);
        check(generation == 100 && field == expected && concurrent.get() == expected,
              "GRFS: отмена повлияла на повторную или параллельную генерацию");
    }
}

void check_validation() {
    const grfs::Grid grid{8, 8};
    grfs::Options options;
    options.distribution = grfs::Distribution::empirical;
    rejects<std::invalid_argument>(
        [&] { (void)grfs::Simulator({2, 1}, {}, {{.5, 0., 1.}}, {1.e16, 1.e16}, options); },
        "GRFS: принята межузловая отметка, потерянная при вычитании тренда");
    options.distribution = grfs::Distribution::normal;
    options.mean = 1.e308;
    options.standard_deviation = 0.;
    rejects<std::invalid_argument>([&] { (void)grfs::Simulator({1, 1}, {}, {}, {1.e308}, options); },
                                   "GRFS: принято несовместимое с трендом постоянное смещение");
    options = {};
    options.minimum_relative = true;
    rejects<std::invalid_argument>([&] { (void)grfs::Simulator(grid, {}, {}, {}, options); },
                                   "GRFS: относительный минимум без границы");
    const std::vector<grfs::Point> points{{1., 1., 0.}, {3., 2., 1.}};
    options = {};
    options.mean = 10.;
    options.kriging = grfs::Kriging::ordinary;
    options.approximate_search = true;
    options.standard_deviation = 2.;
    const auto global = sample(grfs::Simulator(grid, {}, points, {}, options), 42);
    grfs::Options baseline;
    baseline.kriging = grfs::Kriging::ordinary;
    check(global == sample(grfs::Simulator(grid, {}, points, {}, baseline), 42),
          "GRFS: неиспользуемые параметры изменили поле");
    options.search_mode = grfs::SearchMode::local;
    options.max_neighbors = 1;
    const auto local = sample(grfs::Simulator(grid, {}, points, {}, options), 42);
    check(local != global && local.at(9) == 0. && local.at(19) == 1.,
          "GRFS: неверное локальное поле с приближённым поиском");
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
        check_cache_limit();
        check_fft_fallback();
        check_output();
        check_aliasing();
        check_progress();
        check_validation();
        std::cout << "GRFS OK\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
