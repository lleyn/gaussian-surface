#pragma once

// GRFS на прямоугольной сетке. C++17, Eigen и PocketFFT.
// Однократная подготовка, затем независимые реализации по seed.
#include "neighbor_search.h"
#include "surface_statistics.h"

#include <complex>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace surface_grfs {
inline namespace compact {

using DefaultSearch = neighbor_search::KdTree<2>;

// Сетка и параметры. Индекс узла y * nx + x. Координаты отсчитываются
// от узла (x0, y0) на восток и север. Шаг, дальности и координаты в одних единицах.
struct Grid {
    std::size_t nx = 0;
    std::size_t ny = 0;
    double x0 = 0.;
    double y0 = 0.;
    double dx = 1.;
    double dy = 1.;
};

// Допуск учитывает округление x0 + i * шаг, но остаётся малой долей шага.
double snap_to_edge(double x, double first, double last, double step) noexcept;

struct Point {
    double x = 0.;
    double y = 0.;
    double value = 0.;
};

enum class Kernel { spherical, exponential, gaussian, matern32 };

// partial_sill — вклад структуры в дисперсию. На дальности range сферическая
// корреляция обнуляется, у остальных ядер остаётся 5 % от исходной.
struct Structure {
    Kernel kernel = Kernel::spherical;
    double partial_sill = 1.;
    double major_range = 1.;
    double minor_range = 1.;
    double azimuth_deg = 0; // От севера (+Y) к востоку (+X), в градусах.
};

// Полная дисперсия sill = nugget + сумма partial_sill. nugget — независимый
// вклад в узлах, известные значения контрольных точек остаются точными.
struct Covariance {
    double nugget = 0.;
    std::vector<Structure> structures{Structure{}};
};

enum class Kriging { simple, ordinary };

enum class SearchMode { global, local };

using gaussian_surface::marginal::Distribution;
using gaussian_surface::marginal::Statistics;

// Порядок членов сохраняет совместимость с агрегатной инициализацией.
// Настройки используются в следующих группах.
// • Среднее и распределение. В gaussian дисперсию задаёт sill. Без тренда
//   mean — средняя отметка (по умолчанию среднее наблюдений, без них 0).
//   Для обычного кригинга с наблюдениями среднее оценивается по данным.
//   Тренд в gaussian заменяет mean. В normal и empirical с трендом моделируем
//   отклонения от него, границы и статистика также относятся к отклонениям.
// • Расширение FFT и ресурсы. fft_threads — верхняя граница потоков,
//   max_embedding_nodes — число узлов FFT, max_control_points — уникальных точек.
// • Кригинг и поиск. global учитывает все наблюдения. При max_neighbors
//   меньше числа наблюдений local приближает глобальный кригинг. Кэш сохраняет
//   те же локальные веса.
struct Options {
    std::optional<double> mean;
    std::size_t fft_threads = 1;
    std::size_t max_embedding_nodes = 16 * 1024 * 1024;
    std::size_t max_control_points = 2048;
    Kriging kriging = Kriging::simple;
    SearchMode search_mode = SearchMode::global;
    std::size_t max_neighbors = 12;
    bool approximate_search = false; // Только локальный поиск. По умолчанию поиск точный.
    // 1 даёт полный отступ. При 0 задаётся периодическое поле, при 0 < factor < 1
    // возможно наложение краёв. Фактический риск зависит от округления размеров FFT.
    double simulation_extent_factor = 1.;

    // normal использует mean и standard_deviation (единицы свойства) или
    // оценивает их по наблюдениям при estimate_normal. Относительные границы
    // расширяют диапазон выборки на заданный процент, абсолютные — в единицах свойства.
    Distribution distribution = Distribution::gaussian;
    double standard_deviation = 1.;
    bool estimate_normal = false;
    std::optional<double> minimum;
    std::optional<double> maximum;
    bool minimum_relative = false;
    bool maximum_relative = false;
    bool optimize_fft_size = false;   // Разрешить длины из множителей 2, 3 и 5.
    bool cache_local_weights = false; // Запомнить соседей и веса для серии реализаций.
    // Номер структуры для поиска в осях анизотропии. Без номера используем обычные XY.
    std::optional<std::size_t> search_structure;
    std::size_t max_cache_bytes = 512 * 1024 * 1024; // Только веса и индексы, без буферов FFT.
    // Подготовка плана, 0..100. Обработчик не сохраняется в симуляторе.
    std::function<void(int)> progress{};
};

namespace detail {

// Данные одного обхода. Храним только буферы, результаты зависят от сетки
// и последовательности наблюдений и пересчитываются при смене симулятора.
struct LocalBuffers {
    neighbor_search::Candidates found;
    std::vector<std::size_t> selected_ids;
    std::vector<std::size_t> factored_ids;
    std::vector<std::size_t> old_index;
    std::vector<double> pair_covariance;
    std::vector<double> next_pairs;
    std::vector<double> alpha;
};

} // namespace detail

// Буферы можно повторно использовать в одном потоке. Каждый параллельный вызов требует свой набор.
struct Workspace {
    std::vector<std::complex<double>> frequencies;
    std::vector<double> rows;
    std::vector<double> residuals{};
    detail::LocalBuffers local{};
    std::vector<double> projection_nodes{};
    // Только текущая реализация, 0..100. Исключение из обработчика прерывает расчёт.
    std::function<void(int)> progress{};
    bool owns(const std::vector<double>& field) const noexcept;
};

// Оценка распределения по уникальным наблюдениям или остаткам от тренда.
// Неверные данные вызывают invalid_argument, превышение лимитов — length_error.
Statistics estimate_statistics(const Grid& grid, const std::vector<Point>& points,
                               const std::vector<double>& trend = {}, const Options& options = {});

namespace detail {

using SearchFactory = gaussian_surface::detail::ExternalSearch<2>::Factory;
class PreparedData;

class SimulatorBase {
    std::shared_ptr<const PreparedData> prepared_;

protected:
    SimulatorBase(Grid grid, const Covariance& covariance, const std::vector<Point>& points,
                  const Options& options, SearchFactory factory, const std::vector<double>* borrowed,
                  std::vector<double>&& owned = {});

public:
    void generate(std::uint64_t seed, std::vector<double>& field, Workspace& work) const;
    void generate(std::uint64_t seed, std::vector<double>& field) const;
};

} // namespace detail

// Копии симулятора используют один план. Для параллельных вызовов
// нужны отдельные выходные векторы и рабочие буферы.
template <class Search = DefaultSearch> class BasicSimulator : private detail::SimulatorBase {
    static constexpr auto factory = gaussian_surface::detail::search_factory<2, Search>();

public:
    using detail::SimulatorBase::generate;

    // Временный или перемещённый тренд принадлежит плану.
    BasicSimulator(Grid grid, const Covariance& covariance, const std::vector<Point>& points = {},
                   std::vector<double>&& trend = {}, const Options& options = {})
        : SimulatorBase(grid, covariance, points, options, factory, nullptr, std::move(trend)) {}

    // Переданный по ссылке тренд должен оставаться неизменным и жить дольше всех копий плана.
    BasicSimulator(Grid grid, const Covariance& covariance, const std::vector<Point>& points,
                   std::reference_wrapper<const std::vector<double>> trend, const Options& options = {})
        : SimulatorBase(grid, covariance, points, options, factory, &trend.get()) {}
};

using Simulator = BasicSimulator<>;

} // namespace compact
} // namespace surface_grfs
