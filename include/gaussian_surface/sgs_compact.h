#pragma once

// Последовательное гауссово моделирование на сетке и на поверхности.
#include "neighbor_search.h"
#include "surface_statistics.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

namespace sgs {
inline namespace compact {

using DefaultSearch = neighbor_search::KdTree<3>;

// Сетка. В плоском массиве сначала меняется X, затем Y, затем Z.
struct Vec3 {
    double x = 0;
    double y = 0;
    double z = 0;
};

struct Grid {
    std::size_t nx = 1;
    std::size_t ny = 1;
    std::size_t nz = 1;
    Vec3 origin{}; // Центр (0,0,0). X на восток, Y на север, Z вверх.
    Vec3 spacing{1, 1, 1};
    std::size_t size() const;
    void validate() const;
    std::size_t index(std::size_t i, std::size_t j, std::size_t k) const;
    std::size_t cell_at(Vec3 point) const;

private:
    // На середине между узлами выбираем узел с большим индексом.
    static std::size_t cell(double x, double first, double step, std::size_t count);
    std::size_t linear_index(std::size_t i, std::size_t j, std::size_t k) const noexcept;
};

// Эллипсоиды ковариации и поиска задаются независимо.
struct Ellipsoid {
    Vec3 ranges{1, 1, 1};   // Полуоси в единицах сетки. Для ядра — дальности до 5 % связи, у сферы до нуля.
    double azimuth_deg = 0; // От севера (+Y) к востоку (+X), в градусах.
    double dip_deg = 0;     // Положительный наклон первой оси вниз, в градусах.
    double roll_deg = 0;    // Поворот вокруг первой оси по правилу правой руки, в градусах.
};

enum class Kernel { spherical, exponential, gaussian };

struct Structure {
    Kernel kernel = Kernel::spherical;
    double partial_sill = 1; // Вклад структуры в дисперсию, в квадрате единиц свойства.
    Ellipsoid geometry{};
};

struct Covariance {
    double nugget = 0; // Независимая дисперсия ячейки. Заданные значения остаются точными.
    std::vector<Structure> structures{Structure{}};

    // Полная дисперсия C(0) = nugget + сумма partial_sill. Для преобразований нормируем её к 1.
    double sill() const;
    double value(Vec3 lag) const;
};

using gaussian_surface::marginal::Distribution;
using gaussian_surface::marginal::Statistics;

enum class Kriging { simple, ordinary };

struct Options {
    std::uint64_t seed = 0; // Определяет порядок обхода и случайные отклонения.
    Kriging kriging = Kriging::simple;
    double mean = 0; // Априорное среднее, в режиме normal — среднее до усечения.

    // Конечная окрестность ограничивает обусловливание. Порядок при равенстве — по индексу.
    Ellipsoid search{{8, 8, 8}, 0, 0, 0};
    std::size_t max_neighbors = 16;

    // На поверхности выбираем распределение отклонений от базы.
    Distribution distribution = Distribution::gaussian;
    double standard_deviation = 1.; // Для normal в единицах свойства до усечения.
    bool estimate_normal = false;
    std::optional<double> minimum;
    std::optional<double> maximum;
    // Относительные границы задают процент расширения диапазона выборки.
    bool minimum_relative = false;
    bool maximum_relative = false;

    // Связь со второй картой в тех же узлах. Статистика карты общая для активных ячеек.
    bool colocated_cokriging = false;
    double correlation_coefficient = 0.8;
    bool estimate_correlation = false;

    // Готово и всего свободных ячеек. Для пустого пути один шаг завершения.
    // Обработчик вызывается синхронно. Для отмены достаточно выбросить исключение.
    std::function<void(std::size_t, std::size_t)> progress{};
};

// Номер ячейки в плоском массиве и точное значение в ней.
struct CellData {
    std::size_t cell = 0;
    double value = 0.;
};

// Сетка поверхности по координатам первого узла и шагам.
struct SurfaceGrid {
    std::size_t nx = 0;
    std::size_t ny = 0;
    double x0 = 0.;
    double y0 = 0.;
    double dx = 1.;
    double dy = 1.;
};

// Сетка по внешним границам ячеек. Узлы моделирования находятся в их центрах.
struct SurfaceCellGrid {
    std::size_t nx = 0;
    std::size_t ny = 0;
    double minx = 0.;
    double maxx = 0.;
    double miny = 0.;
    double maxy = 0.;
};

struct SurfacePoint {
    double x = 0.;
    double y = 0.;
    double value = 0.;
    double weight = 1; // Вес при усреднении в ячейке.
};

// Взвешенная таблица перехода к нормальному распределению.
class NormalScores {
    std::vector<double> values_;
    std::vector<double> scores_;
    NormalScores() = default;

public:
    static NormalScores fit(const std::vector<double>& values, const std::vector<double>& weights = {});
    double forward(double value) const;
    double inverse(double score) const;
    bool contains(double value) const noexcept;

private:
    // Суммируем с обоих концов в long double, чтобы сохранить малые массы редких значений.
    void calculate_scores(const std::vector<long double>& mass);

    // При очень большом размахе сначала уменьшаем все значения вдвое.
    static double fraction(double x, double a, double b);
    static double interpolate(double x, const std::vector<double>& from, const std::vector<double>& to,
                              bool match_samples = false);
};

// Именованные входы владеют массивами. Вызов принимает их по ссылке, повторного копирования нет.
// Готовые массивы можно передать позиционным перегрузкам по const&
// или переместить в именованный вход, например input.base = std::move(base).
struct SimulationInput {
    Grid grid;
    Covariance covariance;
    Options options;
    std::vector<CellData> hard;
    std::vector<int> regions;
    std::optional<NormalScores> transform;
    std::vector<double> secondary;
};

struct SurfaceInput {
    SurfaceGrid grid;
    std::vector<double> base;
    Covariance covariance;
    Options options;
    std::vector<CellData> hard;
    std::vector<int> regions;
    std::vector<double> secondary;
};

struct SurfaceCellsInput {
    SurfaceCellGrid grid;
    std::vector<double> base;
    std::vector<SurfacePoint> points;
    Covariance covariance;
    Options options;
    std::vector<int> regions;
    std::vector<double> secondary;
};

namespace detail {
using SearchFactory = gaussian_surface::detail::ExternalSearch<3>::Factory;
void simulate_grid(const Grid& grid, const Covariance& covariance, std::vector<double>& out,
                   const Options& options, const std::vector<CellData>& hard, const std::vector<int>& regions,
                   const NormalScores* transform, const std::vector<double>* base,
                   const std::vector<double>& secondary, SearchFactory factory);
} // namespace detail

// Для ансамбля можно один раз распределить точки по ячейкам и затем передавать
// полученную сетку центров и контрольные значения hard в simulate_surface.
SurfaceGrid prepare_surface_cells(const SurfaceCellGrid& grid, const std::vector<SurfacePoint>& points,
                                  std::vector<CellData>& hard);

// Последовательное условное моделирование. Каждый вызов имеет свой путь, генератор и буферы.
// При одинаковых данных и seed результат повторяется в той же сборке и окружении.
// Отрицательный ID оставляет NaN. Соседи принадлежат только своему региону.
// При ограничении окрестности SGS приближает полное обусловливание. Сам поиск точный.
// Выходной массив out используется как рабочее поле и не должен совпадать с base или secondary.
// При исключении он может быть частично заполнен. Параллельным вызовам нужны отдельные out.
template <class Search = DefaultSearch>
inline void simulate(const Grid& grid, const Covariance& covariance, std::vector<double>& out,
                     const Options& options = {}, const std::vector<CellData>& hard = {},
                     const std::vector<int>& regions = {}, const NormalScores* transform = nullptr,
                     const std::vector<double>& secondary = {}) {
    detail::simulate_grid(grid, covariance, out, options, hard, regions, transform, nullptr, secondary,
                          gaussian_surface::detail::search_factory<3, Search>());
}

// Поверхность по узлам. Моделируются отклонения от базы, результат содержит полные отметки.
template <class Search = DefaultSearch>
inline void simulate_surface(const SurfaceGrid& grid, const std::vector<double>& base,
                             const Covariance& covariance, std::vector<double>& out,
                             const Options& options = {}, const std::vector<CellData>& hard = {},
                             const std::vector<int>& regions = {},
                             const std::vector<double>& secondary = {}) {
    const Grid layer{grid.nx, grid.ny, 1, {grid.x0, grid.y0, 0}, {grid.dx, grid.dy, 1}};
    detail::simulate_grid(layer, covariance, out, options, hard, regions, nullptr, &base, secondary,
                          gaussian_surface::detail::search_factory<3, Search>());
}

// Статистика отклонений контрольных значений от базы без запуска моделирования.
Statistics estimate_statistics(const SurfaceCellGrid& grid, const std::vector<double>& base,
                               const std::vector<SurfacePoint>& points, const std::vector<int>& regions = {});

// Поверхность по ячейкам. Точки задаются как (x, y, value, weight).
// Результат идёт по строкам слева направо, снизу вверх. Номер ячейки равен iy * nx + ix.
template <class Search = DefaultSearch>
inline void simulate_surface_cells(const SurfaceCellGrid& grid, const std::vector<double>& base,
                                   const std::vector<SurfacePoint>& points, const Covariance& covariance,
                                   std::vector<double>& out, const Options& options = {},
                                   const std::vector<int>& regions = {},
                                   const std::vector<double>& secondary = {}) {
    std::vector<CellData> hard;
    const auto layer = prepare_surface_cells(grid, points, hard);
    simulate_surface<Search>(layer, base, covariance, out, options, hard, regions, secondary);
}

// Именованные варианты не требуют пустых позиционных аргументов.
template <class Search = DefaultSearch>
inline void simulate(const SimulationInput& input, std::vector<double>& out) {
    simulate<Search>(input.grid, input.covariance, out, input.options, input.hard, input.regions,
                     input.transform ? &*input.transform : nullptr, input.secondary);
}

template <class Search = DefaultSearch>
inline void simulate_surface(const SurfaceInput& input, std::vector<double>& out) {
    simulate_surface<Search>(input.grid, input.base, input.covariance, out, input.options, input.hard,
                             input.regions, input.secondary);
}

template <class Search = DefaultSearch>
inline void simulate_surface_cells(const SurfaceCellsInput& input, std::vector<double>& out) {
    simulate_surface_cells<Search>(input.grid, input.base, input.points, input.covariance, out, input.options,
                                   input.regions, input.secondary);
}

} // namespace compact
} // namespace sgs
