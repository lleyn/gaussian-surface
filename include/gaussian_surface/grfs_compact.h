#pragma once

// GRFS на прямоугольной сетке. C++17, Eigen и PocketFFT.
// Однократная подготовка, затем независимые реализации по seed.
#include <Eigen/Cholesky>
#include <Eigen/SparseCholesky>
#include <pocketfft.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "neighbor_search.h"
#include "surface_statistics.h"

namespace surface_grfs {

using DefaultSearch = neighbor_search::KdTree<2>;

// 1. Сетка и параметры. Индекс узла y * nx + x. Координаты отсчитываются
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
[[nodiscard]] inline double snap_to_edge(double x, double first, double last, double step) noexcept {
    const double tolerance = gaussian_surface::precision::coordinate_tolerance(first, last, step);
    if (std::abs(x - first) <= tolerance) {
        return first;
    }
    if (std::abs(x - last) <= tolerance) {
        return last;
    }
    return x;
}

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
//   те же локальные веса. Признаки фактического режима доступны в diagnostics().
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
};

enum class Correction { none, direct, fft, local, cached };

// Оценка основных массивов в байтах. Пик подготовки включает сохраняемые
// данные, generation_bytes добавляется один раз на каждый одновременный вызов.
// Не учитываются аллокатор, планы библиотек, таблицы поиска и разреженные
// проекции совместных ограничений. Это ориентир, а не предел RSS.
struct MemoryEstimate {
    std::size_t embedding_nx = 0;
    std::size_t embedding_ny = 0;
    std::size_t cache_bytes = 0;
    std::size_t prepared_bytes = 0;
    std::size_t preparation_peak_bytes = 0;
    std::size_t generation_bytes = 0;
};

// Отдельные данные реализации. Измеряем в физических единицах невязку
// Hx − z и максимальное изменение опорного узла при финальной привязке
// после кригинга и обратного преобразования. Считаем проходы уточнения
// по группам и шаги активных ограничений, исключая точное присваивание узлов.
struct GenerationDiagnostics {
    double max_binding_error = 0.;
    double max_binding_correction = 0.;
    std::size_t refinement_steps = 0;
};

struct Diagnostics {
    Correction correction = Correction::none;
    std::size_t neighbors = 0;
    std::size_t cache_bytes = 0;
    std::size_t largest_group = 0;
    double clipped_fraction = 0.; // Доля модуля спектра, удалённая при обнулении отрицательных частот.
    bool fft_fallback = false;
    // Отступ итоговой FFT-сетки меньше требуемого по модели хотя бы по одной оси.
    // Не зависит от clipped_fraction. Нулевое обрезание спектра не исключает наложение.
    bool periodic_aliasing_possible = false;
    bool periodic = false;
    bool approximate_search = false;
    bool local_approximation = false;
    bool ignored_local_options = false;
    bool ignored_distribution_options = false;
    bool ignored_mean = false;
    MemoryEstimate memory{};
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
    Eigen::VectorXd alpha;
};

} // namespace detail

// Буферы можно повторно использовать в одном потоке. Каждый параллельный вызов требует свой набор.
struct Workspace {
    std::vector<std::complex<double>> frequencies;
    std::vector<double> rows;
    Eigen::VectorXd residuals{};
    detail::LocalBuffers local{};
    std::vector<double> projection_nodes{};
    std::vector<double> support_before{};
};

struct PreparationInfo {
    std::size_t embedding_nx = 0;
    std::size_t embedding_ny = 0;
    std::size_t control_points = 0;
    bool compact_correction = false;
};

namespace detail {

// Индексы идут с нуля, поэтому 16 бит хватает на 65 536 точек.
constexpr bool can_use_short_ids(std::size_t count) noexcept {
    constexpr auto max_id = (std::numeric_limits<std::uint16_t>::max)();
    return count == 0 || count - 1 <= max_id;
}

} // namespace detail

// Для оценки до создания симулятора укажите число уникальных контрольных точек.
[[nodiscard]] inline std::size_t cache_size_bytes(const Grid& g, std::size_t points, const Options& opt) {
    if (!opt.cache_local_weights || opt.search_mode != SearchMode::local || opt.max_neighbors >= points) {
        return 0;
    }
    const auto id_bytes = detail::can_use_short_ids(points) ? sizeof(std::uint16_t) : sizeof(std::size_t);
    std::size_t bytes = sizeof(double) + id_bytes;
    for (auto factor : {g.nx, g.ny, opt.max_neighbors}) {
        if (factor && bytes > (std::numeric_limits<std::size_t>::max)() / factor) {
            throw std::length_error("GRFS: Переполнение при расчёте размера кэша кригинга");
        }
        bytes *= factor;
    }
    return bytes;
}

namespace detail {

namespace constants = gaussian_surface::constants;
namespace precision = gaussian_surface::precision;
using gaussian_surface::marginal::require;
using gaussian_surface::marginal::ScoreTransform;
using Values = std::vector<double>;
using Indices = std::vector<std::size_t>;
using Vector = Eigen::VectorXd;
using Raster = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

inline Eigen::Index eigen_size(std::size_t count) {
    if (count > static_cast<std::size_t>((std::numeric_limits<Eigen::Index>::max)())) {
        throw std::length_error("GRFS: Размер массива превышает диапазон индексов Eigen");
    }
    return static_cast<Eigen::Index>(count);
}

// Представления буферов без копирования. В строке поверхности быстрее меняется X.
inline Eigen::Map<Vector> as_vector(Values& data) {
    return {data.data(), eigen_size(data.size())};
}
inline Eigen::Map<const Vector> as_vector(const Values& data) {
    return {data.data(), eigen_size(data.size())};
}

inline Eigen::Map<Raster> as_grid(Values& data, std::size_t nx, std::size_t ny) {
    eigen_size(data.size());
    return {data.data(), eigen_size(ny), eigen_size(nx)};
}

// 2. Одинаковые требования к входным данным для статистики и моделирования.
inline Grid validate_grid(Grid grid, const Options& options, const Values& trend) {
    require(options.fft_threads > 0 && options.max_embedding_nodes > 0,
            "GRFS: Число потоков БПФ и лимит узлов расширенной сетки должны быть положительными");
    gaussian_surface::marginal::validate(options);
    require(!options.minimum_relative || options.minimum,
            "GRFS: Для minimum_relative требуется граница minimum");
    require(!options.maximum_relative || options.maximum,
            "GRFS: Для maximum_relative требуется граница maximum");
    require(!options.mean || std::isfinite(*options.mean), "GRFS: Неверно задано среднее значение");
    require(options.kriging == Kriging::simple || options.kriging == Kriging::ordinary,
            "GRFS: Неверно задан тип кригинга");
    require(options.search_mode == SearchMode::global || options.search_mode == SearchMode::local,
            "GRFS: Неверно задан режим поиска");
    require(options.max_neighbors > 0,
            "GRFS: Максимальное число соседей (max_neighbors) должно быть положительным");
    require(std::isfinite(options.simulation_extent_factor) && options.simulation_extent_factor >= 0,
            "GRFS: Коэффициент расширения сетки (simulation_extent_factor) должен быть конечным и "
            "неотрицательным");
    constexpr auto axis_limit = static_cast<std::size_t>((std::numeric_limits<std::ptrdiff_t>::max)()) / 4;
    if (grid.nx >= axis_limit || grid.ny >= axis_limit) {
        throw std::length_error("GRFS: Размер оси превышает диапазон индексов FFT");
    }
    gaussian_surface::detail::validate_axis(grid.nx, grid.x0, grid.dx, "GRFS");
    gaussian_surface::detail::validate_axis(grid.ny, grid.y0, grid.dy, "GRFS");
    if (grid.nx > options.max_embedding_nodes / grid.ny) {
        throw std::length_error("GRFS: Число узлов исходной сетки превышает лимит для расширенной сетки");
    }
    eigen_size(grid.nx * grid.ny);
    require(trend.empty() || trend.size() == grid.nx * grid.ny,
            "GRFS: Размер массива тренда не совпадает с размером сетки");
    for (double z : trend) {
        require(std::isfinite(z), "GRFS: Значение тренда должно быть конечным числом");
    }
    return grid;
}

// 3. Ковариация. Угол и дальности задают направление и масштаб связи между узлами.
class Anisotropy {
    Eigen::Matrix2d axes_;
    Eigen::Vector2d ranges_;

public:
    explicit Anisotropy(const Structure& s) : ranges_(s.major_range, s.minor_range) {
        const auto [sine, cosine] = gaussian_surface::detail::sincos_degrees(s.azimuth_deg);
        axes_ << sine, cosine, cosine, -sine;
    }

    Eigen::Vector2d normalized(double x, double y) const {
        // Делим после поворота. Обратная величина малой дальности может переполниться.
        const Eigen::Vector2d lag(x, y);
        if (lag.cwiseAbs().maxCoeff() > (std::numeric_limits<double>::max)() / 2.) {
            Eigen::Vector2d result;
            for (Eigen::Index i = 0; i < result.size(); ++i) {
                result[i] =
                    gaussian_surface::detail::normalized_sum(ranges_[i], axes_(i, 0) * x, axes_(i, 1) * y);
            }
            return result;
        }
        return (axes_ * lag).cwiseQuotient(ranges_);
    }

    double extent(int axis) const {
        return std::hypot(axes_(0, axis) * ranges_[0], axes_(1, axis) * ranges_[1]);
    }
};

class Model {
    struct Term {
        Anisotropy metric;
        Kernel kernel;
        double fraction;
        explicit Term(const Structure& s) : metric(s), kernel(s.kernel), fraction(s.partial_sill) {}
    };

private:
    double dx_;
    double dy_;
    std::vector<Term> terms_;

    static std::size_t support_steps(double extent, double spacing) {
        const double steps = std::ceil(extent / spacing);
        constexpr auto cap = (std::numeric_limits<std::ptrdiff_t>::max)() / 4;
        if (!(steps < static_cast<double>(cap))) {
            return static_cast<std::size_t>(cap);
        }
        return static_cast<std::size_t>(steps);
    }

public:
    double sill;
    std::size_t radius_x = 0;
    std::size_t radius_y = 0;
    bool compact = true;

    Model(const Grid& grid, const Covariance& covariance)
        : dx_(grid.dx), dy_(grid.dy), sill(covariance.nugget) {
        require(std::isfinite(sill) && sill >= 0, "GRFS: Неверно задан эффект самородка");
        for (const auto& s : covariance.structures) {
            require(std::isfinite(s.partial_sill) && s.partial_sill >= 0 && std::isfinite(s.major_range) &&
                        s.major_range > 0 && std::isfinite(s.minor_range) && s.minor_range > 0 &&
                        std::isfinite(s.azimuth_deg),
                    "GRFS: Неверно заданы параметры структуры ковариации");
            require(s.kernel == Kernel::spherical || s.kernel == Kernel::exponential ||
                        s.kernel == Kernel::gaussian || s.kernel == Kernel::matern32,
                    "GRFS: Неизвестный тип ядра ковариации");
            if (s.partial_sill == 0) {
                continue;
            }
            const auto& term = terms_.emplace_back(s);
            sill += s.partial_sill;
            radius_x = (std::max)(radius_x, support_steps(term.metric.extent(0), dx_));
            radius_y = (std::max)(radius_y, support_steps(term.metric.extent(1), dy_));
            if (s.kernel != Kernel::spherical) {
                compact = false;
            }
        }
        require(std::isfinite(sill) && sill > 0,
                "GRFS: Суммарная дисперсия должна быть конечной и положительной");
        for (auto& t : terms_) {
            t.fraction /= sill;
        }
    }

    double correlation(std::ptrdiff_t hx, std::ptrdiff_t hy) const {
        if (hx == 0 && hy == 0) {
            return 1.;
        }
        const double x = static_cast<double>(hx) * dx_;
        const double y = static_cast<double>(hy) * dy_;
        if (!std::isfinite(x) || !std::isfinite(y)) {
            throw std::overflow_error("GRFS: Переполнение при расчёте смещения на расширенной сетке");
        }
        double result = 0.;
        for (const auto& t : terms_) {
            const double r2 = t.metric.normalized(x, y).squaredNorm();
            if (std::isnan(r2)) {
                throw std::overflow_error("GRFS: Переполнение при повороте вектора смещения");
            }
            result += t.fraction * kernel_value(t.kernel, r2);
        }
        return result;
    }

private:
    static double kernel_value(Kernel kernel, double r2) {
        if (kernel != Kernel::matern32) {
            return gaussian_surface::detail::structured_correlation(kernel, r2);
        }
        const double v = constants::matern32_range_factor * std::sqrt(r2);
        return std::isfinite(v) ? (1. + v) * std::exp(-v) : 0.;
    }
};

// 4. Контрольная точка опирается на один, два или четыре узла.
struct SupportNode {
    std::size_t x;
    std::size_t y;
    std::size_t index;
    double weight;
};

struct Constraint {
    double target;
    double x;
    double y;
    std::array<SupportNode, 4> nodes{};
    std::size_t count = 0;
    const SupportNode* begin() const noexcept { return nodes.data(); }
    const SupportNode* end() const noexcept { return begin() + count; }

    template <class Field> double evaluate(const Field& field) const {
        double z = 0.;
        for (const auto& node : *this) {
            z += node.weight * field.data()[node.index];
        }
        return z;
    }

    // При взаимном погашении слагаемых учитываем их масштаб, даже если цель близка к нулю.
    double interpolation_scale(const Values& field, double expected) const {
        double scale = std::abs(expected);
        for (const auto& node : *this) {
            scale = (std::max)(scale, std::abs(node.weight * field[node.index]));
        }
        return scale;
    }

    // Одинаковый запас на округление при проверке блока и всей поверхности.
    double tolerance(const Values& field, double expected, double resolution = 0.) const {
        constexpr double interpolation_roundoff = 64. * std::numeric_limits<double>::epsilon();
        return precision::tolerance(interpolation_scale(field, expected), interpolation_roundoff * resolution,
                                    interpolation_roundoff);
    }

    double residual(const Values& trend, double mean = 0.) const {
        return target - (trend.empty() ? mean : evaluate(trend));
    }
};
using Observations = std::vector<Constraint>;

// H — оператор наблюдений. В каждой строке до четырёх весов.
// Представление живёт только во время расчёта, строки принадлежат модели или блоку.
struct ObservationOperator {
    const Observations& rows;

    // Из значений узлов x получаем значения в точках H x.
    template <class Field> Vector apply(const Field& x) const {
        Vector result(eigen_size(rows.size()));
        for (std::size_t i = 0; i < rows.size(); ++i) {
            result[static_cast<Eigen::Index>(i)] = rows[i].evaluate(x);
        }
        return result;
    }

    // Вычисляем z − Hx сразу в рабочем векторе, без промежуточного Hx.
    template <class Targets> void residuals(const Targets& z, const Values& field, Vector& result) const {
        result.resize(eigen_size(rows.size()));
        for (std::size_t i = 0; i < rows.size(); ++i) {
            result[static_cast<Eigen::Index>(i)] = z.data()[i] - rows[i].evaluate(field);
        }
    }

    // Одни и те же слагаемые Hᵀ нужны для поля, расширенной сетки FFT и прямой свёртки.
    template <class Coefficients, class Add> void scatter(const Coefficients& alpha, Add add) const {
        for (std::size_t i = 0; i < rows.size(); ++i) {
            for (const auto& node : rows[i]) {
                add(node, node.weight * alpha[static_cast<Eigen::Index>(i)]);
            }
        }
    }

    template <class Field, class Coefficients> void add_transpose(Field& x, const Coefficients& alpha) const {
        scatter(alpha, [&](const SupportNode& node, double value) { x.data()[node.index] += value; });
    }

    // Сохраняем старое имя для клиентов, обращавшихся к оператору напрямую.
    template <class Field, class Coefficients> void addTranspose(Field& x, const Coefficients& alpha) const {
        add_transpose(x, alpha);
    }
};

inline double axis_tolerance(double first, double step, std::size_t n) {
    return precision::coordinate_tolerance(first, std::fma(static_cast<double>(n - 1), step, first), step);
}

struct AxisLocation {
    std::size_t lo;
    std::size_t hi;
    double fraction;
    double coordinate;
};

inline AxisLocation locate(double value, double first, double step, std::size_t n) {
    const double last = std::fma(static_cast<double>(n - 1), step, first);
    value = snap_to_edge(value, first, last, step);
    require(value >= first && value <= last, "GRFS: Точка находится за пределами сетки");
    if (value >= last) {
        return {n - 1, n - 1, 0., last};
    }
    const double pos = (value - first) / step;
    const auto nearest = (std::min)(static_cast<std::size_t>(std::round(pos)), n - 1);
    const double node = std::fma(static_cast<double>(nearest), step, first);
    if (std::abs(value - node) <= precision::coordinate_tolerance(first, last, step)) {
        return {nearest, nearest, 0., node};
    }
    const auto lo = (std::min)(static_cast<std::size_t>(pos), n - 2);
    return {lo, lo + 1, std::clamp(pos - static_cast<double>(lo), 0., 1.), value};
}

// Для совпавших точек проверяем весь диапазон значений, а не только первую пару.
struct ValueRange {
    double low;
    double high;

    void include(const ValueRange& other) {
        low = (std::min)(low, other.low);
        high = (std::max)(high, other.high);
        require(precision::almost_equal(low, high), "GRFS: В одной точке заданы разные значения");
    }
};
using Columns = std::map<double, std::map<double, ValueRange>>;

// Ключи карты сравниваются строго. Допуск применяется только к окрестности точки.
template <class Visit>
inline void visit_nearby(const Columns& columns, Point p, double tx, double ty, Visit visit) {
    for (auto col = columns.lower_bound(p.x - tx); col != columns.end() && col->first - p.x <= tx; ++col) {
        if (std::abs(col->first - p.x) > tx) {
            continue;
        }
        auto& rows = col->second;
        for (auto row = rows.lower_bound(p.y - ty); row != rows.end() && row->first - p.y <= ty; ++row) {
            if (std::abs(row->first - p.y) <= ty) {
                visit(col->first, row->first, row->second);
            }
        }
    }
}

inline Point take_group(Columns& columns, double tx, double ty,
                        std::vector<std::pair<double, double>>& group) {
    const auto& [first_x, rows] = *columns.begin();
    const auto& [first_y, first_value] = *rows.begin();
    // Из окрестности первой точки берём последнюю по X, затем по Y.
    // Все члены группы должны быть близки к этому центру. Цепочку дальше не продолжаем.
    Point center{first_x, first_y, first_value.low};
    visit_nearby(columns, center, tx, ty, [&](double x, double y, const ValueRange&) {
        center.x = x;
        center.y = y;
    });
    auto values = first_value;
    group.clear();
    visit_nearby(columns, center, tx, ty, [&](double x, double y, const ValueRange& range) {
        values.include(range);
        group.emplace_back(x, y);
    });
    for (const auto& [x, y] : group) {
        auto column = columns.find(x);
        column->second.erase(y);
        if (column->second.empty()) {
            columns.erase(column);
        }
    }
    center.value = values.low;
    return center;
}

inline Observations prepare_points(const Grid& g, const std::vector<Point>& points, std::size_t limit) {
    Columns columns;
    const double tx = axis_tolerance(g.x0, g.dx, g.nx);
    const double ty = axis_tolerance(g.y0, g.dy, g.ny);
    for (const auto& p : points) {
        require(std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.value),
                "GRFS: Данные наблюдения должны быть конечными числами");
        const auto x = locate(p.x, g.x0, g.dx, g.nx);
        const auto y = locate(p.y, g.y0, g.dy, g.ny);
        const ValueRange value{p.value, p.value};
        auto [row, added] = columns[x.coordinate].emplace(y.coordinate, value);
        if (!added) {
            row->second.include(value);
        }
    }

    Observations result;
    std::vector<std::pair<double, double>> group;
    while (!columns.empty()) {
        if (result.size() == limit) {
            throw std::length_error("GRFS: Превышено допустимое число контрольных точек");
        }
        const auto center = take_group(columns, tx, ty, group);
        const auto x = locate(center.x, g.x0, g.dx, g.nx);
        const auto y = locate(center.y, g.y0, g.dy, g.ny);
        Constraint c{center.value, x.coordinate, y.coordinate};
        auto add = [&](std::size_t i, std::size_t j, double weight) {
            if (weight > 0) {
                c.nodes[c.count++] = {i, j, i + j * g.nx, weight};
            }
        };
        add(x.lo, y.lo, (1. - x.fraction) * (1. - y.fraction));
        add(x.hi, y.lo, x.fraction * (1. - y.fraction));
        add(x.lo, y.hi, (1. - x.fraction) * y.fraction);
        add(x.hi, y.hi, x.fraction * y.fraction);
        result.push_back(c);
    }
    return result;
}

// При вычитании тренда масштаб округления задают отметка и взвешенные узлы тренда.
inline Values residual_errors(const Observations& points, const Values& trend) {
    if (trend.empty()) {
        return {};
    }
    Values errors;
    errors.reserve(points.size());
    for (const auto& p : points) {
        double error = 0.;
        for (const auto& node : p) {
            error += precision::roundoff * node.weight * std::abs(trend[node.index]);
        }
        errors.push_back((std::max)(error, precision::roundoff * std::abs(p.target)));
    }
    return errors;
}

inline Values quantities(const Observations& points, const Values& trend) {
    Values data;
    data.reserve(points.size());
    for (const auto& p : points) {
        const double z = p.residual(trend);
        require(std::isfinite(z),
                "GRFS: После вычитания тренда получено бесконечное или неопределённое значение");
        data.push_back(z);
    }
    return data;
}

// 5. Частоты случайного поля. По X достаточно хранить половину спектра.
namespace fft = ::POCKETFFT_NAMESPACE;

// Таблица живёт только до подготовки кригинга. Дольше она нужна лишь при поиске без кэша.
struct KernelTable {
    std::size_t mx_ = 0;
    std::size_t my_ = 0;
    Values kernel_;

    static std::size_t wrap(std::ptrdiff_t d, std::size_t n) {
        return d < 0 ? n - static_cast<std::size_t>(-d) : static_cast<std::size_t>(d);
    }
    double correlation(std::ptrdiff_t hx, std::ptrdiff_t hy) const {
        return kernel_[wrap(hy, my_) * mx_ + wrap(hx, mx_)];
    }

    // Ковариации берём из того же ядра, по которому сгенерировано поле.
    double correlation(std::size_t x, std::size_t y, const SupportNode& node) const {
        return correlation(static_cast<std::ptrdiff_t>(x) - static_cast<std::ptrdiff_t>(node.x),
                           static_cast<std::ptrdiff_t>(y) - static_cast<std::ptrdiff_t>(node.y));
    }
    double covariance(std::size_t x, std::size_t y, const Constraint& point) const {
        double sum = 0.;
        for (const auto& v : point) {
            sum += v.weight * correlation(x, y, v);
        }
        return sum;
    }
    double covariance(const Constraint& a, const Constraint& b) const {
        double sum = 0.;
        for (const auto& u : a) {
            for (const auto& v : b) {
                sum += u.weight * v.weight * correlation(u.x, u.y, v);
            }
        }
        return sum;
    }
};

class FftGrid {
protected:
    using Complex = std::complex<double>;
    using Buffer = std::vector<Complex>;
    std::size_t mx_;
    std::size_t my_;
    std::size_t workers_;

    FftGrid(const Grid& grid, const Model& model, const Options& opt)
        : mx_(initial_length(grid.nx, model.compact, model.radius_x, opt)),
          my_(initial_length(grid.ny, model.compact, model.radius_y, opt)), workers_(opt.fft_threads) {
        if (const auto hw = std::thread::hardware_concurrency()) {
            workers_ = (std::min)(workers_, static_cast<std::size_t>(hw));
        }
    }

    // Для конечной опоры достаточно отступа в радиус ядра. Для бесконечной
    // защищаем все лаги от 0 до n − 1, включая обе ориентации при анизотропии.
    static std::size_t required_padding(std::size_t n, bool compact, std::size_t radius) {
        return compact ? (std::min)(n - 1, radius) : n - 1;
    }

public:
    static std::size_t initial_length(std::size_t n, bool compact, std::size_t radius, const Options& opt) {
        const double factor = opt.simulation_extent_factor;
        if (factor == 0 || n == 1) {
            return n;
        }
        const auto base = required_padding(n, compact, radius);
        const double pad = std::ceil(factor * static_cast<double>(base));
        const auto limit = static_cast<std::size_t>((std::numeric_limits<std::ptrdiff_t>::max)());
        if (!(pad < static_cast<double>(limit - n))) {
            throw std::length_error("GRFS: Переполнение при расчёте размера расширенной сетки");
        }
        const auto required = n + static_cast<std::size_t>(pad);
        if (opt.optimize_fft_size) {
            return fft::detail::util::good_size_real(required);
        }
        std::size_t m = 1;
        while (m < required) {
            if (m > limit / 2) {
                throw std::length_error("GRFS: Переполнение при округлении размера сетки до степени двойки");
            }
            m *= 2;
        }
        return m;
    }

protected:
    std::size_t columns() const noexcept { return mx_ / 2 + 1; }

    fft::stride_t real_strides() const {
        return {static_cast<std::ptrdiff_t>(mx_ * sizeof(double)), sizeof(double)};
    }
    fft::stride_t complex_strides() const {
        return {static_cast<std::ptrdiff_t>(columns() * sizeof(Complex)), sizeof(Complex)};
    }

    // На малых вложениях накладные расходы синхронизации выше выигрыша FFT.
    // Порог для 1 и 4 потоков измерен в grfs_bench. После расширения проверяем заново.
    [[nodiscard]] std::size_t fft_workers() const noexcept {
        constexpr std::size_t serial_limit = 128 * 128;
        return mx_ <= serial_limit / my_ ? 1 : workers_;
    }

    void forward(const Values& data, Buffer& freq) const {
        freq.resize(my_ * columns());
        fft::r2c({my_, mx_}, real_strides(), complex_strides(), {0, 1}, fft::FORWARD, data.data(),
                 freq.data(), 1., fft_workers());
    }

    // Обратное преобразование по X выполняем только для строк выходной сетки.
    void inverse(Buffer& freq, Values& data, std::size_t rows, double scale) const {
        const auto strides = complex_strides();
        if (my_ > 1) {
            fft::c2c({my_, columns()}, strides, strides, {0}, fft::BACKWARD, freq.data(), freq.data(), 1.,
                     fft_workers());
        }
        fft::c2r({rows, mx_}, strides, real_strides(), 1, fft::BACKWARD, freq.data(), data.data(), scale,
                 fft_workers());
    }
};

class Spectral : private FftGrid {
    std::size_t grid_x_;
    std::size_t grid_y_;
    Values amplitudes_;
    bool clipped_ = false;
    bool fallback_ = false;
    double clipped_fraction_ = 0.;

    bool self_conjugate_x(std::size_t x) const { return x == 0 || 2 * x == mx_; }

    // C(x, y) = C(-x, -y). Вторую половину строк получаем отражением обеих осей.
    void fill_kernel(const Model& model, Values& kernel_) {
        kernel_.resize(mx_ * my_);
        for (std::size_t y = 0; y <= my_ / 2; ++y) {
            const auto hy = static_cast<std::ptrdiff_t>(y);
            for (std::size_t x = 0; x < mx_; ++x) {
                const auto hx =
                    static_cast<std::ptrdiff_t>(x) - (x > mx_ / 2 ? static_cast<std::ptrdiff_t>(mx_) : 0);
                double c = model.correlation(hx, hy);
                if (2 * x == mx_ || 2 * y == my_) {
                    c = 0.5 * (c + model.correlation(-hx, hy));
                }
                kernel_[y * mx_ + x] = c;
            }
            if (y && 2 * y < my_) {
                const auto row = kernel_.data() + y * mx_;
                const auto mirror = kernel_.data() + (my_ - y) * mx_;
                *mirror = *row;
                std::reverse_copy(row + 1, row + mx_, mirror + 1);
            }
        }
    }

    // Сильно отрицательные значения требуют большей сетки, если расширение разрешено.
    static bool spectrum_fits(const Buffer& freq, bool periodic) {
        double peak = 0;
        double smallest = 0;
        double imaginary = 0;
        for (const auto& z : freq) {
            if (!(std::isfinite(z.real()) && std::isfinite(z.imag()))) {
                throw std::runtime_error(
                    "GRFS: Спектр ковариации содержит бесконечное или неопределённое значение");
            }
            peak = (std::max)(peak, std::abs(z.real()));
            smallest = (std::min)(smallest, z.real());
            imaginary = (std::max)(imaginary, std::abs(z.imag()));
        }
        // Относительно пика спектра допускаем накопление ошибок операций FFT.
        // Более отрицательные частоты требуют расширения непериодической сетки.
        constexpr double spectrum_tolerance = 1.e-12;
        const double tolerance = spectrum_tolerance * (std::max)(1., peak);
        if (imaginary > tolerance) {
            throw std::runtime_error("GRFS: Нарушена центральная симметрия ковариации");
        }
        return periodic || smallest >= -tolerance;
    }

    void normalize_spectrum(Buffer& freq, Values& kernel_) {
        const std::size_t count = mx_ * my_;
        amplitudes_.resize(freq.size());
        // При суммировании миллионов частот сохраняем малые вклады в дисперсию.
        long double sum = 0.;
        long double removed = 0.;
        for (std::size_t y = 0; y < my_; ++y) {
            const auto mirror_y = y ? my_ - y : 0;
            for (std::size_t x = 0; x < columns(); ++x) {
                const auto i = y * columns() + x;
                const bool paired = self_conjugate_x(x);
                double lambda = freq[i].real();
                if (paired) {
                    lambda = 0.5 * (lambda + freq[mirror_y * columns() + x].real());
                }
                if (lambda < 0.) {
                    clipped_ = true;
                    removed -= paired ? lambda : 2. * lambda;
                }
                amplitudes_[i] = (std::max)(0.0, lambda);
                sum += paired ? amplitudes_[i] : 2. * amplitudes_[i];
            }
        }
        clipped_fraction_ = static_cast<double>(removed / (sum + removed));
        const double variance = static_cast<double>(sum / count);
        if (!(std::isfinite(variance) && variance > 0)) {
            throw std::runtime_error("GRFS: Неверное значение спектральной дисперсии");
        }
        for (std::size_t i = 0; i < freq.size(); ++i) {
            const double lambda = amplitudes_[i] / variance;
            amplitudes_[i] = std::sqrt(lambda);
            if (clipped_) {
                freq[i] = lambda;
            }
        }
        // При обрезке отрицательных значений обновляем и ковариацию для кригинга.
        if (clipped_) {
            inverse(freq, kernel_, my_, 1. / static_cast<double>(count));
        } else if (variance != 1.) {
            for (double& c : kernel_) {
                c /= variance;
            }
        }
    }

public:
    Spectral(const Grid& grid, const Model& model, const Options& opt, KernelTable& table)
        : FftGrid(grid, model, opt), grid_x_(grid.nx), grid_y_(grid.ny) {
        const std::size_t usable = (std::min)(opt.max_embedding_nodes, Buffer{}.max_size());
        if (mx_ > usable / my_) {
            throw std::length_error("GRFS: Превышен лимит узлов расширенной сетки (max_embedding_nodes). "
                                    "Проверьте радиус влияния и геометрию сетки");
        }
        bool try_regular = opt.optimize_fft_size;
        // Каждый неудачный шаг меняет размер сетки. Расширение ограничено числом узлов.
        while (mx_ <= usable / my_) {
            fill_kernel(model, table.kernel_);
            Buffer freq;
            forward(table.kernel_, freq);
            if (spectrum_fits(freq, opt.simulation_extent_factor == 0)) {
                normalize_spectrum(freq, table.kernel_);
                table.mx_ = mx_;
                table.my_ = my_;
                return;
            }
            // Малый размер с множителями 3 и 5 может не пройти проверку спектра.
            // Пробуем обычную сетку, прежде чем удваивать стороны или отказывать по лимиту.
            if (try_regular) {
                try_regular = false;
                auto regular = opt;
                regular.optimize_fft_size = false;
                const auto x = initial_length(grid.nx, model.compact, model.radius_x, regular);
                const auto y = initial_length(grid.ny, model.compact, model.radius_y, regular);
                if ((x != mx_ || y != my_) && x <= usable / y) {
                    fallback_ = true;
                    mx_ = x;
                    my_ = y;
                    continue;
                }
            }
            const double xr = static_cast<double>(model.radius_x) / static_cast<double>(mx_);
            const double yr = static_cast<double>(model.radius_y) / static_cast<double>(my_);
            if (grid_y_ == 1 || (grid_x_ > 1 && xr >= yr)) {
                mx_ *= 2;
            } else {
                my_ *= 2;
            }
        }
        throw std::runtime_error("GRFS: При подборе сетки для спектрального моделирования достигнут лимит "
                                 "узлов (max_embedding_nodes)");
    }

    std::size_t nx() const noexcept { return mx_; }
    std::size_t ny() const noexcept { return my_; }
    bool clipped() const noexcept { return clipped_; }
    double clipped_fraction() const noexcept { return clipped_fraction_; }
    bool fallback() const noexcept { return fallback_; }

    bool periodic_aliasing_possible(const Model& model) const {
        return mx_ - grid_x_ < required_padding(grid_x_, model.compact, model.radius_x) ||
               my_ - grid_y_ < required_padding(grid_y_, model.compact, model.radius_y);
    }

private:
    // Обходим частоты в фиксированном порядке, чтобы повторять результат по seed.
    void randomize(std::uint64_t seed, Buffer& freq) const {
        std::mt19937_64 rng(seed);
        std::normal_distribution<double> normal;
        freq.resize(amplitudes_.size());
        for (std::size_t y = 0; y <= my_ / 2; ++y) {
            const auto mirror_y = y ? my_ - y : 0;
            const auto width = y == mirror_y ? columns() : mx_;
            for (std::size_t x = 0; x < width; ++x) {
                const bool mirrored = x >= columns();
                const auto i = mirrored ? mirror_y * columns() + (mx_ - x) : y * columns() + x;
                const double a = normal(rng) * amplitudes_[i];
                if (y == mirror_y && self_conjugate_x(x)) {
                    freq[i] = a;
                } else {
                    const double b = normal(rng) * amplitudes_[i];
                    // Делим дисперсию поровну между действительной и мнимой частями.
                    freq[i] = Complex(a * constants::inverse_sqrt_two,
                                      (mirrored ? -b : b) * constants::inverse_sqrt_two);
                    if (self_conjugate_x(x)) {
                        freq[mirror_y * columns() + x] = std::conj(freq[i]);
                    }
                }
            }
        }
    }

public:
    Values sample(std::uint64_t seed, Workspace& work) const {
        randomize(seed, work.frequencies);
        Values result;
        auto& field = grid_x_ == mx_ ? result : work.rows;
        field.resize(mx_ * grid_y_);
        inverse(work.frequencies, field, grid_y_, 1. / std::sqrt(static_cast<double>(mx_ * my_)));
        if (grid_x_ == mx_) {
            return result;
        }
        result.reserve(grid_x_ * grid_y_);
        for (std::size_t y = 0; y < grid_y_; ++y) {
            const auto row = field.data() + y * mx_;
            result.insert(result.end(), row, row + grid_x_);
        }
        return result;
    }

    // C Hᵀ α через свёртку. Шаг строки расширенной сетки равен mx_.
    void add_correction(Values& field, const ObservationOperator& H, const Vector& alpha,
                        Workspace& work) const {
        auto& impulses = work.rows;
        impulses.assign(mx_ * my_, 0.);
        H.scatter(alpha,
                  [&](const SupportNode& node, double value) { impulses[node.y * mx_ + node.x] += value; });
        auto& freq = work.frequencies;
        forward(impulses, freq);
        Eigen::Map<Eigen::ArrayXcd> spectrum(freq.data(), eigen_size(freq.size()));
        spectrum *= as_vector(amplitudes_).array().square();
        inverse(freq, impulses, grid_y_, 1. / static_cast<double>(mx_ * my_));
        as_grid(field, grid_x_, grid_y_) += as_grid(impulses, mx_, grid_y_).leftCols(eigen_size(grid_x_));
    }
};

// 6. Кригинг и точная привязка используют общее разложение Холецкого.
inline void check_pivots(bool valid) {
    if (!valid) {
        throw std::runtime_error("GRFS: Контрольные точки с точными значениями образуют зависимую или плохо "
                                 "обусловленную систему");
    }
}
// Сравниваем квадрат опорного элемента с диагональю исходной матрицы.
// 64 машинных epsilon — запас на накопление округлений при вычитании.
constexpr double pivot_tolerance = 64. * std::numeric_limits<double>::epsilon();

class Cholesky {
    Eigen::MatrixXd lower_;
    Eigen::VectorXd diagonal_;

public:
    static void check_size(std::size_t count) {
        constexpr auto max_entries =
            (std::min)(static_cast<std::size_t>((std::numeric_limits<Eigen::Index>::max)()),
                       (std::numeric_limits<std::size_t>::max)() / sizeof(double));
        if (count && count > max_entries / count) {
            throw std::length_error("GRFS: Переполнение при расчёте размера матрицы контрольных точек");
        }
    }

    template <class Entry> void factor(std::size_t count, Entry entry) {
        check_size(count);
        const auto n = static_cast<Eigen::Index>(count);
        lower_.resize(n, n);
        for (std::size_t j = 0; j < count; ++j) {
            for (std::size_t i = j; i < count; ++i) {
                lower_(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) = entry(i, j);
            }
        }

        // Даже при успешном разложении очень малый остаток означает зависимые данные.
        diagonal_ = lower_.diagonal();
        Eigen::LLT<Eigen::Ref<Eigen::MatrixXd>> chol(lower_);
        check_pivots(chol.info() == Eigen::Success &&
                     (lower_.diagonal().array().square() > pivot_tolerance * diagonal_.array()).all());
    }

    void solve(Vector& x) const {
        lower_.triangularView<Eigen::Lower>().solveInPlace(x);
        lower_.transpose().triangularView<Eigen::Upper>().solveInPlace(x);
    }
};

// K = H C Hᵀ — ковариация в точках наблюдений. C задаёт связь узлов сетки.
class KrigingSystem {
    Cholesky factor_;
    Vector u_; // Решение K u = 1 для обыкновенного кригинга.
    double sum_u_ = 0.;

public:
    template <class Entry> void prepare(std::size_t n, Entry covariance, Kriging kriging) {
        factor_.factor(n, covariance);
        if (kriging == Kriging::simple) {
            u_.resize(0);
            return;
        }
        u_.setOnes(static_cast<Eigen::Index>(n));
        factor_.solve(u_);
        sum_u_ = u_.sum();
        require(std::isfinite(sum_u_) && sum_u_ > 0, "GRFS: Матрица обычного кригинга вырождена");
    }

    // Заменяем невязку r = z − H x коэффициентами α и возвращаем смещение среднего.
    double solve_residuals(Vector& r) const { return solve(r, 0.); }
    void solve_weights(Vector& weights) const { solve(weights, 1.); }

private:
    // K α + offset · 1 = rhs. Для обыкновенного кригинга сумма α задана.
    double solve(Vector& alpha, double weight_sum) const {
        factor_.solve(alpha);
        if (u_.size() == 0) {
            return 0.;
        }
        const double offset = (alpha.sum() - weight_sum) / sum_u_;
        alpha -= offset * u_;
        return offset;
    }
};

// 7. Точки с общими узлами привязываем вместе, сохраняя границы распределения.
// H интерполирует поле в точки блока. При активных границах в H остаются
// только свободные столбцы. Храним разложение G = H Hᵀ, не обратную матрицу.
class GramSystem {
    using Sparse = Eigen::SparseMatrix<double, Eigen::ColMajor, Eigen::Index>;
    using Solver = Eigen::SimplicialLLT<Sparse>;
    static constexpr std::size_t sparse_threshold = 64;
    Cholesky dense_;
    std::shared_ptr<const Solver> sparse_; // Неизменяемое разложение общее для копий симулятора.

public:
    void factor(const ObservationOperator& H, std::size_t nodes, const std::vector<bool>& fixed = {}) {
        const auto& rows = H.rows;
        const auto free_node = [&](const SupportNode& v) { return fixed.empty() || !fixed[v.index]; };
        if (rows.size() < sparse_threshold) {
            // Для малых групп достаточно скалярных произведений строк по 1–4 узла.
            dense_.factor(rows.size(), [&](auto i, auto j) {
                double dot = 0.;
                for (const auto& u : rows[i]) {
                    if (free_node(u)) {
                        for (const auto& v : rows[j]) {
                            if (u.index == v.index) {
                                dot += u.weight * v.weight;
                            }
                        }
                    }
                }
                return dot;
            });
            return;
        }

        Sparse H_free(eigen_size(rows.size()), eigen_size(nodes));
        std::vector<Eigen::Triplet<double, Eigen::Index>> weights;
        weights.reserve(4 * rows.size());
        for (std::size_t i = 0; i < rows.size(); ++i) {
            for (const auto& v : rows[i]) {
                if (free_node(v)) {
                    weights.emplace_back(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(v.index),
                                         v.weight);
                }
            }
        }
        H_free.setFromTriplets(weights.begin(), weights.end());
        const Sparse G = H_free * H_free.transpose();
        auto solver = std::make_shared<Solver>(G);
        check_pivots(solver->info() == Eigen::Success);
        // Порядок опор после перестановки AMD должен совпадать с диагональю G.
        const Vector diagonal = solver->permutationP() * G.diagonal();
        const Vector pivots = solver->matrixL().nestedExpression().diagonal();
        check_pivots((pivots.array().square() > pivot_tolerance * diagonal.array()).all());
        sparse_ = std::move(solver);
    }

    void solve(Vector& rhs) const {
        if (sparse_) {
            rhs = sparse_->solve(rhs).eval();
        } else {
            dense_.solve(rhs);
        }
    }
};

// Ограничения на узлы в исходных единицах. Меняем x, сохраняя H x = z.
class BoundConstraints {
    // Пороги для решения с нормированными строками H. Оставляем запас
    // для двух проекций и игнорируем практически нулевые направления
    // (длина ≤ 1e-12) при выборе шага. Финальная привязка проверяется отдельно.
    static constexpr double bound_tolerance = 1.e-13;
    static constexpr double min_multiplier_rate = 1.e-14;
    static constexpr double min_direction_norm_squared = 1.e-24;
    static constexpr std::size_t max_passes_per_node = 16;

    double lower_;
    double upper_;

    struct Violation {
        std::size_t node = 0;
        double sign = 0.;
        double distance = 0.;
    };
    struct Active {
        std::size_t node;
        double sign;
        double multiplier;
        double rate = 0.;
    };
    struct StepLimit {
        double length;
        std::size_t release;
    };
    using ActiveSet = std::vector<Active>;

    Violation largest_violation(const Values& x) const {
        Violation worst;
        for (std::size_t i = 0; i < x.size(); ++i) {
            const double bound = std::clamp(x[i], lower_, upper_);
            const double delta = bound - x[i];
            const double error = std::abs(delta);
            // При смене единиц порог должен меняться вместе с длиной шага.
            const double scale = (std::max)(std::abs(x[i]), std::abs(bound));
            if (error > worst.distance && error > bound_tolerance * scale) {
                worst = {i, std::copysign(1., delta), error};
            }
        }
        return worst;
    }

    // Проекция направления на свободные узлы. Для шага d выполняется H d = 0.
    // На закреплённых узлах компоненты поправки задают изменение множителей.
    static Vector direction(const ObservationOperator& H, const GramSystem& G, std::size_t nodes,
                            ActiveSet& active, const Violation& goal) {
        GramSystem reduced;
        if (!active.empty()) {
            std::vector<bool> fixed(nodes);
            for (auto& a : active) {
                fixed[a.node] = true;
                a.rate = 0.;
            }
            reduced.factor(H, nodes, fixed);
        }
        const auto& G_free = active.empty() ? G : reduced;
        Vector d = Vector::Zero(eigen_size(nodes));
        d[static_cast<Eigen::Index>(goal.node)] = goal.sign;
        for (int pass = 0; pass < 2; ++pass) {
            Vector lambda = H.apply(d);
            G_free.solve(lambda);
            H.add_transpose(d, -lambda);
            for (auto& a : active) {
                a.rate += a.sign * d[static_cast<Eigen::Index>(a.node)];
                d[static_cast<Eigen::Index>(a.node)] = 0.;
            }
        }
        return d;
    }

    // Движемся до цели или до первого обнуления множителя активной границы.
    static StepLimit step_limit(const ActiveSet& active, double distance, double norm2) {
        const double step =
            norm2 > min_direction_norm_squared ? distance / norm2 : std::numeric_limits<double>::infinity();
        StepLimit limit{step, active.size()};
        for (std::size_t i = 0; i < active.size(); ++i) {
            const auto& a = active[i];
            if (a.rate > min_multiplier_rate && a.multiplier / a.rate < limit.length) {
                limit = {a.multiplier / a.rate, i};
            }
        }
        return limit;
    }

    void enforce(const ObservationOperator& H, const GramSystem& G, Values& x,
                 GenerationDiagnostics* report) const {
        ActiveSet active;
        std::size_t passes = 0;
        const auto max_passes = max_passes_per_node * (x.size() + 1);
        for (auto goal = largest_violation(x); goal.distance > 0.; goal = largest_violation(x)) {
            double multiplier = 0.;
            while (goal.distance > 0.) {
                if (report) {
                    ++report->refinement_steps;
                }
                if (++passes > max_passes) {
                    const auto& p = H.rows.front();
                    throw std::runtime_error(
                        "GRFS: Не удалось согласовать границы (X=" + std::to_string(p.x) +
                        ", Y=" + std::to_string(p.y) + "), шагов " + std::to_string(passes) + ", невязка " +
                        std::to_string(goal.distance));
                }
                const Vector d = direction(H, G, x.size(), active, goal);
                const bool full = active.size() + H.rows.size() == x.size();
                const double norm2 = full ? 0. : d.squaredNorm();
                const auto [length, release] = step_limit(active, goal.distance, norm2);
                // В вырожденной вершине оставшуюся ошибку проверит Projection.
                if (!std::isfinite(length)) {
                    return;
                }
                if (norm2 > min_direction_norm_squared) {
                    as_vector(x) += length * d;
                }
                multiplier += length;
                for (auto& a : active) {
                    a.multiplier = (std::max)(0., a.multiplier - length * a.rate);
                }
                if (release == active.size()) {
                    x[goal.node] = goal.sign > 0. ? lower_ : upper_;
                    active.push_back({goal.node, goal.sign, multiplier});
                    break;
                }
                active.erase(active.begin() + static_cast<std::ptrdiff_t>(release));
                goal.distance -= length * norm2;
            }
        }
    }

    // Выпуклая комбинация достигает границы только при равенстве всех
    // участвующих узлов этой границе. Убираем остаток округления проекции.
    bool pin_boundary(const Constraint& p, double target, Values& field) const {
        if (target != lower_ && target != upper_) {
            return false;
        }
        for (const auto& node : p) {
            if (node.weight > 0.) {
                field[node.index] = target;
            }
        }
        return true;
    }

public:
    explicit BoundConstraints(const ScoreTransform* bounds)
        : lower_(bounds ? bounds->lower : -std::numeric_limits<double>::infinity()),
          upper_(bounds ? bounds->upper : std::numeric_limits<double>::infinity()) {}

    bool limited() const noexcept { return std::isfinite(lower_) || std::isfinite(upper_); }

    void apply(const ObservationOperator& H, const GramSystem& G, const Vector& z, Values& x,
               GenerationDiagnostics* report) const {
        if (!limited()) {
            return;
        }
        enforce(H, G, x, report);
        for (double& value : x) {
            value = std::clamp(value, lower_, upper_);
        }
        for (std::size_t i = 0; i < H.rows.size(); ++i) {
            pin_boundary(H.rows[i], z[static_cast<Eigen::Index>(i)], x);
        }
    }

    // Одна точка. Распределяем ошибку между узлами, которым ещё можно двигаться.
    void bind_one(const Constraint& p, double target, Values& field, bool refine,
                  GenerationDiagnostics* report) const {
        if (pin_boundary(p, target, field)) {
            return;
        }
        for (std::size_t pass = 0; pass < (refine ? p.count : 1); ++pass) {
            const double error = target - p.evaluate(field);
            // Останавливаем поправки на уровне одного шага double в масштабе опор.
            const double resolution =
                std::numeric_limits<double>::epsilon() * p.interpolation_scale(field, target);
            if (std::abs(error) <= resolution) {
                return;
            }
            const double limit = error > 0. ? upper_ : lower_;
            // std::clamp устанавливает точную границу. Такие узлы уже нельзя сдвигать.
            // После закрепления узлов могут остаться только очень малые веса.
            // Нормируем их до деления, чтобы не потерять квадрат малой длины.
            double norm = 0.;
            for (const auto& node : p) {
                if (field[node.index] != limit) {
                    norm = std::hypot(norm, node.weight);
                }
            }
            if (!(norm > 0.)) {
                return;
            }
            if (report) {
                ++report->refinement_steps;
            }
            for (const auto& node : p) {
                auto& value = field[node.index];
                if (value == limit) {
                    continue;
                }
                const double change = error * (node.weight / norm) / norm;
                value = std::clamp(value + change, lower_, upper_);
            }
        }
    }
};

// Независимые группы наблюдений. Индексы H внутри блока относятся к его узлам.
class Projection {
    struct Block {
        Indices ids;
        Indices nodes;
        Observations rows;
        GramSystem G;

        Block(const Observations& points, Indices group) : ids(std::move(group)) {
            rows.reserve(ids.size());
            std::map<std::size_t, std::size_t> local_index;
            for (auto id : ids) {
                auto& row = rows.emplace_back(points[id]);
                for (std::size_t i = 0; i < row.count; ++i) {
                    auto& index = row.nodes[i].index;
                    const auto [it, added] = local_index.emplace(index, nodes.size());
                    if (added) {
                        nodes.push_back(index);
                    }
                    index = it->second;
                }
            }
            G.factor(ObservationOperator{rows}, nodes.size());
        }

        void verify(const Vector& z, const Values& x) const {
            for (std::size_t i = 0; i < rows.size(); ++i) {
                const double target = z[static_cast<Eigen::Index>(i)];
                const double error = std::abs(rows[i].evaluate(x) - target);
                if (!(error <= rows[i].tolerance(x, target))) {
                    throw std::invalid_argument(
                        "GRFS: Невозможно согласовать границы в точке X=" + std::to_string(rows[i].x) +
                        ", Y=" + std::to_string(rows[i].y) + ", невязка " + std::to_string(error));
                }
            }
        }

        // G λ = z − H x, затем x ← x + Hᵀ λ. Повторно используем разложение G.
        void correct(const Vector& z, Values& x, int passes, GenerationDiagnostics* report) const {
            const ObservationOperator H{rows};
            Vector lambda;
            for (int pass = 0; pass < passes; ++pass) {
                if (report) {
                    ++report->refinement_steps;
                }
                H.residuals(z, x, lambda);
                G.solve(lambda);
                H.add_transpose(x, lambda);
            }
        }

        void project(const Values& targets, Values& x, const BoundConstraints& bounds, bool refine,
                     GenerationDiagnostics* report = nullptr) const {
            Vector z(eigen_size(ids.size()));
            for (std::size_t i = 0; i < ids.size(); ++i) {
                z[static_cast<Eigen::Index>(i)] = targets[ids[i]];
            }
            correct(z, x, refine ? 2 : 1, report);
            if (refine) {
                bounds.apply(ObservationOperator{rows}, G, z, x, report);
                verify(z, x);
            }
        }
    };
    Indices singles_;
    std::vector<Block> blocks_;

    static std::vector<Indices> connected_groups(const Observations& points) {
        Indices parent(points.size());
        std::iota(parent.begin(), parent.end(), std::size_t{0});
        auto root = [&](std::size_t i) {
            while (parent[i] != i) {
                parent[i] = parent[parent[i]];
                i = parent[i];
            }
            return i;
        };
        std::map<std::size_t, std::size_t> owner;
        for (std::size_t i = 0; i < points.size(); ++i) {
            for (const auto& node : points[i]) {
                const auto [it, inserted] = owner.emplace(node.index, i);
                if (!inserted) {
                    parent[root(i)] = root(it->second);
                }
            }
        }
        std::vector<Indices> groups(points.size());
        for (std::size_t i = 0; i < points.size(); ++i) {
            groups[root(i)].push_back(i);
        }
        return groups;
    }

public:
    void prepare(const Grid& g, const Observations& points, const Values& targets,
                 const std::optional<ScoreTransform>& bounds) {
        // Координаты уже приведены к узлам в locate. Проверяем, что опоры уникальны.
        const double tx = axis_tolerance(g.x0, g.dx, g.nx);
        const double ty = axis_tolerance(g.y0, g.dy, g.ny);
        if (std::all_of(points.begin(), points.end(), [&](const auto& p) {
                const auto& node = p.nodes[0];
                return p.count == 1 &&
                       std::abs(p.x - std::fma(static_cast<double>(node.x), g.dx, g.x0)) <= tx &&
                       std::abs(p.y - std::fma(static_cast<double>(node.y), g.dy, g.y0)) <= ty;
            })) {
            return;
        }
        const BoundConstraints limits(bounds ? &*bounds : nullptr);
        for (auto& ids : connected_groups(points)) {
            if (ids.empty()) {
                continue;
            }
            if (ids.size() == 1) {
                if (points[ids.front()].count > 1) {
                    singles_.push_back(ids.front());
                }
                continue;
            }
            const auto& block = blocks_.emplace_back(points, std::move(ids));
            // Проверяем выполнимость группы до первой генерации, независимо от seed.
            if (limits.limited()) {
                Values trial(block.nodes.size(), targets[block.ids.front()]);
                block.project(targets, trial, limits, true);
            }
        }
    }

    std::size_t largest_group() const noexcept {
        std::size_t n = singles_.empty() ? 0 : 1;
        for (const auto& block : blocks_) {
            n = (std::max)(n, block.ids.size());
        }
        return n;
    }

    // Уточняем только невязки округления в физических единицах. При вычитании
    // почти равных полей их исходный масштаб может исчезнуть из результата.
    // Этот порог разрешает поправку, но не заменяет строгую проверку в finalize.
    void refine_gaussian(const Observations& points, Values& field, const Values& trend, double mean,
                         double scale, Values& x, GenerationDiagnostics* report) const {
        const auto needs_correction = [&](std::size_t id) {
            const auto& p = points[id];
            const double error = std::abs(p.evaluate(field) - p.target);
            if (error <= p.tolerance(field, p.target)) {
                return false;
            }
            const double base = trend.empty() ? std::abs(mean) : p.interpolation_scale(trend, p.target);
            const double magnitude = (std::max)({base, scale, p.interpolation_scale(field, p.target)});
            // При потере более половины значащих цифр уточнение ненадёжно.
            if (!(error <= std::sqrt(std::numeric_limits<double>::epsilon()) * magnitude)) {
                throw std::runtime_error("GRFS: Слишком большая невязка кригинга для численного уточнения");
            }
            return true;
        };
        const BoundConstraints unbounded(nullptr);
        for (auto id : singles_) {
            if (needs_correction(id)) {
                unbounded.bind_one(points[id], points[id].target, field, false, report);
            }
        }
        for (const auto& block : blocks_) {
            bool refine = false;
            for (auto id : block.ids) {
                refine |= needs_correction(id);
            }
            if (!refine) {
                continue;
            }
            x.clear();
            x.reserve(block.nodes.size());
            for (auto node : block.nodes) {
                x.push_back(field[node]);
            }
            Vector z(eigen_size(block.ids.size()));
            for (std::size_t i = 0; i < block.ids.size(); ++i) {
                z[static_cast<Eigen::Index>(i)] = block.rows[i].target;
            }
            // У квадратной невырожденной H система Hx = 0 имеет единственное
            // решение. Получаем его точно, не оставляя следов вычитания.
            if (block.nodes.size() == block.ids.size() && z.isZero(0.)) {
                std::fill(x.begin(), x.end(), 0.);
            } else {
                block.correct(z, x, 2, report);
            }
            if (!as_vector(x).allFinite()) {
                throw std::overflow_error("GRFS: Переполнение при уточнении контрольных точек");
            }
            for (const auto& row : block.rows) {
                if (row.count == 1) {
                    x[row.nodes[0].index] = row.target;
                }
            }
            for (std::size_t i = 0; i < x.size(); ++i) {
                field[block.nodes[i]] = x[i];
            }
        }
    }

    void apply(const Observations& points, const Values& targets, Values& field, Values& x,
               const ScoreTransform* transform = nullptr, GenerationDiagnostics* report = nullptr) const {
        const BoundConstraints bounds(transform);
        const bool refine = transform != nullptr;
        for (auto id : singles_) {
            bounds.bind_one(points[id], targets[id], field, refine, report);
        }
        for (const auto& block : blocks_) {
            x.clear();
            x.reserve(block.nodes.size());
            for (auto node : block.nodes) {
                x.push_back(field[node]);
            }
            block.project(targets, x, bounds, refine, report);
            for (std::size_t i = 0; i < x.size(); ++i) {
                field[block.nodes[i]] = x[i];
            }
        }
    }
};

// 8. Локальный кригинг. Рабочие массивы принадлежат одному вызову generate().
template <class Search> class LocalKriging {
    std::optional<Search> search_{std::in_place};
    neighbor_search::Query query_;
    Kriging kriging_;
    KernelTable C_;
    std::optional<Anisotropy> metric_;
    double x0_;
    double y0_;
    Indices wide_ids_;
    std::vector<std::uint16_t> short_ids_;
    Values cached_weights_;

    neighbor_search::Position<2> position(double x, double y) const {
        if (!metric_) {
            return {x, y};
        }
        const auto uv = metric_->normalized(x - x0_, y - y0_);
        require(uv.allFinite(), "GRFS: Переполнение координат поиска");
        return {uv.x(), uv.y()};
    }

    // Для каждой пары соседей храним одно значение ковариации в нижнем треугольнике.
    static std::size_t index(std::size_t i, std::size_t j) { return i * (i + 1) / 2 + j; }

    static void reset(LocalBuffers& work, std::size_t n) {
        // Размер резервируем по числу реальных соседей. Пары от предыдущей
        // сетки не используются, так как первый набор всегда факторизуется заново.
        work.found.reserve(n);
        work.selected_ids.reserve(n);
        work.factored_ids.reserve(n);
        work.factored_ids.clear();
        work.old_index.resize(n);
        work.pair_covariance.resize(index(n, 0));
        work.next_pairs.resize(work.pair_covariance.size());
    }

    static void match_points(LocalBuffers& work) {
        const auto& selected_ids = work.selected_ids;
        const auto& factored_ids = work.factored_ids;
        std::size_t j = 0;
        for (std::size_t i = 0; i < selected_ids.size(); ++i) {
            while (j < factored_ids.size() && factored_ids[j] < selected_ids[i]) {
                ++j;
            }
            work.old_index[i] =
                j < factored_ids.size() && factored_ids[j] == selected_ids[i] ? j : selected_ids.size();
        }
    }

    // Заново вычисляем ковариации только для пар с новыми точками.
    static void factor(LocalBuffers& work, KrigingSystem& K, const Observations& points, const KernelTable& C,
                       Kriging kriging) {
        match_points(work);
        auto& selected_ids = work.selected_ids;
        const auto n = selected_ids.size();
        K.prepare(
            n,
            [&](std::size_t i, std::size_t j) {
                const auto a = work.old_index[i];
                const auto b = work.old_index[j];
                auto& value = work.next_pairs[index(i, j)];
                value = a < n && b < n ? work.pair_covariance[index(a, b)]
                                       : C.covariance(points[selected_ids[i]], points[selected_ids[j]]);
                return value;
            },
            kriging);
        work.pair_covariance.swap(work.next_pairs);
        work.factored_ids.swap(selected_ids);
    }

    bool select(double x, double y, std::size_t count, LocalBuffers& work) const {
        auto& selected_ids = work.selected_ids;
        const auto target = position(x, y);
        if constexpr (std::is_same_v<Search, DefaultSearch>) {
            search_->nearest_indices(target, query_, work.found, selected_ids);
        } else {
            work.found.clear();
            search_->nearest(target, query_, work.found);
            selected_ids.resize(work.found.size());
            std::transform(work.found.begin(), work.found.end(), selected_ids.begin(),
                           [](const auto& c) { return c.second; });
        }
        // Сортировка сохраняет порядок индексов в старом и новом треугольниках матрицы.
        std::sort(selected_ids.begin(), selected_ids.end());
        if constexpr (!std::is_same_v<Search, DefaultSearch>) {
            require(selected_ids.size() == query_.count && !selected_ids.empty() &&
                        selected_ids.back() < count &&
                        std::adjacent_find(selected_ids.begin(), selected_ids.end()) == selected_ids.end(),
                    "GRFS: Внешний поиск вернул неверный набор соседей");
        }
        return selected_ids != work.factored_ids;
    }

    template <class Visit>
    void traverse(const Grid& grid, const KernelTable& C, const Observations& points, LocalBuffers& work,
                  Visit visit) const {
        reset(work, query_.count);
        KrigingSystem K;
        for (std::size_t j = 0; j < grid.ny; ++j) {
            const double y = std::fma(static_cast<double>(j), grid.dy, grid.y0);
            for (std::size_t i = 0; i < grid.nx; ++i) {
                const double x = std::fma(static_cast<double>(i), grid.dx, grid.x0);
                const bool changed = select(x, y, points.size(), work);
                if (changed) {
                    factor(work, K, points, C, kriging_);
                }
                visit(i, j, work.factored_ids, K, changed);
            }
        }
    }

    template <class Id>
    void cache_weights(const Grid& grid, const KernelTable& C, const Observations& points,
                       std::vector<Id>& cache) {
        const auto count = grid.nx * grid.ny;
        const auto n = query_.count;
        cache.reserve(count * n);
        cached_weights_.reserve(count * n);
        Vector weights(eigen_size(n));
        LocalBuffers work;
        traverse(grid, C, points, work,
                 [&](auto x, auto y, const Indices& ids, const KrigingSystem& K, bool) {
                     for (std::size_t k = 0; k < n; ++k) {
                         weights[static_cast<Eigen::Index>(k)] = C.covariance(x, y, points[ids[k]]);
                     }
                     K.solve_weights(weights);
                     // Тип Id выбран до обхода по верхней границе индекса.
                     for (auto id : ids) {
                         cache.push_back(static_cast<Id>(id));
                     }
                     cached_weights_.insert(cached_weights_.end(), weights.data(), weights.data() + n);
                 });
    }

    template <class Id>
    void apply_cache(const std::vector<Id>& cache, const Vector& residuals, Values& field) const {
        std::size_t i = 0;
        for (auto& value : field) {
            double correction = 0.;
            for (std::size_t k = 0; k < query_.count; ++k, ++i) {
                correction += cached_weights_[i] * residuals[static_cast<Eigen::Index>(cache[i])];
            }
            value += correction;
        }
    }

public:
    LocalKriging(const Grid& grid, KernelTable&& C, const Observations& points, const Covariance& covariance,
                 const Options& opt)
        : query_{opt.max_neighbors, std::numeric_limits<double>::infinity(), opt.approximate_search},
          kriging_(opt.kriging), x0_(grid.x0), y0_(grid.y0) {
        Cholesky::check_size(query_.count);
        if (opt.search_structure) {
            metric_.emplace(covariance.structures[*opt.search_structure]);
        }
        for (std::size_t i = 0; i < points.size(); ++i) {
            search_->add(position(points[i].x, points[i].y), i, true);
        }
        search_->build();
        if (!opt.cache_local_weights) {
            C_ = std::move(C);
        } else if (can_use_short_ids(points.size())) {
            cache_weights(grid, C, points, short_ids_);
        } else {
            cache_weights(grid, C, points, wide_ids_);
        }
        if (opt.cache_local_weights) {
            search_.reset(); // Веса и индексы уже определены.
        }
    }

    void correct(const Grid& grid, const Observations& points, const Vector& residuals, Values& field,
                 LocalBuffers& work) const {
        if (!short_ids_.empty()) {
            return apply_cache(short_ids_, residuals, field);
        }
        if (!wide_ids_.empty()) {
            return apply_cache(wide_ids_, residuals, field);
        }
        const auto n = query_.count;
        const auto& C = C_;
        auto& alpha = work.alpha;
        alpha.resize(eigen_size(n));
        double offset = 0.;
        traverse(grid, C, points, work,
                 [&](auto x, auto y, const Indices& ids, const KrigingSystem& K, bool changed) {
                     if (changed) {
                         for (std::size_t k = 0; k < n; ++k) {
                             alpha[static_cast<Eigen::Index>(k)] =
                                 residuals[static_cast<Eigen::Index>(ids[k])];
                         }
                         offset = K.solve_residuals(alpha);
                     }
                     double correction = offset;
                     for (std::size_t k = 0; k < n; ++k) {
                         correction +=
                             alpha[static_cast<Eigen::Index>(k)] * C.covariance(x, y, points[ids[k]]);
                     }
                     field[y * grid.nx + x] += correction;
                 });
    }
};

// 9. Глобальный кригинг. Для короткой сферической модели готовим прямую поправку.
class GlobalKriging {
    KrigingSystem K_;
    std::size_t rx_ = 0;
    std::size_t ry_ = 0;
    std::size_t width_ = 0;
    Values stencil_;

public:
    bool direct() const noexcept { return !stencil_.empty(); }
    std::size_t stencil_nodes() const noexcept { return stencil_.size(); }

    void prepare(const Grid& g, const Observations& points, const Model& model, const Spectral& spectral,
                 const KernelTable& C, Kriging type) {
        K_.prepare(
            points.size(), [&](std::size_t i, std::size_t j) { return C.covariance(points[i], points[j]); },
            type);
        if (!model.compact || spectral.clipped()) {
            return;
        }
        rx_ = (std::min)(model.radius_x, g.nx - 1);
        ry_ = (std::min)(model.radius_y, g.ny - 1);
        if (spectral.nx() - g.nx < rx_ || spectral.ny() - g.ny < ry_) {
            return;
        }
        width_ = 2 * rx_ + 1;
        const auto height = 2 * ry_ + 1;
        std::size_t sources = 0;
        for (const auto& p : points) {
            sources += p.count;
        }
        const double m = static_cast<double>(spectral.nx() * spectral.ny());
        const double area = static_cast<double>(width_) * static_cast<double>(height);
        if (area > m || static_cast<double>(sources) * area > m * (1. + std::log2(m)) ||
            width_ > stencil_.max_size() / height) {
            return;
        }
        stencil_.reserve(width_ * height);
        const auto rx = static_cast<std::ptrdiff_t>(rx_);
        const auto ry = static_cast<std::ptrdiff_t>(ry_);
        for (auto y = -ry; y <= ry; ++y) {
            for (auto x = -rx; x <= rx; ++x) {
                stencil_.push_back(C.correlation(x, y));
            }
        }
    }

    // Решаем K α = r с учётом типа кригинга. Затем x ← x + C Hᵀ α + offset.
    void correct(const Grid& g, const Spectral& spectral, const ObservationOperator& H, Vector& alpha,
                 Values& x, Workspace& work) const {
        const double offset = K_.solve_residuals(alpha);
        if (direct()) {
            H.scatter(alpha, [&](const SupportNode& node, double value) { add_node(g, node, value, x); });
        } else {
            spectral.add_correction(x, H, alpha, work);
        }
        if (offset != 0.) {
            as_vector(x).array() += offset;
        }
    }

private:
    void add_node(const Grid& g, const SupportNode& node, double weight, Values& field) const {
        const auto x0 = node.x > rx_ ? node.x - rx_ : 0;
        const auto y0 = node.y > ry_ ? node.y - ry_ : 0;
        const auto x1 = (std::min)(node.x + rx_, g.nx - 1);
        const auto y1 = (std::min)(node.y + ry_, g.ny - 1);
        const auto rows = eigen_size(y1 - y0 + 1);
        const auto cols = eigen_size(x1 - x0 + 1);
        const Eigen::Map<const Raster> kernel(stencil_.data(), eigen_size(2 * ry_ + 1), eigen_size(width_));
        as_grid(field, g.nx, g.ny).block(eigen_size(y0), eigen_size(x0), rows, cols) +=
            weight * kernel.block(eigen_size(y0 + ry_ - node.y), eigen_size(x0 + rx_ - node.x), rows, cols);
    }
};

inline std::size_t product_bytes(std::size_t n, std::size_t width) {
    if (width && n > (std::numeric_limits<std::size_t>::max)() / width) {
        throw std::length_error("GRFS: Переполнение при расчёте памяти массива");
    }
    return n * width;
}

inline std::size_t sum_bytes(std::initializer_list<std::size_t> terms) {
    std::size_t total = 0;
    for (auto bytes : terms) {
        if (bytes > (std::numeric_limits<std::size_t>::max)() - total) {
            throw std::length_error("GRFS: Переполнение при расчёте суммарной памяти");
        }
        total += bytes;
    }
    return total;
}

// M = mx·my узлов расширенного поля, F = (mx/2+1)·my комплексных частот.
// При подготовке одновременно живут таблица ковариаций, спектр и амплитуды.
// После нормировки комплексный спектр освобождается до построения кригинга.
inline MemoryEstimate memory_estimate(const Grid& grid, const PreparationInfo& info, const Diagnostics& diag,
                                      const Options& opt, bool has_trend, std::size_t stencil_nodes) {
    const auto mx = info.embedding_nx;
    const auto my = info.embedding_ny;
    const auto count = info.control_points;
    const auto data = product_bytes(grid.nx * grid.ny, sizeof(double));
    const auto table = product_bytes(product_bytes(mx, my), sizeof(double));
    const auto frequencies = product_bytes(mx / 2 + 1, my);
    const auto spectrum = product_bytes(frequencies, sizeof(std::complex<double>));
    const auto amplitudes = product_bytes(frequencies, sizeof(double));
    const auto samples = product_bytes(count, sizeof(double));
    const auto physical = opt.distribution == Distribution::gaussian ? 0 : samples;
    const auto base = sum_bytes({has_trend ? data : 0, product_bytes(count, sizeof(Constraint)), physical,
                                 mx ? samples : 0, amplitudes});

    const bool global = diag.correction == Correction::direct || diag.correction == Correction::fft;
    const bool cached = diag.correction == Correction::cached;
    const bool local = diag.correction == Correction::local;
    const auto k = diag.neighbors;
    const auto matrix = product_bytes(product_bytes(k, k), sizeof(double));
    const auto vector = product_bytes(k, sizeof(double));
    const auto system = sum_bytes({matrix, vector, opt.kriging == Kriging::ordinary ? vector : 0});
    // Два нижних треугольника, индексы и список кандидатов локального поиска.
    const auto neighborhood =
        sum_bytes({system, matrix, vector, vector,
                   product_bytes(k, 3 * sizeof(std::size_t) + sizeof(neighbor_search::Candidate))});
    const auto stencil = product_bytes(stencil_nodes, sizeof(double));
    const auto prepared =
        sum_bytes({base, diag.cache_bytes, global ? system : 0, local ? table : 0, stencil});
    const auto fft_peak = sum_bytes({base, table, spectrum});
    const auto kriging_peak = sum_bytes({prepared, local ? 0 : table, cached ? neighborhood : 0});
    const auto rows = diag.correction == Correction::fft ? table
                      : mx == grid.nx                    ? 0
                                      : product_bytes(product_bytes(mx, grid.ny), sizeof(double));
    const auto generation = sum_bytes({data, rows, spectrum, mx ? samples : 0, local ? neighborhood : 0});
    return {mx, my, diag.cache_bytes, prepared, (std::max)(fft_peak, kriging_peak), generation};
}

inline bool use_local(const Options& options, std::size_t count) noexcept {
    return options.search_mode == SearchMode::local && options.max_neighbors < count;
}

// Один подготовленный план можно использовать для всех реализаций с теми же данными.
template <class Search> class FieldPlan {
    std::optional<Spectral> spectral_;
    Diagnostics diagnostics_;
    std::optional<double> constant_;
    GlobalKriging global_;
    std::optional<LocalKriging<Search>> local_;
    Projection projection_;
    double scale_;

public:
    FieldPlan(const Grid& grid, const Covariance& covariance, const Observations& points,
              const Values& detrended, const std::optional<ScoreTransform>& transform, const Options& options,
              bool has_trend) {
        const Model model(grid, covariance);
        scale_ = std::sqrt(model.sill);
        if (options.search_structure) {
            require(*options.search_structure < covariance.structures.size(),
                    "GRFS: Неверный номер структуры анизотропии поиска");
        }
        if (transform) {
            constant_ = transform->constant();
        }
        const bool local = !constant_ && use_local(options, points.size());
        diagnostics_.local_approximation = local;
        diagnostics_.approximate_search = local && options.approximate_search;
        diagnostics_.periodic = !constant_ && options.simulation_extent_factor == 0.;
        diagnostics_.ignored_local_options =
            !local && (options.search_mode == SearchMode::local || options.search_structure ||
                       options.cache_local_weights || options.approximate_search);
        const bool normal = options.distribution == Distribution::normal;
        diagnostics_.ignored_distribution_options =
            (!normal && options.estimate_normal) ||
            ((!normal || options.estimate_normal) && options.standard_deviation != 1.);
        diagnostics_.ignored_mean =
            options.mean &&
            (normal ? options.estimate_normal
                    : (transform || has_trend || (options.kriging == Kriging::ordinary && !points.empty())));
        if (constant_) {
            diagnostics_.memory =
                memory_estimate(grid, info(points.size()), diagnostics_, options, has_trend, 0);
            return;
        }

        diagnostics_.cache_bytes = cache_size_bytes(grid, points.size(), options);
        if (diagnostics_.cache_bytes > options.max_cache_bytes) {
            throw std::length_error("GRFS: Кэш кригинга превышает лимит max_cache_bytes, требуется байт: " +
                                    std::to_string(diagnostics_.cache_bytes));
        }
        projection_.prepare(grid, points, detrended, transform);
        diagnostics_.largest_group = projection_.largest_group();

        KernelTable C;
        spectral_.emplace(grid, model, options, C);
        diagnostics_.clipped_fraction = spectral_->clipped_fraction();
        diagnostics_.fft_fallback = spectral_->fallback();
        diagnostics_.periodic_aliasing_possible = spectral_->periodic_aliasing_possible(model);
        if (local) {
            local_.emplace(grid, std::move(C), points, covariance, options);
            diagnostics_.correction = options.cache_local_weights ? Correction::cached : Correction::local;
            diagnostics_.neighbors = options.max_neighbors;
        } else if (!points.empty()) {
            global_.prepare(grid, points, model, *spectral_, C, options.kriging);
            diagnostics_.correction = global_.direct() ? Correction::direct : Correction::fft;
            diagnostics_.neighbors = points.size();
        }
        diagnostics_.memory = memory_estimate(grid, info(points.size()), diagnostics_, options, has_trend,
                                              global_.stencil_nodes());
    }

    double scale() const noexcept { return scale_; }
    const Diagnostics& diagnostics() const noexcept { return diagnostics_; }
    PreparationInfo info(std::size_t count) const noexcept {
        return {spectral_ ? spectral_->nx() : 0, spectral_ ? spectral_->ny() : 0, count, global_.direct()};
    }

    bool constant() const noexcept { return constant_.has_value(); }

    // x — поле узлов, z — наблюдения в той же гауссовой шкале.
    Values generate(const Grid& grid, const Observations& points, const Values& z, std::uint64_t seed,
                    Workspace& work) const {
        if (constant_) {
            return Values(grid.nx * grid.ny, *constant_);
        }
        auto x = spectral_->sample(seed, work);
        if (points.empty()) {
            return x;
        }

        const ObservationOperator H{points};
        auto& residuals = work.residuals;
        H.residuals(z, x, residuals);
        if (!residuals.allFinite()) {
            throw std::overflow_error("GRFS: Переполнение при расчёте невязки z − Hx");
        }
        if (local_) {
            local_->correct(grid, points, residuals, x, work.local);
        } else {
            global_.correct(grid, *spectral_, H, residuals, x, work);
        }
        return x;
    }

    // Локальные окрестности соседних узлов различаются. Межузловые
    // ограничения восстанавливаем для всей группы в одной гауссовой шкале.
    void project_local(const Observations& points, const Values& z, Values& x, Workspace& work,
                       GenerationDiagnostics* report) const {
        if (local_) {
            projection_.apply(points, z, x, work.projection_nodes, nullptr, report);
        }
    }

    void restore_observations(const Observations& points, const Values& detrended, Values& field,
                              const ScoreTransform& transform, Workspace& work,
                              GenerationDiagnostics* report) const {
        for (std::size_t i = 0; i < points.size(); ++i) {
            if (points[i].count == 1) {
                field[points[i].nodes[0].index] = detrended[i];
            }
        }
        projection_.apply(points, detrended, field, work.projection_nodes, &transform, report);
    }

    // Восстанавливаем абсолютные значения узлов после операций с большим масштабом.
    // Затем проверяем все уравнения, включая межузловые точки с общими опорами.
    void finalize(const Observations& points, Values& field, const Values& trend, double mean, bool gaussian,
                  Workspace& work, GenerationDiagnostics* report) const {
        const bool uniform = constant() && trend.empty();
        const bool finite = uniform ? std::isfinite(field.front()) : as_vector(field).allFinite();
        if (!finite) {
            throw std::overflow_error("GRFS: Переполнение при расчёте отметки поверхности");
        }
        for (const auto& p : points) {
            if (p.count == 1) {
                field[p.nodes[0].index] = p.target;
            }
        }
        if (gaussian) {
            projection_.refine_gaussian(points, field, trend, mean, scale_, work.projection_nodes, report);
        }
        for (const auto& p : points) {
            // При полном взаимном погашении слагаемых остаток уточнения имеет
            // второй порядок по epsilon относительно исходного масштаба поля.
            const double resolution = gaussian ? std::numeric_limits<double>::epsilon() * scale_ : 0.;
            const double tolerance = p.tolerance(field, p.target, resolution);
            const double error = std::abs(p.evaluate(field) - p.target);
            if (!(std::isfinite(error) && error <= tolerance)) {
                std::ostringstream message;
                message.precision(std::numeric_limits<double>::max_digits10);
                message << "GRFS: Ошибка привязки при X=" << p.x << ", Y=" << p.y << ", невязка " << error
                        << ", допуск " << tolerance;
                throw std::runtime_error(message.str());
            }
            if (report) {
                report->max_binding_error = (std::max)(report->max_binding_error, error);
            }
        }
    }
};

inline double observation_mean(const Observations& points) {
    const auto mean =
        gaussian_surface::marginal::compensated_mean(points, [](const Constraint& p) { return p.target; });
    return static_cast<double>(mean);
}

template <class Search> class PreparedData {
    Grid grid_;
    Values trend_;
    Observations points_;
    Values detrended_values_; // Остатки до перевода в нормальную шкалу, только при преобразовании.
    Values score_targets_;    // Наблюдения z в гауссовой шкале кригинга.
    std::optional<ScoreTransform> transform_;
    FieldPlan<Search> plan_;
    double mean_;

    void prepare_targets(const Options& opt) {
        if (!transform_ && trend_.empty() && !points_.empty() &&
            (!opt.mean || opt.kriging == Kriging::ordinary)) {
            mean_ = observation_mean(points_);
        }
        score_targets_.reserve(points_.size());
        for (std::size_t i = 0; i < points_.size(); ++i) {
            const double z = transform_ ? transform_->forward(detrended_values_[i])
                                        : points_[i].residual(trend_, mean_) / plan_.scale();
            if (!std::isfinite(z)) {
                throw std::overflow_error("GRFS: Переполнение при стандартизации отметки поверхности");
            }
            score_targets_.push_back(z);
        }
    }

    // Запоминаем до четырёх опор на наблюдение без копии поля.
    void save_support(const Values& x, Workspace& work) const {
        work.support_before.clear();
        const double scale = transform_ ? 1. : plan_.scale();
        const double offset = transform_ ? 0. : mean_;
        for (const auto& p : points_) {
            for (const auto& node : p) {
                const auto i = node.index;
                const double base = trend_.empty() ? offset : trend_[i];
                work.support_before.push_back(scale * x[i] + base);
            }
        }
    }

    void restore_values(Values& field) const {
        if (!transform_) {
            if (trend_.empty() && mean_ == 0. && plan_.scale() == 1.) {
                return;
            }
            auto values = as_vector(field);
            if (trend_.empty()) {
                values.array() = plan_.scale() * values.array() + mean_;
            } else {
                values = plan_.scale() * values + as_vector(trend_);
            }
            return;
        }
        for (double& value : field) {
            if (!std::isfinite(value)) {
                throw std::overflow_error("GRFS: Переполнение при расчёте нормализованного значения");
            }
            value = transform_->inverse(value);
            if (!std::isfinite(value)) {
                throw std::overflow_error("GRFS: Переполнение при обратном преобразовании поля");
            }
        }
    }

public:
    PreparedData(Grid grid, const Covariance& covariance, const std::vector<Point>& points, Values trend,
                 const Options& options)
        : grid_(validate_grid(grid, options, trend)), trend_(std::move(trend)),
          points_(prepare_points(grid_, points, options.max_control_points)),
          detrended_values_(options.distribution == Distribution::gaussian ? Values{}
                                                                           : quantities(points_, trend_)),
          transform_(options.distribution == Distribution::gaussian
                         ? std::nullopt
                         : std::make_optional<ScoreTransform>(options, detrended_values_,
                                                              residual_errors(points_, trend_))),
          plan_(grid_, covariance, points_, detrended_values_, transform_, options, !trend_.empty()),
          mean_(options.mean.value_or(0.)) {
        if (!plan_.constant()) {
            prepare_targets(options);
        }
    }

    PreparationInfo info() const noexcept { return plan_.info(points_.size()); }
    Diagnostics diagnostics() const noexcept { return plan_.diagnostics(); }

    Values generate(std::uint64_t seed, Workspace& work, GenerationDiagnostics* report) const {
        auto x = plan_.generate(grid_, points_, score_targets_, seed, work);
        // Измеряем поправку после кригинга. Для нелинейного распределения
        // физические величины доступны только после обратного преобразования.
        if (report && !transform_) {
            save_support(x, work);
        }
        plan_.project_local(points_, score_targets_, x, work, transform_ ? nullptr : report);
        if (!plan_.constant()) {
            restore_values(x);
        }
        if (transform_) {
            if (report) {
                save_support(x, work);
            }
            if (!plan_.constant()) {
                plan_.restore_observations(points_, detrended_values_, x, *transform_, work, report);
            }
            if (!trend_.empty()) {
                as_vector(x) += as_vector(trend_);
            }
        }
        plan_.finalize(points_, x, trend_, mean_, !transform_, work, report);
        if (report) {
            std::size_t pos = 0;
            for (const auto& p : points_) {
                for (const auto& node : p) {
                    const double change = std::abs(x[node.index] - work.support_before[pos++]);
                    report->max_binding_correction = (std::max)(report->max_binding_correction, change);
                }
            }
        }
        return x;
    }
};

} // namespace detail

// 10. Предварительная оценка без выделения сетки и преобразования FFT.
// Укажите число уникальных точек (после слияния дубликатов) и наличие тренда.
// Предполагаем неконстантное поле, начальный размер FFT и свёртку для global.
// При отрицательном спектре сетка может вырасти, а прямое суммирование меняет
// состав буферов. После подготовки используйте diagnostics().memory.
[[nodiscard]] inline MemoryEstimate estimate_memory(const Grid& grid, const Covariance& covariance,
                                                    std::size_t unique_points, const Options& options = {},
                                                    bool has_trend = false) {
    detail::validate_grid(grid, options, {});
    if (unique_points > options.max_control_points) {
        throw std::length_error("GRFS: Число точек превышает max_control_points");
    }
    const detail::Model model(grid, covariance);
    const auto nx = detail::FftGrid::initial_length(grid.nx, model.compact, model.radius_x, options);
    const auto ny = detail::FftGrid::initial_length(grid.ny, model.compact, model.radius_y, options);
    if (nx > options.max_embedding_nodes / ny) {
        throw std::length_error("GRFS: Начальная сетка FFT превышает max_embedding_nodes");
    }
    Diagnostics diag;
    diag.cache_bytes = cache_size_bytes(grid, unique_points, options);
    if (detail::use_local(options, unique_points)) {
        diag.correction = options.cache_local_weights ? Correction::cached : Correction::local;
        diag.neighbors = options.max_neighbors;
    } else if (unique_points) {
        diag.correction = Correction::fft;
        diag.neighbors = unique_points;
    }
    return detail::memory_estimate(grid, {nx, ny, unique_points, false}, diag, options, has_trend, 0);
}

// 11. Статистика наблюдений и генерация поверхностей.
// Оценка распределения по уникальным наблюдениям или остаткам от тренда.
// Неверные данные вызывают invalid_argument, превышение лимитов — length_error.
[[nodiscard]] inline Statistics estimate_statistics(const Grid& grid, const std::vector<Point>& points,
                                                    const std::vector<double>& trend = {},
                                                    const Options& options = {}) {
    detail::validate_grid(grid, options, trend);
    const auto data = detail::prepare_points(grid, points, options.max_control_points);
    return gaussian_surface::marginal::statistics(detail::quantities(data, trend));
}

inline namespace compact {

// Публичные имена доступны также как surface_grfs::compact::... для
// существующих клиентов. Новая логика находится только в detail.
using surface_grfs::estimate_memory;
using surface_grfs::GenerationDiagnostics;
using surface_grfs::MemoryEstimate;

using surface_grfs::cache_size_bytes;
using surface_grfs::Correction;
using surface_grfs::Covariance;
using surface_grfs::DefaultSearch;
using surface_grfs::Diagnostics;
using surface_grfs::Distribution;
using surface_grfs::estimate_statistics;
using surface_grfs::Grid;
using surface_grfs::Kernel;
using surface_grfs::Kriging;
using surface_grfs::Options;
using surface_grfs::Point;
using surface_grfs::PreparationInfo;
using surface_grfs::SearchMode;
using surface_grfs::snap_to_edge;
using surface_grfs::Statistics;
using surface_grfs::Structure;
using surface_grfs::Workspace;

// Неизменяемый план делят все копии симулятора, копирование и перемещение O(1).
// Данные trend передаются по значению. std::move позволяет отдать их без копии.
// Конструктор проверяет геометрию, ковариацию и ограничения (invalid_argument,
// length_error), готовит спектр и решатели (runtime_error при численном отказе).
// Для P глобальных наблюдений затраты на разложение O(P³), память O(P²).
template <class Search = DefaultSearch> class BasicSimulator {
    using Prepared = detail::PreparedData<Search>;
    std::shared_ptr<const Prepared> prepared_;

    const Prepared& data() const {
        if (!prepared_) {
            throw std::logic_error("GRFS: Генерация после перемещения симулятора");
        }
        return *prepared_;
    }

public:
    BasicSimulator(Grid grid, const Covariance& covariance, const std::vector<Point>& points = {},
                   std::vector<double> trend = {}, Options options = {})
        : prepared_(std::make_shared<const Prepared>(grid, covariance, points, std::move(trend), options)) {}

    // После перемещения методы доступа возвращают пустую статистику.
    [[nodiscard]] PreparationInfo info() const noexcept {
        return prepared_ ? prepared_->info() : PreparationInfo{};
    }

    [[nodiscard]] Diagnostics diagnostics() const noexcept {
        return prepared_ ? prepared_->diagnostics() : Diagnostics{};
    }

    // Независимое поле в исходных единицах. Одинаковый seed воспроизводится
    // в одной сборке и окружении. Основная стоимость FFT — O(M log M).
    // Для одновременных вызовов нужны разные Workspace и GenerationDiagnostics.
    // Ошибка привязки вызывает runtime_error, переполнение — overflow_error.
    [[nodiscard]] std::vector<double> generate(std::uint64_t seed) const {
        Workspace work;
        return generate(seed, work);
    }

    [[nodiscard]] std::vector<double> generate(std::uint64_t seed, Workspace& work) const {
        return data().generate(seed, work, nullptr);
    }

    [[nodiscard]] std::vector<double> generate(std::uint64_t seed, GenerationDiagnostics& report) const {
        Workspace work;
        return generate(seed, work, report);
    }

    // Публикуем показатели только после успешной проверки всех наблюдений.
    [[nodiscard]] std::vector<double> generate(std::uint64_t seed, Workspace& work,
                                               GenerationDiagnostics& report) const {
        GenerationDiagnostics current;
        auto field = data().generate(seed, work, &current);
        report = current;
        return field;
    }
};

using Simulator = BasicSimulator<>;

} // namespace compact
} // namespace surface_grfs
