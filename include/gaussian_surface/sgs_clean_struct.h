#ifndef GAUSSIAN_SURFACE_SGS_H
#define GAUSSIAN_SURFACE_SGS_H

// SGS. Последовательное гауссовское моделирование на сетке. Нужны C++17 и Eigen.
// В разделе 12 выберите функцию запуска. Основной алгоритм собран в Simulation::run()
// в разделе 10. Каждый рассчитанный узел сразу участвует в расчёте следующих.
// Для своего поиска укажите тип в simulate<MySearch> или simulate_surface_cells<MySearch>.
//
//  1–3   Статистика, распределение, сетка, параметры и контрольные значения.
//  4–5   Ковариация и пользовательская таблица преобразования.
//  6–7   Поиск соседей в пределах одной области.
//  8–9   Кригинг и связь с дополнительной картой.
// 10     Подготовка данных, случайный обход и возврат к исходным единицам.
// 11–12  Привязка точек к ячейкам и функции запуска.

#include <Eigen/Cholesky>
#include <Eigen/Core>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <random>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

// ────────────────────────────────────────────────────────────────────────
// 1. Статистика и распределения. Общая часть для SGS и GRFS
// ────────────────────────────────────────────────────────────────────────

#include "surface_statistics.h"
#include "neighbor_search.h"

namespace sgs {

using DefaultSearch = neighbor_search::KdTree<3>;

// ────────────────────────────────────────────────────────────────────────
// 2. Геометрия сетки. Переход от координат к номеру узла
// ────────────────────────────────────────────────────────────────────────

struct Vec3 {
    double x = 0, y = 0, z = 0;
};

namespace detail {

namespace constants = gaussian_surface::constants;
using gaussian_surface::marginal::require;

inline bool finite(Vec3 v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }

inline std::size_t product(std::size_t a, std::size_t b) {
    if (a && b > (std::numeric_limits<std::size_t>::max)() / a)
        throw std::length_error("SGS: Размер превышает предел типа size_t");
    return a * b;
}
} // namespace detail

// origin задаёт координаты первого узла, spacing — шаг по трём осям.
// В плоском массиве сначала меняется X, затем Y, затем Z.
struct Grid {
    std::size_t nx = 1, ny = 1, nz = 1;
    Vec3 origin{};
    Vec3 spacing{1, 1, 1};

    std::size_t size() const {
        detail::require(nx && ny && nz, "SGS: Размеры сетки должны быть положительными");
        return detail::product(detail::product(nx, ny), nz);
    }

    void validate() const {
        (void)size();
        detail::require(detail::finite(origin) && detail::finite(spacing) && spacing.x > 0 &&
                            spacing.y > 0 && spacing.z > 0,
                        "SGS: Координаты начала сетки должны быть конечными, а шаги по осям — конечными и положительными");
        check_axis(nx, origin.x, spacing.x);
        check_axis(ny, origin.y, spacing.y);
        check_axis(nz, origin.z, spacing.z);
    }

    std::size_t index(std::size_t i, std::size_t j, std::size_t k) const {
        (void)size();
        if (i >= nx || j >= ny || k >= nz)
            throw std::out_of_range("SGS: Индекс узла выходит за пределы сетки");
        return linear_index(i, j, k);
    }

    std::size_t cell_at(Vec3 point) const {
        validate();
        return linear_index(cell(point.x, origin.x, spacing.x, nx),
                            cell(point.y, origin.y, spacing.y, ny),
                            cell(point.z, origin.z, spacing.z, nz));
    }

private:
    // На больших координатах шаг может стать меньше точности представления числа.
    static void check_axis(std::size_t count, double first, double step) {
        const double extent = double(count - 1) * step;
        const double last = std::fma(double(count - 1), step, first);
        detail::require(std::isfinite(extent) && std::isfinite(last),
                        "SGS: Переполнение при расчёте координат сетки");
        if (count == 1)
            return;
        const double magnitude = (std::max)(std::fabs(first), std::fabs(last));
        const double resolution = magnitude - std::nextafter(magnitude, 0.0);
        detail::require(last > first && step >= resolution && double(count - 1) < 0x1p52,
                        "SGS: При таких координатах шаг сетки слишком мал, чтобы различить соседние узлы");
    }

    // На середине между узлами выбираем узел с большим индексом.
    static std::size_t cell(double x, double first, double step, std::size_t count) {
        const double coordinate = (x - first) / step;
        double i = std::floor(coordinate);
        if (coordinate - i >= 0.5)
            ++i;
        if (!(i >= 0 && i < double(count)))
            throw std::out_of_range("SGS: Точка находится за пределами сетки");
        return static_cast<std::size_t>(i);
    }

    std::size_t linear_index(std::size_t i, std::size_t j, std::size_t k) const {
        return i + nx * (j + ny * k);
    }
};

// ────────────────────────────────────────────────────────────────────────
// 3. Параметры модели, поиска и входных данных
// ────────────────────────────────────────────────────────────────────────

// Один эллипсоид описывает дальность связи в структуре ковариации.
// Отдельный эллипсоид Options::search задаёт границы поиска соседей.
struct Ellipsoid {
    Vec3 ranges{1, 1, 1};
    double azimuth_deg = 0;
    double dip_deg = 0;
    double roll_deg = 0;
};

enum class Kernel { spherical, exponential, gaussian };

struct Structure {
    Kernel kernel = Kernel::spherical;
    double partial_sill = 1;
    Ellipsoid geometry{};
};

struct Covariance {
    double nugget = 0;
    std::vector<Structure> structures{Structure{}};

    double sill() const;
    double value(Vec3 lag) const;
};

using gaussian_surface::marginal::Distribution;
using gaussian_surface::marginal::Statistics;

enum class Kriging { simple, ordinary };

struct Options {
    std::uint64_t seed = 0;  // Определяет порядок обхода и случайные отклонения.
    Kriging kriging = Kriging::simple;
    double mean = 0;

    Ellipsoid search{{8, 8, 8}, 0, 0, 0};
    std::size_t max_neighbors = 16;

    // На поверхности выбираем распределение отклонений от базы.
    Distribution distribution = Distribution::gaussian;
    double standard_deviation = 1.;
    bool estimate_normal = false;
    std::optional<double> minimum, maximum;
    bool minimum_relative = false, maximum_relative = false;

    // Связь со второй картой в тех же узлах.
    bool colocated_cokriging = false;
    double correlation_coefficient = 0.8;
    bool estimate_correlation = false;

    // Обработано и всего свободных активных ячеек. До 200 синхронных вызовов за расчёт.
    // Исключение из обработчика прерывает расчёт. При пустом маршруте вызовов нет.
    std::function<void(std::size_t, std::size_t)> progress{};
};

// Номер ячейки в плоском массиве и точное значение в ней.
struct CellData {
    std::size_t cell;
    double value;
};

// Сетка поверхности по координатам первого узла и шагам.
struct SurfaceGrid {
    std::size_t nx, ny;
    double x0, y0, dx, dy;
};

// Сетка по внешним границам ячеек. Узлы моделирования находятся в их центрах.
struct SurfaceCellGrid {
    std::size_t nx, ny;
    double minx, maxx, miny, maxy;
};

struct SurfacePoint {
    double x, y, value;
    double weight = 1;  // Влияет на среднее по точкам одной ячейки. Нулевой вес исключает точку.
};

namespace detail {

// ────────────────────────────────────────────────────────────────────────
// 4. Эллипсоид и ковариация. Зависимость значений от расстояния и направления
// ────────────────────────────────────────────────────────────────────────

using Vector = Eigen::Vector3d;

inline Vector to_eigen(Vec3 v) { return {v.x, v.y, v.z}; }

inline double squared_length(const Vector& v) {
    return v.head<2>().squaredNorm() + v.z() * v.z();
}

class Frame {
    Eigen::Matrix3d axes_;
    Vector ranges_;

public:
    explicit Frame(const Ellipsoid& e) : ranges_(to_eigen(e.ranges)) {
        require(ranges_.allFinite() && ranges_.minCoeff() > 0 &&
                    std::isfinite(e.azimuth_deg) && std::isfinite(e.dip_deg) && std::isfinite(e.roll_deg),
                "SGS: Неверно заданы полуоси или углы поворота эллипсоида");
        set_axes(e);
    }

    // После поворота и деления на полуоси эллипсоид превращается в единичный шар.
    Vector normalize(const Vector& lag) const {
        const Vector local = axes_.col(0) * lag.x() + axes_.col(1) * lag.y() + axes_.col(2) * lag.z();
        return local.cwiseQuotient(ranges_);
    }

    Vector bounds() const {
        return (axes_.cwiseAbs().transpose() * ranges_).cwiseMin(ranges_.maxCoeff());
    }

private:
    static double radians(double degrees) {
        return std::remainder(degrees, 360.0) * constants::radians_per_degree;
    }

    // Азимут отсчитывается от оси Y к X. Затем учитываем наклон и поворот вокруг главной оси.
    void set_axes(const Ellipsoid& e) {
        const double az = radians(e.azimuth_deg);
        const double dip = radians(e.dip_deg);
        const double roll = radians(e.roll_deg);
        const double sa = std::sin(az), ca = std::cos(az);
        const double sd = std::sin(dip), cd = std::cos(dip);
        const double sr = std::sin(roll), cr = std::cos(roll);
        axes_ << sa * cd, ca * cd, -sd,
                 -ca * cr + sa * sd * sr, sa * cr + ca * sd * sr, cd * sr,
                 ca * sr + sa * sd * cr, -sa * sr + ca * sd * cr, cd * cr;
    }
};

class Model {
    struct Term {
        Kernel kernel;
        double fraction;
        Frame frame;
    };
    std::vector<Term> terms_;

public:
    double sill;

    explicit Model(const Covariance& model) : sill(model.nugget) {
        require(std::isfinite(sill) && sill >= 0, "SGS: Неверно задан эффект самородка");
        for (const auto& structure : model.structures)
            add_structure(structure);
        normalize_weights();
    }

    double correlation(const Vector& lag) const {
        if ((lag.array() == 0).all()) return 1.;
        double result = 0.;
        for (const auto& term : terms_) {
            const double r2 = squared_length(term.frame.normalize(lag));
            if (std::isnan(r2))
                throw std::overflow_error("SGS: Переполнение при преобразовании координат для расчёта ковариации");
            result += term.fraction * kernel_value(term.kernel, r2);
        }
        return result;
    }

private:
    void add_structure(const Structure& s) {
        require(std::isfinite(s.partial_sill) && s.partial_sill >= 0,
                "SGS: Неверно задан вклад структуры в дисперсию");
        require(s.kernel == Kernel::spherical || s.kernel == Kernel::gaussian || s.kernel == Kernel::exponential,
                "SGS: Неизвестный тип ядра ковариации");
        terms_.push_back({s.kernel, s.partial_sill, Frame(s.geometry)});
        sill += s.partial_sill;
    }

    // Эффект самородка входит в общую дисперсию, но не связывает разные узлы.
    void normalize_weights() {
        require(std::isfinite(sill) && sill > 0, "SGS: Суммарная дисперсия должна быть конечной и положительной");
        for (auto& term : terms_)
            term.fraction /= sill;
        const auto unused = [](const Term& term) { return term.fraction == 0; };
        terms_.erase(std::remove_if(terms_.begin(), terms_.end(), unused), terms_.end());
    }

    static double kernel_value(Kernel kernel, double r2) {
        if (kernel == Kernel::gaussian) return std::exp(-constants::range_factor * r2);
        if (kernel == Kernel::exponential) return std::exp(-constants::range_factor * std::sqrt(r2));

        // У сферической модели за границей эллипсоида связь исчезает.
        if (r2 >= 1.) return 0.;
        const double r = std::sqrt(r2);
        return (1. - r) * (1. - r) * (1. + 0.5 * r);
    }
};

} // namespace detail

inline double Covariance::sill() const { return detail::Model(*this).sill; }

inline double Covariance::value(Vec3 lag) const {
    detail::require(detail::finite(lag), "SGS: Смещение для расчёта ковариации должно быть конечным");
    const detail::Model prepared(*this);
    return prepared.sill * prepared.correlation(detail::to_eigen(lag));
}

// ────────────────────────────────────────────────────────────────────────
// 5. Пользовательская таблица преобразования с весами наблюдений
// ────────────────────────────────────────────────────────────────────────

// Таблицу можно один раз построить по отдельной выборке и передавать в simulate().
class NormalScores {
    using Row = std::pair<double, double>;
    using Masses = std::vector<long double>;

    std::vector<double> values_, scores_;

    NormalScores() = default;

public:
    static NormalScores fit(const std::vector<double>& values, const std::vector<double>& weights = {}) {
        const auto rows = sorted_samples(values, weights);
        NormalScores table;
        const auto mass = table.combine_equal_values(rows);
        table.calculate_scores(mass);
        return table;
    }

    double forward(double value) const { return interpolate(value, values_, scores_); }
    double inverse(double score) const { return interpolate(score, scores_, values_); }

    bool contains(double value) const {
        return !values_.empty() && value >= values_.front() && value <= values_.back();
    }

private:
    static std::vector<Row> sorted_samples(const std::vector<double>& values,
                                           const std::vector<double>& weights) {
        detail::require(weights.empty() || values.size() == weights.size(),
                        "SGS: Для преобразования нужна непустая выборка. Если заданы веса, их число должно совпадать с числом значений");
        std::vector<Row> rows;
        for (std::size_t i = 0; i < values.size(); ++i) {
            const double weight = weights.empty() ? 1. : weights[i];
            detail::require(std::isfinite(values[i]) && std::isfinite(weight) && weight >= 0.,
                            "SGS: Значение выборки не является конечным числом или неверно задан его вес");
            if (weight > 0.) rows.emplace_back(values[i], weight);
        }
        std::sort(rows.begin(), rows.end());
        return rows;
    }

    Masses combine_equal_values(const std::vector<Row>& rows) {
        double largest = 0.;
        for (const auto& row : rows)
            largest = (std::max)(largest, row.second);

        Masses mass;
        for (const auto& [value, weight] : rows) {
            if (mass.empty() || value != values_.back()) {
                values_.push_back(value);
                mass.push_back(0.);
            }
            mass.back() += static_cast<long double>(weight) / largest;
        }
        detail::require(mass.size() >= 2,
                        "SGS: Для преобразования нужны хотя бы два разных значения с положительными весами");
        return mass;
    }

    // Суммируем с двух концов, чтобы не потерять редкие значения на краях выборки.
    static long double accumulate_upper(const Masses& mass, Masses& upper) {
        long double total = 0;
        for (std::size_t i = mass.size(); i-- > 0;) {
            upper[i] = total + 0.5L * mass[i];
            total += mass[i];
        }
        return total;
    }

    void calculate_scores(const Masses& mass) {
        Masses upper(mass.size());
        const long double total = accumulate_upper(mass, upper);
        long double prefix = 0;
        for (std::size_t i = 0; i < mass.size(); ++i) {
            const long double lower = prefix + 0.5L * mass[i];
            prefix += mass[i];
            const double q = lower_quantile(static_cast<double>((std::min)(lower, upper[i]) / total));
            const double score = lower <= upper[i] ? q : -q;
            if (i && score <= scores_.back())
                throw std::range_error(
                    "SGS: Точности вычислений недостаточно для учёта заданных весов при преобразовании");
            scores_.push_back(score);
        }
    }

    static double lower_quantile(double p) {
        if (!(p > 0))
            throw std::range_error("SGS: Вероятность слишком мала для преобразования к нормальному распределению");
        if (p >= 0.5)
            return 0;
        double lo = -40, hi = 0;
        for (unsigned i = 0; i < 64; ++i) {
            const double mid = (lo + hi) * 0.5;
            if (0.5 * std::erfc(-mid * gaussian_surface::constants::inverse_sqrt_two) < p)
                lo = mid;
            else
                hi = mid;
        }
        return (lo + hi) * 0.5;
    }

    // При очень большом размахе сначала уменьшаем все значения вдвое.
    static double fraction(double x, double a, double b) {
        const double width = b - a;
        if (std::isfinite(width)) return (x - a) / width;
        return (x * 0.5 - a * 0.5) / (b * 0.5 - a * 0.5);
    }

    static double interpolate(double x, const std::vector<double>& from, const std::vector<double>& to) {
        detail::require(std::isfinite(x), "SGS: Для преобразования требуется конечное число");
        if (from.empty())
            throw std::logic_error("SGS: Таблица преобразования к нормальному распределению пуста");
        if (x <= from.front()) return to.front();
        if (x >= from.back()) return to.back();

        const auto it = std::lower_bound(from.begin(), from.end(), x);
        const auto j = static_cast<std::size_t>(it - from.begin());
        if (*it == x) return to[j];
        const double t = fraction(x, from[j - 1], from[j]);
        return (1. - t) * to[j - 1] + t * to[j];
    }
};

namespace detail {

// ────────────────────────────────────────────────────────────────────────
// 6. Радиус поиска и порядок соседей
// ────────────────────────────────────────────────────────────────────────

// В координатах эллипсоида граница поиска имеет радиус 1.
// Небольшой запас учитывает округление при повороте осей.
inline constexpr double search_radius = 1. + 8. * std::numeric_limits<double>::epsilon();
inline constexpr double search_limit = search_radius * search_radius;

// При равных расстояниях сначала берём меньший индекс. Это сохраняет порядок
// уравнений кригинга при смене способа поиска.
inline void select_nearest(neighbor_search::Candidates& candidates, std::size_t cap,
                           std::vector<std::size_t>& out) {
    std::sort(candidates.begin(), candidates.end());
    out.resize((std::min)(cap, candidates.size()));
    for (std::size_t i = 0; i < out.size(); ++i)
        out[i] = candidates[i].second;
}

// ────────────────────────────────────────────────────────────────────────
// 7. Выбор способа поиска. Готовые смещения или дерево
// ────────────────────────────────────────────────────────────────────────

using Index3 = Eigen::Matrix<std::int64_t, 3, 1>;

inline Index3 coordinates(const Grid& grid, std::size_t cell) {
    const auto row = cell / grid.nx;
    return {std::int64_t(cell % grid.nx), std::int64_t(row % grid.ny), std::int64_t(row / grid.ny)};
}

inline Index3 last_indices(const Grid& grid) {
    return {std::int64_t(grid.nx - 1), std::int64_t(grid.ny - 1), std::int64_t(grid.nz - 1)};
}

inline int region_of(const std::vector<int>& regions, std::size_t cell) {
    return regions.empty() ? 0 : regions[cell];
}

// Для небольшой окрестности заранее сортируем смещения по расстоянию.
// Таблица подходит только для одной области без пропусков.
class OffsetSearch {
    struct Offset {
        int x, y, z;
        double distance2;
    };

    std::vector<Offset> offsets_;
    std::vector<Vector> positions_;
    double slack_ = 0.;

public:
    bool prepare(const Grid& grid, const Frame& frame, const Ellipsoid& search) {
        constexpr int max_box_cells = 32768;
        const Vector step = to_eigen(grid.spacing);
        const Vector last = last_indices(grid).cast<double>();
        if (!set_tolerance(last, step, search)) return false;

        const Vector bounds = (frame.bounds() * (1 + slack_)).cwiseQuotient(step);
        const Vector radius = bounds.array().ceil().matrix().cwiseMin(last);
        if ((2 * radius.array() + 1).prod() > max_box_cells) return false;

        build_offsets(radius.cast<int>(), frame, step);
        positions_.resize(grid.size());
        return true;
    }

    void set_position(std::size_t cell, const Vector& position) {
        positions_[cell] = position;
    }

    void nearest(const Grid& grid, std::size_t cell, std::size_t cap,
                 const std::vector<double>& known, neighbor_search::Candidates& candidates) const {
        const Index3 origin = coordinates(grid, cell);
        double cutoff = search_limit + slack_;
        for (const auto& offset : offsets_) {
            if (offset.distance2 > cutoff) break;
            const auto other = shifted_cell(grid, origin, offset);
            if (!other || !std::isfinite(known[*other])) continue;

            const double d2 = squared_length(positions_[cell] - positions_[*other]);
            if (d2 > search_limit) continue;
            candidates.emplace_back(d2, *other);
            if (candidates.size() == cap) cutoff = offset.distance2 + 2 * slack_;
        }
    }

private:
    // Расстояние по смещению и разность координат могут чуть отличаться из-за округления.
    bool set_tolerance(const Vector& last, const Vector& step, const Ellipsoid& search) {
        const double shortest = to_eigen(search.ranges).minCoeff();
        if (shortest < (std::numeric_limits<double>::min)()) return false;
        const double scale = last.cwiseProduct(step).maxCoeff() / shortest;
        slack_ = 256 * std::numeric_limits<double>::epsilon() * (1 + scale);
        return slack_ <= 1e-4;
    }

    void build_offsets(const Eigen::Vector3i& radius, const Frame& frame, const Vector& step) {
        for (int z = -radius.z(); z <= radius.z(); ++z)
            for (int y = -radius.y(); y <= radius.y(); ++y)
                for (int x = -radius.x(); x <= radius.x(); ++x)
                    add_offset(x, y, z, frame, step);

        std::sort(offsets_.begin(), offsets_.end(), [](const Offset& a, const Offset& b) {
            return a.distance2 < b.distance2;
        });
    }

    void add_offset(int x, int y, int z, const Frame& frame, const Vector& step) {
        if (!x && !y && !z) return;
        const Vector lag = Vector(x, y, z).cwiseProduct(step);
        const double d2 = squared_length(frame.normalize(lag));
        if (d2 <= search_limit + slack_) offsets_.push_back({x, y, z, d2});
    }

    static std::optional<std::size_t> shifted_cell(const Grid& grid, const Index3& origin,
                                                   const Offset& offset) {
        const auto x = std::size_t(origin.x() + offset.x);
        const auto y = std::size_t(origin.y() + offset.y);
        const auto z = std::size_t(origin.z() + offset.z);
        if (x >= grid.nx || y >= grid.ny || z >= grid.nz) return std::nullopt;
        return x + grid.nx * (y + grid.ny * z);
    }
};

// Для короткого поиска на однородной сетке быстрее обходить готовые смещения.
// Явно переданный внешний поиск всегда используется, даже на маленькой сетке.
template<class Search>
class Neighborhood {
    const Grid& grid_;
    const std::vector<int>& regions_;
    Frame frame_;
    std::map<int, Search> trees_;
    neighbor_search::Candidates candidates_;
    OffsetSearch offsets_;
    bool use_offsets_ = false;

public:
    Neighborhood(const Grid& grid, const Ellipsoid& search, const std::vector<int>& regions,
                 const std::vector<double>& known)
        : grid_(grid), regions_(regions), frame_(search) {
        if constexpr (std::is_same_v<Search, DefaultSearch>)
            use_offsets_ = single_region() && offsets_.prepare(grid, frame_, search);

        for (std::size_t cell = 0; cell < known.size(); ++cell) {
            const int region = region_of(regions_, cell);
            if (region < 0) continue;
            const auto p = position(cell);
            require(p.allFinite(), "SGS: Размер сетки превышает допустимый диапазон координат поиска");
            if (use_offsets_) offsets_.set_position(cell, p);
            else trees_[region].add({p.x(), p.y(), p.z()}, cell, std::isfinite(known[cell]));
        }
        for (auto& domain : trees_) domain.second.build();
    }

    void mark(std::size_t cell) {
        if (!use_offsets_) trees_.at(region_of(regions_, cell)).activate(target_, cell);
    }

    void nearest(std::size_t cell, std::size_t cap, const std::vector<double>& known,
                 std::vector<std::size_t>& out) {
        candidates_.clear();
        if (use_offsets_) {
            offsets_.nearest(grid_, cell, cap, known, candidates_);
        } else {
            const auto p = position(cell);
            target_ = {p.x(), p.y(), p.z()};
            const auto region = region_of(regions_, cell);
            const auto& tree = trees_.at(region);
            tree.nearest(target_, {cap, search_radius}, candidates_);
            if constexpr (!std::is_same_v<Search, DefaultSearch>) {
                for (const auto& [key, id] : candidates_)
                    require(key >= 0. && id < known.size() && std::isfinite(known[id]) &&
                            region_of(regions_, id) == region, "SGS: Внешний поиск вернул неверного соседа");
            }
        }
        select_nearest(candidates_, cap, out);
    }

private:
    neighbor_search::Position<3> target_{};  // Координаты текущей ячейки для последующего mark().

    Vector position(std::size_t cell) const {
        const Vector lag = coordinates(grid_, cell).cast<double>().cwiseProduct(to_eigen(grid_.spacing));
        return frame_.normalize(lag);
    }

    bool single_region() const {
        if (regions_.empty()) return true;
        const int first = regions_.front();
        return first >= 0 && std::all_of(regions_.begin(), regions_.end(),
                                         [first](int id) { return id == first; });
    }
};

// ────────────────────────────────────────────────────────────────────────
// 8. Кригинг. Расчёт среднего и дисперсии в очередном узле
// ────────────────────────────────────────────────────────────────────────

// Для близких узлов сохраняем результат по смещению. Дальние считаем по запросу.
class CorrelationCache {
    const Model& model_;
    Vector step_;
    Index3 radius_, width_;
    std::vector<double> table_;

public:
    CorrelationCache(const Grid& grid, const Model& model)
        : model_(model), step_(to_eigen(grid.spacing)),
          radius_(last_indices(grid).cwiseMin(Index3(32, 32, 8))),
          width_(2 * radius_ + Index3::Ones()), table_(std::size_t(width_.prod()), -1.) {}

    double operator()(const Index3& lag) {
        if ((lag.array().abs() > radius_.array()).any()) return compute(lag);
        const Index3 index = lag + radius_;
        const auto slot = index.x() + width_.x() * (index.y() + width_.y() * index.z());
        auto& value = table_[slot];
        if (value < 0) value = compute(lag);
        return value;
    }

private:
    double compute(const Index3& lag) const {
        return model_.correlation(lag.cast<double>().cwiseProduct(step_));
    }
};

struct Conditional {
    double mean, variance;
};

class KrigingWorkspace {
    const Grid& grid_;
    const Model& model_;
    CorrelationCache correlation_;
    std::vector<Index3> locations_;
    Eigen::MatrixXd matrix_, rhs_;

public:
    KrigingWorkspace(const Grid& grid, const Model& model)
        : grid_(grid), model_(model), correlation_(grid, model) {}

    Conditional condition(Kriging kind, double mean, std::size_t cell,
                          const std::vector<std::size_t>& neighbors, const std::vector<double>& known) {
        if (neighbors.empty()) return {mean, model_.sill};
        const bool ordinary = kind == Kriging::ordinary;
        const double center = ordinary ? known[neighbors.front()] : mean;
        const auto n = prepare_locations(neighbors);
        fill_matrix(n);
        fill_rhs(cell, neighbors, known, center, ordinary);
        solve(n, ordinary);
        return moments(n, center, ordinary);
    }

private:
    // 8.1. Увеличиваем рабочие массивы только при росте числа соседей.
    void ensure_capacity(std::size_t count) {
        if (count <= locations_.size()) return;
        constexpr auto max_entries = (std::min)(std::size_t((std::numeric_limits<Eigen::Index>::max)()),
                                                 (std::numeric_limits<std::size_t>::max)() / sizeof(double));
        if (count > max_entries / count)
            throw std::length_error("SGS: Матрица кригинга слишком велика");
        const auto capacity = static_cast<Eigen::Index>(count);
        matrix_.resize(capacity, capacity);
        rhs_.resize(capacity, 3);
        locations_.resize(count);
    }

    Eigen::Index prepare_locations(const std::vector<std::size_t>& neighbors) {
        ensure_capacity(neighbors.size());
        for (std::size_t i = 0; i < neighbors.size(); ++i)
            locations_[i] = coordinates(grid_, neighbors[i]);
        return static_cast<Eigen::Index>(neighbors.size());
    }

    // Матрица симметрична. Для разложения Холецкого достаточно нижней половины.
    void fill_matrix(Eigen::Index n) {
        for (Eigen::Index j = 0; j < n; ++j) {
            matrix_(j, j) = 1.;
            for (Eigen::Index i = j + 1; i < n; ++i)
                matrix_(i, j) = correlation_(locations_[i] - locations_[j]);
        }
    }

    // Столбцы содержат связь с целевым узлом, отклонения соседей и единицы для обычного кригинга.
    void fill_rhs(std::size_t cell, const std::vector<std::size_t>& neighbors,
                  const std::vector<double>& known, double center, bool ordinary) {
        const Index3 target = coordinates(grid_, cell);
        const auto n = static_cast<Eigen::Index>(neighbors.size());
        for (Eigen::Index j = 0; j < n; ++j) {
            rhs_(j, 0) = correlation_(locations_[j] - target);
            rhs_(j, 1) = known[neighbors[j]] - center;
        }
        if (ordinary) rhs_.col(2).head(n).setOnes();
    }

    // 8.2. Одно разложение матрицы используется для всех правых частей.
    void solve(Eigen::Index n, bool ordinary) {
        auto matrix = matrix_.topLeftCorner(n, n);
        auto rhs = rhs_.topLeftCorner(n, ordinary ? 3 : 2);
        Eigen::LLT<Eigen::Ref<Eigen::MatrixXd>, Eigen::Lower> chol(matrix);
        if (chol.info() != Eigen::Success)
            throw std::runtime_error(
                "SGS: С учётом точности вычислений матрица ковариации не является положительно определённой");
        for (Eigen::Index j = 0; j < rhs.cols(); ++j) {
            auto column = rhs.col(j);
            chol.matrixL().solveInPlace(column);
        }
    }

    // 8.3. Сначала считаем результат для известного среднего.
    Conditional moments(Eigen::Index n, double center, bool ordinary) const {
        const auto rhs = rhs_.topLeftCorner(n, ordinary ? 3 : 2);
        const auto target = rhs.col(0);
        const auto residual = rhs.col(1);
        const double squared = target.squaredNorm();
        Conditional result{center + target.dot(residual), 1. - squared};
        if (ordinary) adjust_for_unknown_mean(n, result);
        result.variance = scaled_variance(result.variance, n, squared);
        if (!std::isfinite(result.mean) || !std::isfinite(result.variance))
            throw std::overflow_error("SGS: Переполнение при расчёте условного среднего или дисперсии");
        return result;
    }

    // Обычный кригинг добавляет поправку за оценку среднего по соседям.
    void adjust_for_unknown_mean(Eigen::Index n, Conditional& result) const {
        const auto rhs = rhs_.topLeftCorner(n, 3);
        const auto ones = rhs.col(2);
        const double delta = 1. - rhs.col(0).dot(ones);
        const double norm = ones.squaredNorm();
        if (!(norm > 0 && std::isfinite(norm)))
            throw std::runtime_error("SGS: Расчёт обычного кригинга численно неустойчив");
        result.mean += (delta / norm) * ones.dot(rhs.col(1));
        result.variance += (delta / norm) * delta;
    }

    double scaled_variance(double variance, Eigen::Index n, double squared) const {
        const double tolerance = 64 * std::numeric_limits<double>::epsilon() * double(n) * (1 + squared);
        if (!std::isfinite(variance) || variance < -tolerance)
            throw std::runtime_error(
                "SGS: Недопустимая условная дисперсия. Проверьте обусловленность матрицы ковариации");
        return (std::max)(0., variance) * model_.sill;
    }
};

// ────────────────────────────────────────────────────────────────────────
// 9. Уточнение по дополнительной карте в том же узле
// ────────────────────────────────────────────────────────────────────────

class Colocated {
    struct Samples {
        std::vector<double> active;
        std::vector<double> primary_pairs, secondary_pairs;
    };

    Statistics secondary_;
    double rho_, mean_, scale_;

public:
    Colocated(const Options& options, double mean, double sill, const std::vector<double>& secondary,
              const std::vector<double>& known, const std::vector<int>& regions)
        : rho_(options.correlation_coefficient), mean_(mean), scale_(std::sqrt(sill)) {
        require(secondary.size() == known.size(),
                "SGS: Размер дополнительной сетки не совпадает с размером основной");
        const auto samples = collect_samples(secondary, known, regions, options.estimate_correlation);
        secondary_ = gaussian_surface::marginal::statistics(samples.active);
        require(secondary_.standard_deviation > 0, "SGS: Все значения дополнительной сетки одинаковы");
        if (options.estimate_correlation)
            rho_ = gaussian_surface::marginal::correlation(samples.primary_pairs, samples.secondary_pairs);
        else
            require(std::abs(rho_) <= 1., "SGS: Коэффициент корреляции должен быть в диапазоне от −1 до 1");
    }

    Conditional condition(Conditional prior, double secondary) const {
        if (rho_ == 0.) return prior;
        const double y = (secondary - secondary_.mean) / secondary_.standard_deviation;
        const double noise = 1. - rho_ * rho_;
        if (noise == 0.) return {mean_ + scale_ * rho_ * y, 0.};

        const double relative = prior.variance / scale_ / scale_;
        const double denominator = noise + rho_ * rho_ * relative;
        const double gain = rho_ * relative / denominator;
        return {prior.mean + gain * (scale_ * y - rho_ * (prior.mean - mean_)),
                prior.variance * (noise / denominator)};
    }

private:
    // Для статистики берём все активные узлы. Для корреляции нужны пары известных значений.
    static Samples collect_samples(const std::vector<double>& secondary, const std::vector<double>& known,
                                   const std::vector<int>& regions, bool estimate) {
        Samples result;
        for (std::size_t i = 0; i < secondary.size(); ++i) {
            if (region_of(regions, i) < 0) continue;
            require(std::isfinite(secondary[i]),
                    "SGS: Значение дополнительной переменной должно быть конечным числом");
            result.active.push_back(secondary[i]);
            if (estimate && std::isfinite(known[i])) {
                result.primary_pairs.push_back(known[i]);
                result.secondary_pairs.push_back(secondary[i]);
            }
        }
        return result;
    }
};

// ────────────────────────────────────────────────────────────────────────
// 10. Одна реализация SGS. От заданных точек до готового поля
// ────────────────────────────────────────────────────────────────────────

template<class Search>
class Simulation {
public:
    Simulation(const Grid& grid, const Options& options, const std::vector<int>& regions,
               const NormalScores* transform, const std::vector<double>* base,
               const std::vector<double>& secondary, std::vector<double>& out)
        : grid_(grid), options_(options), mean_(options.mean), regions_(regions), transform_(transform),
          base_(base), secondary_(secondary), values_(out), rng_(options.seed) {}

    void run(const Covariance& covariance, const std::vector<CellData>& hard) && {
        validate_inputs();
        Model model(covariance);
        place_controls(hard);
        prepare_path(model, hard.size());
        simulate_path(model);
        restore_values(hard);
    }

private:
    const Grid& grid_;
    const Options& options_;
    double mean_;  // Меняем рабочее среднее, не копируя настройки и обработчик прогресса.
    const std::vector<int>& regions_;
    const NormalScores* transform_;
    const std::vector<double>* base_;
    const std::vector<double>& secondary_;

    std::vector<double>& values_;         // NaN обозначает пока неизвестный или исключённый узел.
    std::vector<std::size_t> path_;       // Активные узлы, которые предстоит заполнить.
    std::vector<std::size_t> neighbors_;  // Известные соседи текущего узла.
    std::optional<gaussian_surface::marginal::ScoreTransform> scores_;
    std::optional<Colocated> colocated_;
    std::mt19937_64 rng_;
    std::normal_distribution<double> normal_;

    // 10.1. Проверяем размеры и совместимость настроек до выделения памяти под поле.
    void validate_inputs() const {
        require(&values_ != base_ && &values_ != &secondary_,
                "SGS: Выходной массив не должен совпадать с базовой или дополнительной картой");
        const auto count = grid_.size();
        require(!base_ || base_->size() == count, "SGS: Размер базовой поверхности не совпадает с размером сетки");
        require(regions_.empty() || regions_.size() == count,
                "SGS: Размер массива областей не совпадает с размером сетки");
        require(std::isfinite(options_.mean) && options_.max_neighbors > 0 &&
                    (options_.kriging == Kriging::simple || options_.kriging == Kriging::ordinary),
                "SGS: Неверно заданы среднее значение, тип кригинга или максимальное число соседей");
        gaussian_surface::marginal::validate(options_);
        require(!transform_ || options_.distribution == Distribution::gaussian,
                "SGS: Выберите что-то одно — таблицу преобразования или распределение");
    }

    void place_controls(const std::vector<CellData>& hard) {
        values_.assign(grid_.size(), std::numeric_limits<double>::quiet_NaN());
        for (const auto& datum : hard) {
            require(datum.cell < values_.size() && region_of(regions_, datum.cell) >= 0,
                    "SGS: Ячейка с заданным значением не существует или неактивна");
            require(std::isfinite(datum.value) && (!transform_ || transform_->contains(datum.value)),
                    "SGS: Заданное значение должно быть конечным и попадать в диапазон преобразования");
            double& value = values_[datum.cell];
            require(std::isnan(value) || value == datum.value, "SGS: В одной ячейке заданы разные значения");
            value = datum.value;
        }
    }

    // 10.2. В маршрут входят только активные ячейки без заданного значения.
    // Для статистики каждая контрольная ячейка учитывается один раз.
    void prepare_path(Model& model, std::size_t control_count) {
        const bool fit_scores = options_.distribution != Distribution::gaussian;
        std::vector<double> samples;
        if (fit_scores) samples.reserve(control_count);

        for (std::size_t cell = 0; cell < values_.size(); ++cell) {
            if (region_of(regions_, cell) < 0) continue;
            if (base_) subtract_base(cell, fit_scores);
            double& value = values_[cell];
            if (std::isnan(value)) path_.push_back(cell);
            else if (fit_scores) samples.push_back(value);
            else if (transform_) value = transform_->forward(value);
        }
        if (fit_scores) normalize_controls(model, std::move(samples));
    }

    void subtract_base(std::size_t cell, bool fit_scores) {
        const double elevation = (*base_)[cell];
        require(std::isfinite(elevation),
                "SGS: Значение базовой поверхности в активной ячейке должно быть конечным числом");
        if (std::isnan(values_[cell])) return;
        values_[cell] -= elevation;
        if (std::isfinite(values_[cell])) return;
        if (fit_scores)
            throw std::invalid_argument(
                "SGS: Выборка для оценки распределения содержит бесконечное или неопределённое значение");
        throw std::overflow_error("SGS: Переполнение при вычитании базовой отметки из заданного значения");
    }

    // В стандартной нормальной шкале среднее равно нулю, а дисперсия единице.
    void normalize_controls(Model& model, std::vector<double> samples) {
        scores_.emplace(options_, std::move(samples));
        for (double& value : values_) {
            if (std::isnan(value)) continue;
            value = scores_->forward(value);
            require(std::isfinite(value), "SGS: Переполнение при преобразовании к нормальному распределению");
        }
        model.sill = 1.;
        mean_ = 0.;
    }

    // 10.3. Перемешивание и генерация значений используют один генератор в строгом порядке.
    void simulate_path(const Model& model) {
        Neighborhood<Search> search(grid_, options_.search, regions_, values_);
        if (options_.colocated_cokriging)
            colocated_.emplace(options_, mean_, model.sill, secondary_, values_, regions_);

        std::shuffle(path_.begin(), path_.end(), rng_);
        KrigingWorkspace solver(grid_, model);
        const auto total = path_.size();
        constexpr std::size_t max_updates = 200;
        const auto interval = total / max_updates + (total % max_updates != 0);
        auto next = interval;
        for (std::size_t i = 0; i < total; ++i) {
            simulate_cell(path_[i], search, solver);
            if ((i + 1 == next || i + 1 == total) && options_.progress) {
                options_.progress(i + 1, total);
                next += interval;
            }
        }
    }

    // Сразу после записи значение становится доступным для поиска на следующем шаге.
    void simulate_cell(std::size_t cell, Neighborhood<Search>& search, KrigingWorkspace& solver) {
        search.nearest(cell, options_.max_neighbors, values_, neighbors_);
        auto moments = solver.condition(options_.kriging, mean_, cell, neighbors_, values_);
        if (colocated_) moments = colocated_->condition(moments, secondary_[cell]);
        values_[cell] = moments.mean + std::sqrt(moments.variance) * normal_(rng_);
        if (!std::isfinite(values_[cell]))
            throw std::overflow_error("SGS: Переполнение при расчёте моделируемого значения");
        search.mark(cell);
    }

    // 10.4. Возвращаем исходные единицы после завершения всего маршрута.
    void restore_values(const std::vector<CellData>& hard) {
        if (!base_ && !transform_ && !scores_) return;
        for (std::size_t cell : path_) {
            double& value = values_[cell];
            if (scores_) value = scores_->inverse(value);
            else if (transform_) value = transform_->inverse(value);
            if (base_) value += (*base_)[cell];
            if (!std::isfinite(value))
                throw std::overflow_error("SGS: Переполнение при обратном преобразовании значений");
        }
        // Точные наблюдения копируем без потерь на прямом и обратном преобразованиях.
        for (const auto& datum : hard)
            values_[datum.cell] = datum.value;
    }
};

// ────────────────────────────────────────────────────────────────────────
// 11. Поверхность по границам ячеек. Привязка точек и учёт весов
// ────────────────────────────────────────────────────────────────────────

inline Grid cell_centers(const SurfaceCellGrid& grid) {
    require(grid.nx && grid.ny, "SGS: Число ячеек поверхности по каждой оси должно быть положительным");
    const double dx = (grid.maxx - grid.minx) / double(grid.nx);
    const double dy = (grid.maxy - grid.miny) / double(grid.ny);
    const Grid layer{grid.nx, grid.ny, 1, {grid.minx + dx / 2, grid.miny + dy / 2, 0}, {dx, dy, 1}};
    layer.validate();
    return layer;
}

// На внутренней границе выбираем ячейку с большим индексом.
// Внешний максимум входит в последнюю ячейку.
inline std::size_t cell_index(double coordinate, double minimum, double maximum, double step,
                              std::size_t count) {
    if (!(coordinate >= minimum && coordinate <= maximum))
        throw std::out_of_range("SGS: Точка поверхности находится за пределами сетки");
    std::size_t first = 0, last = count;
    while (last - first > 1) {
        const std::size_t middle = first + (last - first) / 2;
        if (coordinate < std::fma(double(middle), step, minimum))
            last = middle;
        else
            first = middle;
    }
    return first;
}

// Масштабируем веса по самому большому из уже встреченных в ячейке.
struct WeightedMean {
    double max_weight = 0;
    long double total = 0;
    long double mean = 0;

    void add(double value, double weight) {
        if (weight > max_weight) {
            total *= static_cast<long double>(max_weight) / weight;
            max_weight = weight;
        }
        const long double scaled_weight = static_cast<long double>(weight) / max_weight;
        const long double sum = total + scaled_weight;
        const long double sample = value;
        const long double combined = (total / sum) * mean + (scaled_weight / sum) * sample;
        mean = std::clamp(combined, (std::min)(mean, sample), (std::max)(mean, sample));
        total = sum;
    }
};

inline std::size_t point_index(const SurfaceCellGrid& grid, const Vec3& step, const SurfacePoint& point) {
    require(std::isfinite(point.value) && std::isfinite(point.weight) && point.weight >= 0,
            "SGS: Отметка точки должна быть конечным числом, а вес — конечным и неотрицательным");
    const auto ix = cell_index(point.x, grid.minx, grid.maxx, step.x, grid.nx);
    const auto iy = cell_index(point.y, grid.miny, grid.maxy, step.y, grid.ny);
    return iy * grid.nx + ix;
}

} // namespace detail

// Для нескольких реализаций достаточно один раз сгруппировать точки и передавать
// полученную сетку центров и контрольные значения hard в simulate_surface.
inline SurfaceGrid prepare_surface_cells(const SurfaceCellGrid& grid, const std::vector<SurfacePoint>& points,
                                         std::vector<CellData>& hard) {
    const auto layer = detail::cell_centers(grid);
    std::map<std::size_t, detail::WeightedMean> cells;
    for (const auto& point : points) {
        const auto index = detail::point_index(grid, layer.spacing, point);
        if (point.weight > 0) cells[index].add(point.value, point.weight);
    }

    hard.clear();
    hard.reserve(cells.size());
    for (const auto& [index, cell] : cells)
        hard.push_back({index, static_cast<double>(cell.mean)});
    return {grid.nx, grid.ny, layer.origin.x, layer.origin.y, layer.spacing.x, layer.spacing.y};
}

// ────────────────────────────────────────────────────────────────────────
// 12. Открытые функции. Выберите вариант по формату входных данных
// ────────────────────────────────────────────────────────────────────────

// Сетка из узлов в двух или трёх измерениях. Для плоского слоя задайте nz = 1.
// Отрицательный номер области исключает ячейку из расчёта. В результате там остаётся NaN.
// out служит рабочим полем, не должен совпадать с base или secondary.
// При исключении его содержимое может быть частично обновлено.
template<class Search = DefaultSearch>
inline void simulate(const Grid& grid, const Covariance& covariance, std::vector<double>& out,
                     const Options& options = {}, const std::vector<CellData>& hard = {},
                     const std::vector<int>& regions = {}, const NormalScores* transform = nullptr,
                     const std::vector<double>& secondary = {}) {
    grid.validate();
    detail::Simulation<Search>(grid, options, regions, transform, nullptr, secondary, out).run(covariance, hard);
}

template<class Search = DefaultSearch>
inline std::vector<double> simulate(const Grid& grid, const Covariance& covariance,
                                    const Options& options = {}, const std::vector<CellData>& hard = {},
                                    const std::vector<int>& regions = {},
                                    const NormalScores* transform = nullptr,
                                    const std::vector<double>& secondary = {}) {
    std::vector<double> out;
    simulate<Search>(grid, covariance, out, options, hard, regions, transform, secondary);
    return out;
}

// Поверхность по узлам. Моделируются отклонения от базы, результат содержит полные отметки.
template<class Search = DefaultSearch>
inline void simulate_surface(const SurfaceGrid& grid, const std::vector<double>& base,
                             const Covariance& covariance, std::vector<double>& out,
                             const Options& options = {}, const std::vector<CellData>& hard = {},
                             const std::vector<int>& regions = {}, const std::vector<double>& secondary = {}) {
    const Grid layer{grid.nx, grid.ny, 1, {grid.x0, grid.y0, 0}, {grid.dx, grid.dy, 1}};
    layer.validate();
    detail::Simulation<Search>(layer, options, regions, nullptr, &base, secondary, out).run(covariance, hard);
}

template<class Search = DefaultSearch>
inline std::vector<double> simulate_surface(const SurfaceGrid& grid, const std::vector<double>& base,
                                            const Covariance& covariance, const Options& options = {},
                                            const std::vector<CellData>& hard = {},
                                            const std::vector<int>& regions = {},
                                            const std::vector<double>& secondary = {}) {
    std::vector<double> out;
    simulate_surface<Search>(grid, base, covariance, out, options, hard, regions, secondary);
    return out;
}

// Статистика отклонений контрольных значений от базы без запуска моделирования.
inline Statistics estimate_statistics(const SurfaceCellGrid& grid, const std::vector<double>& base,
                                      const std::vector<SurfacePoint>& points, const std::vector<int>& regions = {}) {
    std::vector<CellData> hard;
    prepare_surface_cells(grid, points, hard);
    detail::require(base.size() == grid.nx * grid.ny,
                    "SGS: Размер базовой поверхности не совпадает с размером сетки");
    detail::require(regions.empty() || regions.size() == base.size(),
                    "SGS: Размер массива областей не совпадает с размером сетки");
    std::vector<double> samples;
    samples.reserve(hard.size());
    for (const auto& datum : hard) {
        detail::require(regions.empty() || regions[datum.cell] >= 0,
                        "SGS: Контрольная точка попала в неактивную ячейку");
        const double value = datum.value - base[datum.cell];
        detail::require(std::isfinite(value),
                        "SGS: Выборка для оценки распределения содержит бесконечное или неопределённое значение");
        samples.push_back(value);
    }
    return gaussian_surface::marginal::statistics(samples);
}

// Поверхность по ячейкам. Точки задаются как (x, y, value, weight).
// Результат идёт по строкам слева направо, снизу вверх. Номер ячейки равен iy * nx + ix.
template<class Search = DefaultSearch>
inline void simulate_surface_cells(const SurfaceCellGrid& grid, const std::vector<double>& base,
                                   const std::vector<SurfacePoint>& points, const Covariance& covariance,
                                   std::vector<double>& out, const Options& options = {},
                                   const std::vector<int>& regions = {},
                                   const std::vector<double>& secondary = {}) {
    std::vector<CellData> hard;
    const auto layer = prepare_surface_cells(grid, points, hard);
    simulate_surface<Search>(layer, base, covariance, out, options, hard, regions, secondary);
}

template<class Search = DefaultSearch>
inline std::vector<double> simulate_surface_cells(const SurfaceCellGrid& grid,
                                                  const std::vector<double>& base,
                                                  const std::vector<SurfacePoint>& points,
                                                  const Covariance& covariance,
                                                  const Options& options = {},
                                                  const std::vector<int>& regions = {},
                                                  const std::vector<double>& secondary = {}) {
    std::vector<double> out;
    simulate_surface_cells<Search>(grid, base, points, covariance, out, options, regions, secondary);
    return out;
}

} // namespace sgs
#endif // GAUSSIAN_SURFACE_SGS_H
