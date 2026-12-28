#pragma once

// SGS. Для расчёта выберите одну из трёх функций в конце файла.
#include <Eigen/Cholesky>
#include <Eigen/Core>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <random>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "neighbor_search.h"
#include "surface_statistics.h"

namespace sgs {
inline namespace compact {

using DefaultSearch = neighbor_search::KdTree<3>;

// 1. Сетка. В плоском массиве сначала меняется X, затем Y, затем Z.
struct Vec3 {
    double x = 0;
    double y = 0;
    double z = 0;
};

namespace detail {

namespace constants = gaussian_surface::constants;
namespace precision = gaussian_surface::precision;
using gaussian_surface::marginal::require;

inline bool finite(Vec3 v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }

inline std::size_t product(std::size_t a, std::size_t b) {
    if (a && b > (std::numeric_limits<std::size_t>::max)() / a)
        throw std::length_error("SGS: Размер превышает предел типа size_t");
    return a * b;
}
} // namespace detail

struct Grid {
    std::size_t nx = 1;
    std::size_t ny = 1;
    std::size_t nz = 1;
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
        if (count == 1) return;
        const double magnitude = (std::max)(std::fabs(first), std::fabs(last));
        const double resolution = magnitude - std::nextafter(magnitude, 0.0);
        detail::require(last > first && step >= resolution && double(count - 1) < detail::precision::half_step_limit,
                        "SGS: При таких координатах шаг сетки слишком мал, чтобы различить соседние узлы");
        // Если шаг равен одному ULP, при переходе к более крупному разряду
        // округление к чётному может склеить каждую вторую пару узлов.
        if (step == resolution && count >= 3) {
            const double previous = std::fma(double(count - 2), step, first);
            const double before = std::fma(double(count - 3), step, first);
            detail::require(before < previous && previous < last,
                            "SGS: При округлении совпадают координаты соседних узлов");
        }
    }

    // На середине между узлами выбираем узел с большим индексом.
    static std::size_t cell(double x, double first, double step, std::size_t count) {
        const double coordinate = (x - first) / step;
        double i = std::floor(coordinate);
        // Середина шага может округлиться к самому узлу. Точное совпадение
        // с центром ячейки имеет приоритет над допуском на её границе.
        if (x != std::fma(i, step, first)) {
            const double middle = std::fma(i + 0.5, step, first);
            const double tolerance = detail::precision::coordinate_tolerance(first, middle, step);
            if (coordinate - i >= 0.5 || std::abs(x - middle) <= tolerance) ++i;
        }
        if (!(i >= 0 && i < double(count)))
            throw std::out_of_range("SGS: Точка находится за пределами сетки");
        return static_cast<std::size_t>(i);
    }

    std::size_t linear_index(std::size_t i, std::size_t j, std::size_t k) const {
        return i + nx * (j + ny * k);
    }
};

// 2. Эллипсоиды ковариации и поиска задаются независимо.
struct Ellipsoid {
    Vec3 ranges{1, 1, 1};
    double azimuth_deg = 0; // От севера (+Y) к востоку (+X), в градусах.
    double dip_deg = 0;     // Положительный наклон первой оси вниз, в градусах.
    double roll_deg = 0;    // Поворот вокруг первой оси по правилу правой руки, в градусах.
};

enum class Kernel {
    spherical,
    exponential,
    gaussian
};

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

enum class Kriging {
    simple,
    ordinary
};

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
    std::optional<double> minimum;
    std::optional<double> maximum;
    bool minimum_relative = false;
    bool maximum_relative = false;

    // Связь со второй картой в тех же узлах.
    bool colocated_cokriging = false;
    double correlation_coefficient = 0.8;
    bool estimate_correlation = false;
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
    double weight = 1;  // Вес при усреднении в ячейке.
};

namespace detail {

// 3. Поворот координат и расчёт ковариации.
using Vector = Eigen::Vector3d;

inline Vector to_eigen(Vec3 v) { return {v.x, v.y, v.z}; }

inline double squared_length(const Vector& v) {
    return v.head<2>().squaredNorm() + v.z() * v.z();
}

class Frame {
    Eigen::Matrix3d axes_;
    Vector ranges_;

public:
    explicit Frame(const Ellipsoid& e)
        : ranges_(to_eigen(e.ranges)) {
        require(ranges_.allFinite() && ranges_.minCoeff() > 0 &&
                    std::isfinite(e.azimuth_deg) && std::isfinite(e.dip_deg) && std::isfinite(e.roll_deg),
                "SGS: Неверно заданы полуоси или углы поворота эллипсоида");
        const auto radians = [](double angle) {
            return std::remainder(angle, 360.) * constants::radians_per_degree;
        };
        const double az = radians(e.azimuth_deg);
        const double dip = radians(e.dip_deg);
        const double roll = radians(e.roll_deg);
        const double sa = std::sin(az);
        const double ca = std::cos(az);
        const double sd = std::sin(dip);
        const double cd = std::cos(dip);
        const double sr = std::sin(roll);
        const double cr = std::cos(roll);
        axes_ << sa * cd, ca * cd, -sd,
                 -ca * cr + sa * sd * sr, sa * cr + ca * sd * sr, cd * sr,
                 ca * sr + sa * sd * cr, -sa * sr + ca * sd * cr, cd * cr;
    }

    // После поворота и деления на полуоси эллипсоид превращается в единичный шар.
    Vector normalize(const Vector& lag) const {
        const Vector local = axes_.col(0) * lag.x() + axes_.col(1) * lag.y() + axes_.col(2) * lag.z();
        return local.cwiseQuotient(ranges_);
    }

    Vector bounds() const {
        return (axes_.cwiseAbs().transpose() * ranges_).cwiseMin(ranges_.maxCoeff());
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

    explicit Model(const Covariance& model)
        : sill(model.nugget) {
        require(std::isfinite(sill) && sill >= 0, "SGS: Неверно задан эффект самородка");
        terms_.reserve(model.structures.size());
        for (const auto& s : model.structures) {
            require(std::isfinite(s.partial_sill) && s.partial_sill >= 0,
                    "SGS: Неверно задан вклад структуры в дисперсию");
            require(s.kernel == Kernel::spherical || s.kernel == Kernel::gaussian || s.kernel == Kernel::exponential,
                    "SGS: Неизвестный тип ядра ковариации");
            terms_.push_back({s.kernel, s.partial_sill, Frame(s.geometry)});
            sill += s.partial_sill;
        }
        require(std::isfinite(sill) && sill > 0, "SGS: Суммарная дисперсия должна быть конечной и положительной");
        for (auto& term : terms_) term.fraction /= sill;
        const auto unused = [](const Term& term) { return term.fraction == 0; };
        terms_.erase(std::remove_if(terms_.begin(), terms_.end(), unused), terms_.end());
    }

    double correlation(const Vector& lag) const {
        // Эффект самородка учитываем только при нулевом смещении.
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

// 4. Взвешенная таблица перехода к нормальному распределению.
class NormalScores {
    std::vector<double> values_;
    std::vector<double> scores_;
    NormalScores() = default;

public:
    static NormalScores fit(const std::vector<double>& values, const std::vector<double>& weights = {}) {
        using detail::require;
        require(weights.empty() || values.size() == weights.size(),
                "SGS: Число весов должно совпадать с числом значений");
        std::vector<std::pair<double, double>> rows;
        double largest = 0.;
        for (std::size_t i = 0; i < values.size(); ++i) {
            const double weight = weights.empty() ? 1. : weights[i];
            require(std::isfinite(values[i]) && std::isfinite(weight) && weight >= 0.,
                    "SGS: Значение выборки не является конечным числом или неверно задан его вес");
            if (weight > 0.) rows.emplace_back(values[i], weight);
            largest = (std::max)(largest, weight);
        }
        std::sort(rows.begin(), rows.end());

        NormalScores table;
        std::vector<long double> mass;
        for (const auto& [value, weight] : rows) {
            if (mass.empty() || !detail::precision::almost_equal(value, table.values_.back())) {
                table.values_.push_back(value);
                mass.push_back(0.);
            }
            mass.back() += static_cast<long double>(weight) / largest;
        }
        require(mass.size() >= 2, "SGS: Для преобразования нужны хотя бы два разных значения с положительными весами");
        table.calculate_scores(mass);
        return table;
    }

    double forward(double value) const { return interpolate(value, values_, scores_, true); }
    double inverse(double score) const { return interpolate(score, scores_, values_); }

    bool contains(double value) const {
        return !values_.empty() && std::isfinite(value) &&
               (value >= values_.front() || detail::precision::almost_equal(value, values_.front())) &&
               (value <= values_.back() || detail::precision::almost_equal(value, values_.back()));
    }

private:
    // Суммируем с обоих концов, чтобы не потерять редкие значения.
    void calculate_scores(const std::vector<long double>& mass) {
        std::vector<long double> upper(mass.size());
        long double total = 0;
        for (std::size_t i = mass.size(); i-- > 0;) {
            upper[i] = total + 0.5L * mass[i];
            total += mass[i];
        }
        scores_.reserve(mass.size());
        long double prefix = 0;
        using gaussian_surface::marginal::StandardNormal;
        for (std::size_t i = 0; i < mass.size(); ++i) {
            const long double lower = prefix + 0.5L * mass[i];
            prefix += mass[i];
            const long double probability = (std::min)(lower, upper[i]) / total;
            if (!(probability > 0.))
                throw std::range_error("SGS: Вероятность слишком мала для преобразования к нормальному распределению");
            const double q = probability < (std::numeric_limits<double>::min)()
                ? StandardNormal::logQuantile(static_cast<double>(std::log(probability)))
                : StandardNormal::quantile(static_cast<double>(probability));
            const double score = lower <= upper[i] ? q : -q;
            if (i && score <= scores_.back())
                throw std::range_error(
                    "SGS: Точности вычислений недостаточно для учёта заданных весов при преобразовании");
            scores_.push_back(score);
        }
    }

    // При очень большом размахе сначала уменьшаем все значения вдвое.
    static double fraction(double x, double a, double b) {
        const double width = b - a;
        if (std::isfinite(width)) return (x - a) / width;
        return (x * 0.5 - a * 0.5) / (b * 0.5 - a * 0.5);
    }

    static double interpolate(double x, const std::vector<double>& from, const std::vector<double>& to,
                              bool match_samples = false) {
        detail::require(std::isfinite(x), "SGS: Для преобразования требуется конечное число");
        if (from.empty())
            throw std::logic_error("SGS: Таблица преобразования к нормальному распределению пуста");
        if (x <= from.front()) return to.front();
        if (x >= from.back()) return to.back();

        const auto it = std::lower_bound(from.begin(), from.end(), x);
        const auto j = static_cast<std::size_t>(it - from.begin());
        if (match_samples && detail::precision::almost_equal(x, from[j - 1])) return to[j - 1];
        if (*it == x || (match_samples && detail::precision::almost_equal(x, *it))) return to[j];
        const double t = fraction(x, from[j - 1], from[j]);
        return (1. - t) * to[j - 1] + t * to[j];
    }
};

namespace detail {

// 5. Поиск соседей в единичном шаре после нормирования координат.
inline constexpr double radius_roundoff = 8. * std::numeric_limits<double>::epsilon();
inline constexpr double search_radius = 1. + radius_roundoff;
inline constexpr double search_limit = search_radius * search_radius;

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

// На однородной сетке с коротким радиусом достаточно таблицы смещений.
// Для больших окрестностей и раздельных областей строим деревья.
template<class Search>
class Neighborhood {
    // Лимит относится ко всему прямоугольнику смещений до фильтрации эллипсоидом.
    static constexpr std::size_t max_offset_box_size = 32768;
    static constexpr double max_offset_slack = 1.e-4;
    static constexpr double position_roundoff = 256. * std::numeric_limits<double>::epsilon();

    struct Offset {
        int x;
        int y;
        int z;
        double distance2;
    };

    const Grid& grid_;
    const std::vector<int>& regions_;
    Frame frame_;
    std::map<int, Search> trees_;
    neighbor_search::Position<3> target_{};
    neighbor_search::Candidates candidates_;
    std::vector<Offset> offsets_;
    bool use_offsets_ = false;
    double slack_ = 0.;

public:
    Neighborhood(const Grid& grid, const Ellipsoid& search, const std::vector<int>& regions,
                 const std::vector<double>& known)
        : grid_(grid),
          regions_(regions),
          frame_(search) {
        // Запас нужен только для отбора кандидатов по округлённым координатам.
        const Vector extent = last_indices(grid_).cast<double>().cwiseProduct(to_eigen(grid_.spacing));
        const double scale = extent.maxCoeff() / to_eigen(search.ranges).minCoeff();
        slack_ = position_roundoff * (1. + scale);
        if constexpr (std::is_same_v<Search, DefaultSearch>) {
            // Для предельных размеров проверяем координаты каждого узла при построении дерева.
            if (extent.maxCoeff() <= (std::numeric_limits<double>::max)() / 3.) prepare_offsets();
            if (use_offsets_) return;
        }

        for (std::size_t cell = 0; cell < known.size(); ++cell) {
            const int region = region_of(regions, cell);
            if (region < 0) continue;
            const auto p = normalized(coordinates(grid_, cell));
            require(p.allFinite(), "SGS: Размер сетки превышает допустимый диапазон координат поиска");
            trees_[region].add({p.x(), p.y(), p.z()}, cell, std::isfinite(known[cell]));
        }
        for (auto& domain : trees_) domain.second.build();
    }

    void mark(std::size_t cell) {
        if (!use_offsets_) trees_.at(region_of(regions_, cell)).activate(target_, cell);
    }

    void nearest(std::size_t cell, std::size_t cap, const std::vector<double>& known,
                 std::vector<std::size_t>& out) {
        out.clear();
        if (!cap) return;
        if (use_offsets_) {
            scan_offsets(cell, cap, known, out);
            return;
        }
        const auto origin = coordinates(grid_, cell);
        const auto p = normalized(origin);
        target_ = {p.x(), p.y(), p.z()};
        const auto region = region_of(regions_, cell);
        const auto& tree = trees_.at(region);

        // Как и в таблице смещений, вычитаем индексы до поворота и масштабирования.
        const auto distance2 = [&](std::size_t id) {
            return squared_length(normalized(coordinates(grid_, id) - origin));
        };
        if constexpr (std::is_same_v<Search, DefaultSearch>) {
            tree.nearest_refined(target_, cap, search_radius, slack_, distance2, candidates_);
            std::sort(candidates_.begin(), candidates_.end());
        } else {
            // Внешний поиск поддерживает только nearest. Запрашиваем всю окрестность
            // за один раз, чтобы учесть равные расстояния на границе выборки.
            candidates_.clear();
            tree.nearest(target_, {known.size(), search_radius + slack_}, candidates_);
            for (auto& [key, id] : candidates_) {
                require(key >= 0. && id < known.size() && std::isfinite(known[id]) &&
                        region_of(regions_, id) == region, "SGS: Внешний поиск вернул неверного соседа");
                key = distance2(id);
            }
            const auto count = (std::min)(cap, candidates_.size());
            const auto middle = candidates_.begin() + std::ptrdiff_t(count);
            std::partial_sort(candidates_.begin(), middle, candidates_.end());
        }
        for (const auto& [key, id] : candidates_) {
            if (key > search_limit || out.size() == cap) break;
            out.push_back(id);
        }
    }

private:
    Vector normalized(const Index3& delta) const {
        return frame_.normalize(delta.cast<double>().cwiseProduct(to_eigen(grid_.spacing)));
    }

    void prepare_offsets() {
        const Vector step = to_eigen(grid_.spacing);
        const Vector last = last_indices(grid_).cast<double>();
        if (slack_ > max_offset_slack) return;

        const Vector bounds = (frame_.bounds() * (1 + slack_)).cwiseQuotient(step);
        const Vector radius = bounds.array().ceil().matrix().cwiseMin(last);
        if ((2 * radius.array() + 1).prod() > max_offset_box_size) return;

        // В одной области можно использовать таблицу даже с маской.
        // Неактивные узлы остаются NaN и отсеиваются в scan_offsets.
        int active_region = -1;
        for (const int id : regions_) {
            if (id < 0) continue;
            if (active_region >= 0 && id != active_region) return;
            active_region = id;
        }
        if (!regions_.empty() && active_region < 0) return;

        const Eigen::Vector3i r = radius.cast<int>();
        for (int z = -r.z(); z <= r.z(); ++z)
            for (int y = -r.y(); y <= r.y(); ++y)
                for (int x = -r.x(); x <= r.x(); ++x) {
                    if (!x && !y && !z) continue;
                    const double d2 = squared_length(normalized(Index3(x, y, z)));
                    if (d2 <= search_limit) offsets_.push_back({x, y, z, d2});
                }
        std::sort(offsets_.begin(), offsets_.end(), [](const Offset& a, const Offset& b) {
            // При равном расстоянии первым идёт меньший линейный индекс.
            return std::tie(a.distance2, a.z, a.y, a.x) < std::tie(b.distance2, b.z, b.y, b.x);
        });
        use_offsets_ = true;
    }

    void scan_offsets(std::size_t cell, std::size_t cap, const std::vector<double>& known,
                      std::vector<std::size_t>& out) const {
        const auto origin = coordinates(grid_, cell);
        for (const auto& offset : offsets_) {
            const auto x = std::size_t(origin.x() + offset.x);
            const auto y = std::size_t(origin.y() + offset.y);
            const auto z = std::size_t(origin.z() + offset.z);
            if (x >= grid_.nx || y >= grid_.ny || z >= grid_.nz) continue;
            const auto other = x + grid_.nx * (y + grid_.ny * z);
            if (!std::isfinite(known[other])) continue;
            out.push_back(other);
            if (out.size() == cap) break;
        }
    }
};

// 6. Кригинг. Сохраняем корреляции для повторяющихся смещений узлов.
class CorrelationCache {
    // Полуширина кэша в шагах сетки. Более дальние связи вычисляем по запросу.
    inline static const Index3 cache_radius_{32, 32, 8};
    const Model& model_;
    Vector step_;
    Index3 radius_;
    Index3 width_;
    std::vector<double> table_;

public:
    CorrelationCache(const Grid& grid, const Model& model)
        : model_(model),
          step_(to_eigen(grid.spacing)),
          radius_(last_indices(grid).cwiseMin(cache_radius_)),
          width_(2 * radius_ + Index3::Ones()),
          table_(std::size_t(width_.prod()), -1.) {}

    double operator()(const Index3& lag) {
        if ((lag.array().abs() > radius_.array()).any()) return compute(lag);
        const Index3 index = lag + radius_;
        const auto slot = index.x() + width_.x() * (index.y() + width_.y() * index.z());
        auto& value = table_[std::size_t(slot)];
        if (value < 0) value = compute(lag);
        return value;
    }

private:
    double compute(const Index3& lag) const {
        return model_.correlation(lag.cast<double>().cwiseProduct(step_));
    }
};

struct GaussianMoments {
    double mean;
    double variance;

    double sample(double epsilon) const {
        const double value = mean + std::sqrt(variance) * epsilon;
        if (!std::isfinite(value))
            throw std::overflow_error("SGS: Переполнение при расчёте моделируемого значения");
        return value;
    }
};

// Локальный кригинг. Матрицы растут только при увеличении числа найденных соседей.
class LocalKriging {
    using Block = Eigen::MatrixXd::BlockXpr;
    enum Column {
        Target,
        Residual,
        Constant
    };

    const Grid& grid_;
    GaussianMoments prior_;
    bool ordinary_;
    CorrelationCache correlation_;
    std::vector<Index3> locations_;
    Eigen::MatrixXd R_;
    Eigen::MatrixXd rhs_;

public:
    LocalKriging(const Grid& grid, const Model& model, GaussianMoments prior, Kriging kind)
        : grid_(grid),
          prior_(prior),
          ordinary_(kind == Kriging::ordinary),
          correlation_(grid, model) {}

    GaussianMoments condition(std::size_t cell, const std::vector<std::size_t>& neighbors,
                              const std::vector<double>& known) {
        if (neighbors.empty()) return prior_;
        // В обычном кригинге можно вычесть любое общее смещение. Берём ближайшее значение.
        const double center = ordinary_ ? known[neighbors.front()] : prior_.mean;
        ensure_capacity(neighbors.size());
        const auto n = static_cast<Eigen::Index>(neighbors.size());
        auto R = R_.topLeftCorner(n, n);
        auto rhs = rhs_.topLeftCorner(n, ordinary_ ? 3 : 2);
        assemble(R, rhs, coordinates(grid_, cell), neighbors, known, center);
        whiten(R, rhs);
        return moments(rhs, center);
    }

private:
    // R — корреляции между соседями, r — с целью, d — отклонения соседей от центра.
    void assemble(Block R, Block rhs, const Index3& target, const std::vector<std::size_t>& neighbors,
                  const std::vector<double>& known, double center) {
        const auto n = neighbors.size();
        for (std::size_t j = 0; j < n; ++j)
            locations_[j] = coordinates(grid_, neighbors[j]);

        // Для разложения Холецкого достаточно нижнего треугольника R.
        auto r = rhs.col(Target);
        auto d = rhs.col(Residual);
        for (std::size_t j = 0; j < n; ++j) {
            const auto column = Eigen::Index(j);
            R(column, column) = 1.;
            for (std::size_t i = j + 1; i < n; ++i)
                R(Eigen::Index(i), column) = correlation_(locations_[i] - locations_[j]);
            r[column] = correlation_(locations_[j] - target);
            d[column] = known[neighbors[j]] - center;
        }
        if (ordinary_) rhs.col(Constant).setOnes();
    }

    // R = L Lᵀ. Решаем L u = r, L v = d и только для обычного кригинга L w = 1.
    static void whiten(Block R, Block rhs) {
        Eigen::LLT<Eigen::Ref<Eigen::MatrixXd>, Eigen::Lower> chol(R);
        if (chol.info() != Eigen::Success)
            throw std::runtime_error(
                "SGS: С учётом точности вычислений матрица ковариации не является положительно определённой");
        for (Eigen::Index j = 0; j < rhs.cols(); ++j) {
            auto column = rhs.col(j);
            chol.matrixL().solveInPlace(column);
        }
    }

    GaussianMoments moments(const Block& rhs, double center) const {
        const auto u = rhs.col(Target);
        const auto v = rhs.col(Residual);
        const double explained = u.squaredNorm();
        GaussianMoments result{center + u.dot(v), 1. - explained};
        if (ordinary_) correct_for_unknown_mean(rhs, result);
        result.variance = scale_variance(result.variance, explained, rhs.rows());
        if (!std::isfinite(result.mean) || !std::isfinite(result.variance))
            throw std::overflow_error("SGS: Переполнение при расчёте условного среднего или дисперсии");
        return result;
    }

    // Поправка обеспечивает единичную сумму весов и учитывает неопределённость среднего.
    static void correct_for_unknown_mean(const Block& rhs, GaussianMoments& result) {
        const auto u = rhs.col(Target);
        const auto v = rhs.col(Residual);
        const auto w = rhs.col(Constant);
        const double delta = 1. - u.dot(w);
        const double norm2 = w.squaredNorm();
        if (!(norm2 > 0 && std::isfinite(norm2)))
            throw std::runtime_error("SGS: Расчёт обычного кригинга численно неустойчив");
        const double beta = delta / norm2;
        result.mean += beta * w.dot(v);
        result.variance += beta * delta;
    }

    // До этого шага дисперсия выражена в долях исходной дисперсии поля.
    double scale_variance(double relative, double explained, Eigen::Index n) const {
        constexpr double variance_roundoff = 64. * std::numeric_limits<double>::epsilon();
        const double tolerance = variance_roundoff * double(n) * (1. + explained);
        if (!std::isfinite(relative) || relative < -tolerance)
            throw std::runtime_error(
                "SGS: Недопустимая условная дисперсия. Проверьте обусловленность матрицы ковариации");
        return (std::max)(0., relative) * prior_.variance;
    }

    void ensure_capacity(std::size_t count) {
        if (count <= locations_.size()) return;
        constexpr auto max_entries = (std::min)(std::size_t((std::numeric_limits<Eigen::Index>::max)()),
                                                 (std::numeric_limits<std::size_t>::max)() / sizeof(double));
        if (count > max_entries / count)
            throw std::length_error("SGS: Матрица кригинга слишком велика");
        const auto capacity = static_cast<Eigen::Index>(count);
        R_.resize(capacity, capacity);
        rhs_.resize(capacity, 3);
        locations_.resize(count);
    }
};

// 7. Уточнение по дополнительной карте, если оно включено.
class Colocated {
    Statistics secondary_;
    double reference_;
    int exponent_;
    double rho_;
    double mean_;
    double scale_;

    // В этой шкале даже разность двух предельных double не переполняется.
    double offset(double value) const {
        return std::ldexp(value, -exponent_) - reference_;
    }

public:
    Colocated(const Options& options, GaussianMoments prior, const std::vector<double>& secondary,
              const std::vector<double>& known, const std::vector<int>& regions)
        : rho_(options.correlation_coefficient),
          mean_(prior.mean),
          scale_(std::sqrt(prior.variance)) {
        require(secondary.size() == known.size(),
                "SGS: Размер дополнительной сетки не совпадает с размером основной");
        std::vector<double> active;
        std::vector<double> primary_pairs;
        std::vector<double> secondary_pairs;
        for (std::size_t i = 0; i < secondary.size(); ++i) {
            if (region_of(regions, i) < 0) continue;
            require(std::isfinite(secondary[i]),
                    "SGS: Значение дополнительной переменной должно быть конечным числом");
            active.push_back(secondary[i]);
            if (options.estimate_correlation && std::isfinite(known[i])) {
                primary_pairs.push_back(known[i]);
                secondary_pairs.push_back(secondary[i]);
            }
        }
        // Среднее двух соседних double может лежать строго между ними.
        // Храним среднее отклонение от опоры, не прибавляя её обратно.
        require(!active.empty(), "SGS: В дополнительной сетке нет активных значений");
        const auto bounds = std::minmax_element(active.begin(), active.end());
        std::frexp((std::max)(std::abs(*bounds.first), std::abs(*bounds.second)), &exponent_);
        reference_ = std::ldexp(std::clamp(0., *bounds.first, *bounds.second), -exponent_);
        for (double& value : active) value = offset(value);
        secondary_ = gaussian_surface::marginal::statistics(active);
        require(secondary_.standard_deviation > 0, "SGS: Все значения дополнительной сетки одинаковы");
        if (options.estimate_correlation)
            rho_ = gaussian_surface::marginal::correlation(primary_pairs, secondary_pairs);
        else
            require(std::abs(rho_) <= 1., "SGS: Коэффициент корреляции должен быть в диапазоне от −1 до 1");
    }

    GaussianMoments condition(GaussianMoments prior, double secondary) const {
        if (rho_ == 0.) return prior;
        const double y = (offset(secondary) - secondary_.mean) / secondary_.standard_deviation;
        const double noise = std::fma(-rho_, rho_, 1.);
        if (noise == 0.) return {mean_ + scale_ * rho_ * y, 0.};

        const double relative = prior.variance / scale_ / scale_;
        const double denominator = noise + rho_ * rho_ * relative;
        const double gain = rho_ * relative / denominator;
        return {prior.mean + gain * (scale_ * y - rho_ * (prior.mean - mean_)),
                prior.variance * (noise / denominator)};
    }
};

// 8. Последовательное моделирование. После каждого шага у поиска появляется новый сосед.
class Simulation {
    const Grid& grid_;
    const Options& options_;
    const std::vector<int>& regions_;
    const NormalScores* transform_;
    const std::vector<double>* base_;
    std::vector<double> values_;
    std::vector<std::size_t> path_;
    std::optional<gaussian_surface::marginal::ScoreTransform> scores_;

public:
    Simulation(const Grid& grid, const Options& options, const std::vector<int>& regions,
               const NormalScores* transform, const std::vector<double>* base)
        : grid_(grid),
          options_(options),
          regions_(regions),
          transform_(transform),
          base_(base) {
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

    template<class Search>
    std::vector<double> run(const Covariance& covariance, const std::vector<CellData>& hard,
                            const std::vector<double>& secondary) && {
        const Model model(covariance);
        const auto prior = prepare_field(hard, model.sill);
        simulate_path<Search>(model, prior, secondary);
        restore_values(hard);
        return std::move(values_);
    }

private:
    template<class Search>
    void simulate_path(const Model& model, GaussianMoments prior, const std::vector<double>& secondary) {
        std::optional<Colocated> colocated;
        if (options_.colocated_cokriging)
            colocated.emplace(options_, prior, secondary, values_, regions_);

        // Обратное преобразование даст одну и ту же отметку при любом балле.
        if (scores_ && scores_->constant()) {
            (void)Frame(options_.search);
            for (auto cell : path_) values_[cell] = 0.;
            return;
        }

        Neighborhood<Search> search(grid_, options_.search, regions_, values_);
        std::mt19937_64 rng(options_.seed);
        std::normal_distribution<double> normal;
        std::shuffle(path_.begin(), path_.end(), rng);
        LocalKriging kriging(grid_, model, prior, options_.kriging);
        std::vector<std::size_t> neighbors;
        for (const auto cell : path_) {
            search.nearest(cell, options_.max_neighbors, values_, neighbors);
            auto moments = kriging.condition(cell, neighbors, values_);
            if (colocated) moments = colocated->condition(moments, secondary[cell]);
            values_[cell] = moments.sample(normal(rng));
            search.mark(cell);
        }
    }

    void place_controls(const std::vector<CellData>& hard) {
        values_.assign(grid_.size(), std::numeric_limits<double>::quiet_NaN());
        for (const auto& datum : hard) {
            require(datum.cell < values_.size() && region_of(regions_, datum.cell) >= 0,
                    "SGS: Ячейка с заданным значением не существует или неактивна");
            require(std::isfinite(datum.value) && (!transform_ || transform_->contains(datum.value)),
                    "SGS: Заданное значение должно быть конечным и попадать в диапазон преобразования");
            double& value = values_[datum.cell];
            value = std::isnan(value) ? datum.value : (std::min)(value, datum.value);
        }
        // Сравниваем всю группу с минимумом. Цепочка попарно близких значений не скроет конфликт.
        for (const auto& datum : hard)
            require(precision::almost_equal(values_[datum.cell], datum.value),
                    "SGS: В одной ячейке заданы разные значения");
    }

    // Свободные ячейки образуют путь. Каждая контрольная ячейка даёт одно отклонение от базы.
    GaussianMoments prepare_field(const std::vector<CellData>& hard, double sill) {
        place_controls(hard);
        const bool fit_scores = options_.distribution != Distribution::gaussian;
        std::vector<double> samples;
        std::vector<double> errors;
        if (fit_scores) samples.reserve(hard.size());
        if (fit_scores && base_) errors.reserve(hard.size());
        for (std::size_t cell = 0; cell < values_.size(); ++cell) {
            if (region_of(regions_, cell) < 0) continue;
            const double base = base_ ? (*base_)[cell] : 0.;
            require(std::isfinite(base),
                    "SGS: Значение базовой поверхности в активной ячейке должно быть конечным числом");
            double& value = values_[cell];
            if (std::isnan(value)) {
                path_.push_back(cell);
                continue;
            }
            if (fit_scores && base_)
                errors.push_back(precision::roundoff * (std::max)(std::abs(value), std::abs(base)));
            if (base_) value -= base;
            if (!std::isfinite(value)) {
                if (fit_scores)
                    throw std::invalid_argument(
                        "SGS: Выборка для оценки распределения содержит бесконечное или неопределённое значение");
                throw std::overflow_error("SGS: Переполнение при вычитании базовой отметки из заданного значения");
            }
            if (fit_scores) samples.push_back(value);
            else if (transform_) value = transform_->forward(value);
        }
        if (!fit_scores) return {options_.mean, sill};

        // Для заданного распределения и контрольные, и новые значения храним в шкале N(0, 1).
        scores_.emplace(options_, samples, errors);
        auto sample = samples.begin();
        for (double& value : values_) {
            if (std::isnan(value)) continue;
            value = scores_->forward(*sample++);
            require(std::isfinite(value), "SGS: Переполнение при преобразовании к нормальному распределению");
        }
        return {0., 1.};
    }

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
        // После преобразований возвращаем исходный минимум каждой контрольной ячейки.
        for (const auto& datum : hard) values_[datum.cell] = datum.value;
        for (const auto& datum : hard)
            values_[datum.cell] = (std::min)(values_[datum.cell], datum.value);
    }
};

// 9. Взвешенные точки. Внешний максимум принадлежит последней ячейке.
struct SurfaceCells {
    Grid layer;
    std::vector<CellData> hard;
};

inline Grid cell_centers(const SurfaceCellGrid& grid) {
    require(grid.nx && grid.ny, "SGS: Число ячеек поверхности по каждой оси должно быть положительным");
    const double dx = (grid.maxx - grid.minx) / double(grid.nx);
    const double dy = (grid.maxy - grid.miny) / double(grid.ny);
    const Grid layer{
        grid.nx,
        grid.ny,
        1,
        {grid.minx + dx / 2, grid.miny + dy / 2, 0},
        {dx, dy, 1}
    };
    layer.validate();
    return layer;
}

inline std::size_t cell_index(double coordinate, double minimum, double maximum, double step,
                              std::size_t count) {
    const double tolerance = precision::coordinate_tolerance(minimum, maximum, step);
    if (!std::isfinite(coordinate) || minimum - coordinate > tolerance || coordinate - maximum > tolerance)
        throw std::out_of_range("SGS: Точка поверхности находится за пределами сетки");
    std::size_t first = 0;
    std::size_t last = count;
    while (last - first > 1) {
        const std::size_t middle = first + (last - first) / 2;
        // На общей границе (с учётом округления) выбираем ячейку с большим индексом.
        if (std::fma(double(middle), step, minimum) - coordinate > tolerance)
            last = middle;
        else
            first = middle;
    }
    return first;
}

using SurfaceSample = std::tuple<std::size_t, double, double>; // Ячейка, отметка, вес.

// Внутри ячейки отметки отсортированы. Делим на сумму весов только после
// компенсации больших слагаемых разных знаков.
inline double weighted_mean(const std::vector<SurfaceSample>& samples, std::size_t first,
                            std::size_t end, double max_weight) {
    const double low = std::get<1>(samples[first]);
    const double high = std::get<1>(samples[end - 1]);
    if (low == high) return low;

    // Двоичное масштабирование защищает от переполнения произведений и сумм
    // в том числе на платформах, где long double имеет диапазон double.
    int value_exp, weight_exp;
    std::frexp((std::max)(std::abs(low), std::abs(high)), &value_exp);
    std::frexp(max_weight, &weight_exp);
    gaussian_surface::marginal::detail::CompensatedSum numerator, denominator;
    for (auto i = first; i < end; ++i) {
        const auto value = std::ldexp(static_cast<long double>(std::get<1>(samples[i])), -value_exp);
        const auto weight = std::ldexp(static_cast<long double>(std::get<2>(samples[i])), -weight_exp);
        numerator.add(value * weight);
        denominator.add(weight);
    }
    const auto mean = std::ldexp(numerator.value() / denominator.value(), value_exp);
    return static_cast<double>(std::clamp<long double>(mean, low, high));
}

inline SurfaceCells prepare_surface_cells(const SurfaceCellGrid& grid, const std::vector<SurfacePoint>& points) {
    SurfaceCells result{cell_centers(grid), {}};
    const auto step = result.layer.spacing;
    std::vector<SurfaceSample> samples;
    samples.reserve(points.size());
    for (const auto& p : points) {
        require(std::isfinite(p.value) && std::isfinite(p.weight) && p.weight >= 0,
                "SGS: Отметка точки должна быть конечным числом, а вес — конечным и неотрицательным");
        const auto x = cell_index(p.x, grid.minx, grid.maxx, step.x, grid.nx);
        const auto y = cell_index(p.y, grid.miny, grid.maxy, step.y, grid.ny);
        if (p.weight > 0) samples.emplace_back(y * grid.nx + x, p.value, p.weight);
    }
    std::sort(samples.begin(), samples.end());
    for (std::size_t first = 0; first < samples.size();) {
        const auto index = std::get<0>(samples[first]);
        std::size_t end = first;
        double max_weight = 0.;
        while (end < samples.size() && std::get<0>(samples[end]) == index) {
            max_weight = (std::max)(max_weight, std::get<2>(samples[end]));
            ++end;
        }
        result.hard.push_back({index, weighted_mean(samples, first, end, max_weight)});
        first = end;
    }
    return result;
}

} // namespace detail

// 10. Функции запуска. Отрицательный номер области исключает ячейку из расчёта.
template<class Search = DefaultSearch>
inline std::vector<double> simulate(const Grid& grid, const Covariance& covariance,
                                    const Options& options = {}, const std::vector<CellData>& hard = {},
                                    const std::vector<int>& regions = {},
                                    const NormalScores* transform = nullptr,
                                    const std::vector<double>& secondary = {}) {
    grid.validate();
    return detail::Simulation(grid, options, regions, transform, nullptr).run<Search>(covariance, hard, secondary);
}

// Поверхность по узлам. Моделируются отклонения от базы, результат содержит полные отметки.
template<class Search = DefaultSearch>
inline std::vector<double> simulate_surface(const SurfaceGrid& grid, const std::vector<double>& base,
                                            const Covariance& covariance, const Options& options = {},
                                            const std::vector<CellData>& hard = {},
                                            const std::vector<int>& regions = {},
                                            const std::vector<double>& secondary = {}) {
    const Grid layer{
        grid.nx,
        grid.ny,
        1,
        {grid.x0, grid.y0, 0},
        {grid.dx, grid.dy, 1}
    };
    layer.validate();
    return detail::Simulation(layer, options, regions, nullptr, &base).run<Search>(covariance, hard, secondary);
}

// Статистика отклонений контрольных значений от базы без запуска моделирования.
inline Statistics estimate_statistics(const SurfaceCellGrid& grid, const std::vector<double>& base,
                                      const std::vector<SurfacePoint>& points, const std::vector<int>& regions = {}) {
    const auto cells = detail::prepare_surface_cells(grid, points);
    detail::require(base.size() == grid.nx * grid.ny,
                    "SGS: Размер базовой поверхности не совпадает с размером сетки");
    detail::require(regions.empty() || regions.size() == base.size(),
                    "SGS: Размер массива областей не совпадает с размером сетки");
    std::vector<double> samples;
    samples.reserve(cells.hard.size());
    for (const auto& datum : cells.hard) {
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
inline std::vector<double> simulate_surface_cells(const SurfaceCellGrid& grid,
                                                  const std::vector<double>& base,
                                                  const std::vector<SurfacePoint>& points,
                                                  const Covariance& covariance,
                                                  const Options& options = {},
                                                  const std::vector<int>& regions = {},
                                                  const std::vector<double>& secondary = {}) {
    const auto cells = detail::prepare_surface_cells(grid, points);
    return detail::Simulation(cells.layer, options, regions, nullptr, &base)
        .run<Search>(covariance, cells.hard, secondary);
}

} // namespace compact
} // namespace sgs
