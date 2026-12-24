#ifndef GAUSSIAN_SURFACE_SGS_H
#define GAUSSIAN_SURFACE_SGS_H

#include <Eigen/Cholesky>
#include <Eigen/Core>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <queue>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

#ifndef GAUSSIAN_SURFACE_DISTRIBUTION_H
#define GAUSSIAN_SURFACE_DISTRIBUTION_H

namespace gaussian_surface::marginal {

enum class Distribution { gaussian, empirical, normal };

struct Statistics {
    double mean, standard_deviation, minimum, maximum;
};

inline void require(bool valid, const char* message) {
    if (!valid) throw std::invalid_argument(message);
}

template<class Options>
inline void validate(const Options& options) {
    require(options.distribution == Distribution::gaussian ||
            options.distribution == Distribution::normal || options.distribution == Distribution::empirical,
            "Неверно задан тип распределения");
    require(options.distribution != Distribution::gaussian || (!options.minimum && !options.maximum),
            "Границы можно задать только для нормального или эмпирического распределения");
}

inline Statistics statistics(const std::vector<double>& data) {
    require(!data.empty(), "Для оценки распределения нужны контрольные точки");
    const auto ends = std::minmax_element(data.begin(), data.end());
    long double sum = 0;
    for (double z : data)
        sum += static_cast<long double>(z) - data.front();
    const long double mean = data.front() + sum / data.size();
    long double norm = 0;
    for (double z : data)
        norm = std::hypot(norm, z - mean);
    const double sd = static_cast<double>(norm / std::sqrt(static_cast<long double>(data.size())));
    require(std::isfinite(mean) && std::isfinite(sd), "Переполнение при расчёте среднего или стандартного отклонения");
    return {static_cast<double>(mean), sd, *ends.first, *ends.second};
}

inline double correlation(const std::vector<double>& x, const std::vector<double>& y) {
    require(x.size() == y.size() && x.size() >= 2, "Для расчёта корреляции нужны хотя бы две пары наблюдений");
    long double mx = 0., my = 0.;
    for (std::size_t i = 0; i < x.size(); ++i) {
        mx += static_cast<long double>(x[i]) - x.front();
        my += static_cast<long double>(y[i]) - y.front();
    }
    mx /= x.size();
    my /= x.size();
    long double xx = 0., yy = 0., xy = 0.;
    for (std::size_t i = 0; i < x.size(); ++i) {
        const auto dx = static_cast<long double>(x[i]) - x.front() - mx;
        const auto dy = static_cast<long double>(y[i]) - y.front() - my;
        xx += dx*dx;
        yy += dy*dy;
        xy += dx*dy;
    }
    require(xx > 0. && yy > 0., "Для расчёта корреляции значения каждой из двух переменных должны различаться");
    const double rho = static_cast<double>(xy / (std::sqrt(xx) * std::sqrt(yy)));
    require(std::isfinite(rho), "Переполнение при расчёте корреляции");
    return std::clamp(rho, -1., 1.);
}

class ScoreTransform {
    std::vector<double> values_, ranks_;
    double mean_ = 0., sd_ = 1.;
    double cdf_start_ = 0., mass_ = 1.;
    bool reflected_ = false, truncated_ = false;

    static double cdf(double z) { return 0.5 * std::erfc(-z / std::sqrt(2.)); }

    static double quantile(double p) {
        if (p == 0.5) return 0.;
        const double tail = p < 0.5 ? p : 1. - p;
        double a = -39., b = 0.;
        for (int i = 0; i < 56; ++i) {
            const double mid = (a+b)*0.5;
            if (cdf(mid) < tail) a = mid;
            else b = mid;
        }
        return p < 0.5 ? a : -a;
    }

    static double blend(double a, double b, double t) {
        return (1.-t)*a + t*b;
    }

public:
    double lower = -std::numeric_limits<double>::infinity();
    double upper = std::numeric_limits<double>::infinity();

    template<class Options>
    ScoreTransform(const Options& opt, std::vector<double> data) {
        const bool empirical = opt.distribution == Distribution::empirical;
        const bool relative = (opt.minimum && opt.minimum_relative) || (opt.maximum && opt.maximum_relative);
        Statistics stats{};
        if (empirical || relative || opt.estimate_normal) stats = statistics(data);
        const auto bound = [&](double value, bool percent, bool low) {
            if (percent) {
                require(value >= 0., "Процент расширения диапазона не может быть отрицательным");
                const double margin = (stats.maximum - stats.minimum) * (value / 100.);
                value = low ? stats.minimum - margin : stats.maximum + margin;
            }
            require(std::isfinite(value), "Неверно задана граница распределения");
            return value;
        };
        if (opt.minimum) lower = bound(*opt.minimum, opt.minimum_relative, true);
        else if (empirical) lower = stats.minimum;
        if (opt.maximum) upper = bound(*opt.maximum, opt.maximum_relative, false);
        else if (empirical) upper = stats.maximum;
        require(lower <= upper, "Нижняя граница распределения выше верхней");
        for (double z : data)
            require(z >= lower && z <= upper, "Значение наблюдения выходит за границы распределения");

        if (empirical) {
            std::sort(data.begin(), data.end());
            for (std::size_t i = 0; i < data.size();) {
                std::size_t j = i+1;
                while (j < data.size() && data[j] == data[i]) ++j;
                values_.push_back(data[i]);
                ranks_.push_back((static_cast<double>(i) + static_cast<double>(j)) / (2.*data.size()));
                i = j;
            }
            return;
        }

        mean_ = opt.estimate_normal ? stats.mean : std::optional<double>(opt.mean).value_or(0.);
        sd_ = opt.estimate_normal ? stats.standard_deviation : opt.standard_deviation;
        require(std::isfinite(sd_) && sd_ >= 0., "Неверно задано стандартное отклонение");
        if (sd_ == 0.) {
            require(mean_ >= lower && mean_ <= upper, "При нулевом разбросе среднее выходит за заданные границы");
            for (double z : data)
                require(z == mean_, "При нулевом стандартном отклонении значения контрольных точек должны совпадать со средним");
            return;
        }
        truncated_ = opt.minimum || opt.maximum;
        if (!truncated_) return;
        require(lower < upper, "Для усечённого нормального распределения нижняя граница должна быть меньше верхней");
        reflected_ = lower > mean_;
        const double a = (lower-mean_)/sd_, b = (upper-mean_)/sd_;
        cdf_start_ = cdf(reflected_ ? -b : a);
        mass_ = cdf(reflected_ ? -a : b) - cdf_start_;
        require(mass_ > 0., "Не хватает точности для расчёта вероятности в заданном интервале нормального распределения");
    }

    double forward(double z) const {
        if (!values_.empty()) {
            const auto it = std::lower_bound(values_.begin(), values_.end(), z);
            require(it != values_.end() && *it == z, "Для эмпирического преобразования нужно значение из выборки");
            return quantile(ranks_[static_cast<std::size_t>(it - values_.begin())]);
        }
        if (sd_ == 0.) return 0.;
        const double score = (z - mean_) / sd_;
        if (!truncated_) return score;
        const double p = (cdf(reflected_ ? -score : score) - cdf_start_) / mass_;
        const double q = quantile(std::clamp(p, 1.e-15, 1.-1.e-15));
        return reflected_ ? -q : q;
    }

    double inverse(double score) const {
        if (!values_.empty()) {
            if (values_.size() == 1) return values_.front();
            const double p = cdf(score);
            const auto i = static_cast<std::size_t>(std::lower_bound(ranks_.begin(), ranks_.end(), p) - ranks_.begin());
            const double a = i ? ranks_[i-1] : 0.;
            const double b = i < ranks_.size() ? ranks_[i] : 1.;
            return std::clamp(blend(i ? values_[i-1] : lower, i < values_.size() ? values_[i] : upper,
                                    (p-a)/(b-a)), lower, upper);
        }
        if (!truncated_) return mean_ + sd_*score;
        const double p = cdf_start_ + mass_*cdf(reflected_ ? -score : score);
        const double q = quantile(p);
        return std::clamp(mean_ + sd_*(reflected_ ? -q : q), lower, upper);
    }
};

}

#endif

namespace sgs {

struct Vec3 {
    double x = 0, y = 0, z = 0;
};

namespace detail {

using gaussian_surface::marginal::require;

inline bool finite(Vec3 v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }

inline std::size_t product(std::size_t a, std::size_t b) {
    if (a && b > (std::numeric_limits<std::size_t>::max)() / a)
        throw std::length_error("SGS: Размер превышает предел типа size_t");
    return a * b;
}
}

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
        auto check_axis = [](std::size_t count, double first, double step) {
            const double extent = double(count - 1) * step;
            const double last = std::fma(double(count - 1), step, first);
            detail::require(std::isfinite(extent) && std::isfinite(last), "SGS: Переполнение при расчёте координат сетки");
            if (count == 1)
                return;
            const double magnitude = (std::max)(std::fabs(first), std::fabs(last));
            const double resolution = magnitude - std::nextafter(magnitude, 0.0);
            detail::require(last > first && step >= resolution && double(count - 1) < 0x1p52,
                            "SGS: При таких координатах шаг сетки слишком мал, чтобы различить соседние узлы");
        };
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
        auto cell = [](double x, double first, double step, std::size_t count) {
            const double coordinate = (x - first) / step;
            double i = std::floor(coordinate);
            if (coordinate - i >= 0.5)
                ++i;
            if (!(i >= 0 && i < double(count)))
                throw std::out_of_range("SGS: Точка находится за пределами сетки");
            return static_cast<std::size_t>(i);
        };
        return linear_index(cell(point.x, origin.x, spacing.x, nx),
                            cell(point.y, origin.y, spacing.y, ny),
                            cell(point.z, origin.z, spacing.z, nz));
    }

private:
    std::size_t linear_index(std::size_t i, std::size_t j, std::size_t k) const {
        return i + nx * (j + ny * k);
    }
};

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
    std::uint64_t seed = 0;
    Kriging kriging = Kriging::simple;
    double mean = 0;
    Ellipsoid search{{8, 8, 8}, 0, 0, 0};
    std::size_t max_neighbors = 16;

    Distribution distribution = Distribution::gaussian;
    double standard_deviation = 1.;
    bool estimate_normal = false;
    std::optional<double> minimum, maximum;
    bool minimum_relative = false, maximum_relative = false;

    bool colocated_cokriging = false;
    double correlation_coefficient = 0.8;
    bool estimate_correlation = false;
};

struct CellData {
    std::size_t cell;
    double value;
};

namespace detail {

using Vector = Eigen::Vector3d;

inline Vector to_eigen(Vec3 v) { return {v.x, v.y, v.z}; }

inline double squared_length(const Vector &v) {
    return v.head<2>().squaredNorm() + v.z() * v.z();
}

class Frame {
    Eigen::Matrix3d axes_;
    Vector ranges_;

public:
    explicit Frame(const Ellipsoid &e) : ranges_(to_eigen(e.ranges)) {
        require(ranges_.allFinite() && ranges_.minCoeff() > 0 &&
                    std::isfinite(e.azimuth_deg) && std::isfinite(e.dip_deg) && std::isfinite(e.roll_deg),
                "SGS: Неверно заданы полуоси или углы поворота эллипсоида");
        auto radians = [](double deg) { return std::remainder(deg, 360.0) * 0.01745329251994329577; };
        const double az = radians(e.azimuth_deg), dip = radians(e.dip_deg), roll = radians(e.roll_deg);
        const double sa = std::sin(az), ca = std::cos(az), sd = std::sin(dip), cd = std::cos(dip);
        const double sr = std::sin(roll), cr = std::cos(roll);
        axes_ << sa * cd, ca * cd, -sd,
                 -ca * cr + sa * sd * sr, sa * cr + ca * sd * sr, cd * sr,
                 ca * sr + sa * sd * cr, -sa * sr + ca * sd * cr, cd * cr;
    }

    Vector normalize(const Vector &lag) const {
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

    explicit Model(const Covariance &model) : sill(model.nugget) {
        require(std::isfinite(sill) && sill >= 0, "SGS: Неверно задан эффект самородка");
        for (const Structure &s : model.structures) {
            require(std::isfinite(s.partial_sill) && s.partial_sill >= 0, "SGS: Неверно задан вклад структуры в дисперсию");
            require(s.kernel == Kernel::spherical || s.kernel == Kernel::gaussian ||
                        s.kernel == Kernel::exponential,
                    "SGS: Неизвестный тип ядра ковариации");
            terms_.push_back({s.kernel, s.partial_sill, Frame(s.geometry)});
            sill += s.partial_sill;
        }
        require(std::isfinite(sill) && sill > 0, "SGS: Суммарная дисперсия должна быть конечной и положительной");
        for (auto &term : terms_)
            term.fraction /= sill;

        const auto unused = [](const Term &term) { return term.fraction == 0; };
        terms_.erase(std::remove_if(terms_.begin(), terms_.end(), unused), terms_.end());
    }

    double correlation(const Vector &lag) const {
        if ((lag.array() == 0).all())
            return 1;
        double result = 0;
        constexpr double log20 = 2.9957322735539909934;
        for (const auto &term : terms_) {
            const double r2 = squared_length(term.frame.normalize(lag));
            if (std::isnan(r2))
                throw std::overflow_error("SGS: Переполнение при преобразовании координат для расчёта ковариации");
            double rho;
            if (term.kernel == Kernel::gaussian)
                rho = std::exp(-log20 * r2);
            else if (term.kernel == Kernel::exponential)
                rho = std::exp(-log20 * std::sqrt(r2));
            else {
                if (r2 >= 1)
                    continue;
                const double r = std::sqrt(r2);
                rho = (1 - r) * (1 - r) * (1 + 0.5 * r);
            }
            result += term.fraction * rho;
        }
        return result;
    }
};
}

inline double Covariance::sill() const { return detail::Model(*this).sill; }

inline double Covariance::value(Vec3 lag) const {
    detail::require(detail::finite(lag), "SGS: Смещение для расчёта ковариации должно быть конечным");
    const detail::Model prepared(*this);
    return prepared.sill * prepared.correlation(detail::to_eigen(lag));
}

class NormalScores {
    std::vector<double> values_, scores_;

    NormalScores() = default;

    static double lower_quantile(double p) {
        if (!(p > 0))
            throw std::range_error("SGS: Вероятность слишком мала для преобразования к нормальному распределению");
        if (p >= 0.5)
            return 0;
        double lo = -40, hi = 0;
        for (unsigned i = 0; i < 64; ++i) {
            const double mid = (lo + hi) * 0.5;
            if (0.5 * std::erfc(-mid * 0.70710678118654752440) < p)
                lo = mid;
            else
                hi = mid;
        }
        return (lo + hi) * 0.5;
    }

    static double interpolate(double x, const std::vector<double> &from, const std::vector<double> &to) {
        detail::require(std::isfinite(x), "SGS: Для преобразования требуется конечное число");
        if (from.empty())
            throw std::logic_error("SGS: Таблица преобразования к нормальному распределению пуста");
        if (x <= from.front())
            return to.front();
        if (x >= from.back())
            return to.back();
        const auto it = std::lower_bound(from.begin(), from.end(), x);
        const auto j = static_cast<std::size_t>(it - from.begin());
        if (*it == x)
            return to[j];
        const double a = from[j - 1], b = from[j], width = b - a;
        const double t = std::isfinite(width) ? (x - a) / width : (x * 0.5 - a * 0.5) / (b * 0.5 - a * 0.5);
        return (1 - t) * to[j - 1] + t * to[j];
    }

public:
    static NormalScores fit(const std::vector<double> &values, const std::vector<double> &weights = {}) {
        detail::require(weights.empty() || values.size() == weights.size(),
                        "SGS: Для преобразования нужна непустая выборка. Если заданы веса, их число должно совпадать с числом значений");
        std::vector<std::pair<double, double>> rows;
        double max_weight = 0;
        for (std::size_t i = 0; i < values.size(); ++i) {
            const double w = weights.empty() ? 1 : weights[i];
            detail::require(std::isfinite(values[i]) && std::isfinite(w) && w >= 0,
                            "SGS: Значение выборки не является конечным числом или неверно задан его вес");
            if (w > 0) {
                rows.emplace_back(values[i], w);
                max_weight = (std::max)(max_weight, w);
            }
        }
        std::sort(rows.begin(), rows.end());
        NormalScores table;
        std::vector<long double> mass;
        for (const auto &row : rows) {
            if (mass.empty() || row.first != table.values_.back()) {
                table.values_.push_back(row.first);
                mass.push_back(0);
            }
            mass.back() += static_cast<long double>(row.second) / max_weight;
        }
        detail::require(mass.size() >= 2, "SGS: Для преобразования нужны хотя бы два разных значения с положительными весами");
        std::vector<long double> upper(mass.size());
        long double total = 0;
        for (std::size_t i = mass.size(); i-- > 0;) {
            upper[i] = total + 0.5L * mass[i];
            total += mass[i];
        }
        long double prefix = 0;
        for (std::size_t i = 0; i < mass.size(); ++i) {
            const long double lower = prefix + 0.5L * mass[i];
            prefix += mass[i];
            const double q = lower_quantile(static_cast<double>((std::min)(lower, upper[i]) / total));
            const double score = lower <= upper[i] ? q : -q;
            if (i && score <= table.scores_.back())
                throw std::range_error("SGS: Точности вычислений недостаточно для учёта заданных весов при преобразовании");
            table.scores_.push_back(score);
        }
        return table;
    }

    double forward(double value) const { return interpolate(value, values_, scores_); }

    double inverse(double score) const { return interpolate(score, scores_, values_); }

    bool contains(double value) const {
        return !values_.empty() && value >= values_.front() && value <= values_.back();
    }
};

namespace detail {

inline constexpr double search_limit = 1 + 16 * std::numeric_limits<double>::epsilon();

struct KdNode {
    Vector position;
    std::size_t cell, informed_count = 0;
    Eigen::Index axis = 0;
};

using Neighbor = std::pair<double, std::size_t>;
using Heap = std::priority_queue<Neighbor>;

class KdTree {
    std::vector<KdNode> nodes_;

    static std::size_t middle(std::size_t lo, std::size_t hi) { return lo + (hi - lo) / 2; }

    void build(std::size_t lo, std::size_t hi, std::vector<std::size_t> &tree_positions) {
        if (lo == hi)
            return;
        Vector low = nodes_[lo].position, high = low;
        for (std::size_t i = lo + 1; i < hi; ++i) {
            low = low.cwiseMin(nodes_[i].position);
            high = high.cwiseMax(nodes_[i].position);
        }
        Eigen::Index axis;
        (high - low).maxCoeff(&axis);
        const std::size_t mid = middle(lo, hi);
        std::nth_element(nodes_.begin() + lo, nodes_.begin() + mid, nodes_.begin() + hi,
                         [axis](const KdNode &a, const KdNode &b) {
                             const double x = a.position[axis], y = b.position[axis];
                             return x == y ? a.cell < b.cell : x < y;
                         });
        nodes_[mid].axis = axis;
        tree_positions[nodes_[mid].cell] = mid;
        build(lo, mid, tree_positions);
        build(mid + 1, hi, tree_positions);
    }

    static double radius2(const Heap &heap, std::size_t cap) {
        return heap.size() == cap ? heap.top().first : search_limit;
    }

    void visit(std::size_t lo, std::size_t hi, const Vector &target, std::size_t cap,
               const std::vector<double> &known, Heap &heap) const {
        if (lo == hi)
            return;
        const std::size_t mid = middle(lo, hi);
        const auto &node = nodes_[mid];
        if (!node.informed_count)
            return;
        const Vector diff = target - node.position;
        const double plane = diff[node.axis];
        if (std::isfinite(known[node.cell])) {
            const double dist = squared_length(diff);
            const Neighbor candidate{dist, node.cell};
            if (heap.size() < cap ? dist <= search_limit : candidate < heap.top()) {
                heap.push(candidate);
                if (heap.size() > cap)
                    heap.pop();
            }
        }
        const bool left = plane <= 0;
        visit(left ? lo : mid + 1, left ? mid : hi, target, cap, known, heap);
        if (plane * plane <= radius2(heap, cap))
            visit(left ? mid + 1 : lo, left ? hi : mid, target, cap, known, heap);
    }

public:
    void add(const Vector &position, std::size_t cell) {
        nodes_.push_back({position, cell});
    }

    void build(std::vector<std::size_t> &tree_positions) { build(0, nodes_.size(), tree_positions); }

    void mark(std::size_t slot) {
        std::size_t lo = 0, hi = nodes_.size();
        for (;;) {
            const std::size_t mid = middle(lo, hi);
            ++nodes_[mid].informed_count;
            if (mid == slot)
                return;
            if (slot < mid)
                hi = mid;
            else
                lo = mid + 1;
        }
    }

    void nearest(std::size_t slot, std::size_t cap, const std::vector<double> &known,
                 std::vector<std::size_t> &out) const {
        Heap heap;
        visit(0, nodes_.size(), nodes_[slot].position, cap, known, heap);
        out.resize(heap.size());
        for (std::size_t i = out.size(); i-- > 0;) {
            out[i] = heap.top().second;
            heap.pop();
        }
    }
};

using Index3 = Eigen::Matrix<std::int64_t, 3, 1>;

inline Index3 coordinates(const Grid &grid, std::size_t cell) {
    const auto row = cell / grid.nx;
    return {std::int64_t(cell % grid.nx), std::int64_t(row % grid.ny), std::int64_t(row / grid.ny)};
}

inline Index3 last_indices(const Grid &grid) {
    return {std::int64_t(grid.nx - 1), std::int64_t(grid.ny - 1), std::int64_t(grid.nz - 1)};
}

class Neighborhood {
    struct Offset {
        int x, y, z;
        double distance2;
    };
    const Grid &grid_;
    const std::vector<int> &regions_;
    std::map<int, KdTree> trees_;
    std::vector<std::size_t> tree_positions_;
    std::vector<Vector> positions_;
    std::vector<Offset> offsets_;
    std::vector<Neighbor> candidates_;
    double slack_ = 0;

    int region(std::size_t cell) const { return regions_.empty() ? 0 : regions_[cell]; }

    bool prepare_offsets(const Frame &frame, const Ellipsoid &search) {
        constexpr int max_box_cells = 32768;
        if (!regions_.empty()) {
            const int first = regions_.front();
            const auto same_region = [first](int id) { return id == first; };
            if (first < 0 || !std::all_of(regions_.begin(), regions_.end(), same_region))
                return false;
        }
        const Vector step = to_eigen(grid_.spacing);
        const Vector last = last_indices(grid_).cast<double>();
        const double shortest = to_eigen(search.ranges).minCoeff();
        if (shortest < (std::numeric_limits<double>::min)())
            return false;
        const double scale = last.cwiseProduct(step).maxCoeff() / shortest;
        slack_ = 256 * std::numeric_limits<double>::epsilon() * (1 + scale);
        if (slack_ > 1e-4)
            return false;
        const Vector bounds = (frame.bounds() * (1 + slack_)).cwiseQuotient(step);
        const Vector radius = bounds.array().ceil().matrix().cwiseMin(last);
        if ((2 * radius.array() + 1).prod() > max_box_cells)
            return false;
        const Eigen::Vector3i r = radius.cast<int>();
        for (int z = -r.z(); z <= r.z(); ++z)
            for (int y = -r.y(); y <= r.y(); ++y)
                for (int x = -r.x(); x <= r.x(); ++x) {
                    const double d2 = squared_length(frame.normalize(Vector(x, y, z).cwiseProduct(step)));
                    if ((x || y || z) && d2 <= search_limit + slack_)
                        offsets_.push_back({x, y, z, d2});
                }
        std::sort(offsets_.begin(), offsets_.end(), [](const Offset &a, const Offset &b) {
            return a.distance2 < b.distance2;
        });
        return true;
    }

public:
    Neighborhood(const Grid &grid, const Ellipsoid &search, const std::vector<int> &regions,
                 const std::vector<double> &known)
        : grid_(grid), regions_(regions) {
        const Frame frame(search);
        const bool scan = prepare_offsets(frame, search);
        if (scan)
            positions_.resize(known.size());
        else
            tree_positions_.resize(known.size());
        for (std::size_t cell = 0; cell < known.size(); ++cell) {
            if (region(cell) < 0)
                continue;
            const Vector lag = coordinates(grid, cell).cast<double>().cwiseProduct(to_eigen(grid.spacing));
            const Vector position = frame.normalize(lag);
            require(position.allFinite(), "SGS: Размер сетки превышает допустимый диапазон координат поиска");
            if (scan)
                positions_[cell] = position;
            else
                trees_[region(cell)].add(position, cell);
        }
        if (!scan) {
            for (auto &domain : trees_)
                domain.second.build(tree_positions_);
            for (std::size_t cell = 0; cell < known.size(); ++cell)
                if (std::isfinite(known[cell]))
                    mark(cell);
        }
    }

    void mark(std::size_t cell) {
        if (!tree_positions_.empty())
            trees_.at(region(cell)).mark(tree_positions_[cell]);
    }

    void nearest(std::size_t cell, std::size_t cap, const std::vector<double> &known,
                 std::vector<std::size_t> &out) {
        if (!tree_positions_.empty()) {
            trees_.at(region(cell)).nearest(tree_positions_[cell], cap, known, out);
            return;
        }
        const Index3 p = coordinates(grid_, cell);
        candidates_.clear();
        double cutoff = search_limit + slack_;
        for (const auto &offset : offsets_) {
            if (offset.distance2 > cutoff)
                break;
            const auto x = std::size_t(p.x() + offset.x), y = std::size_t(p.y() + offset.y);
            const auto z = std::size_t(p.z() + offset.z);
            if (x >= grid_.nx || y >= grid_.ny || z >= grid_.nz)
                continue;
            const auto other = x + grid_.nx * (y + grid_.ny * z);
            if (!std::isfinite(known[other]))
                continue;
            const double d2 = squared_length(positions_[cell] - positions_[other]);
            if (d2 > search_limit)
                continue;
            candidates_.emplace_back(d2, other);
            if (candidates_.size() == cap)
                cutoff = offset.distance2 + 2 * slack_;
        }
        std::sort(candidates_.begin(), candidates_.end());
        out.resize((std::min)(cap, candidates_.size()));
        for (std::size_t i = 0; i < out.size(); ++i)
            out[i] = candidates_[i].second;
    }
};

class CorrelationCache {
    const Model &model_;
    Vector step_;
    Index3 radius_, width_;
    std::vector<double> table_;

public:
    CorrelationCache(const Grid &grid, const Model &model)
        : model_(model), step_(to_eigen(grid.spacing)),
          radius_(last_indices(grid).cwiseMin(Index3(32, 32, 8))),
          width_(2 * radius_ + Index3::Ones()), table_(std::size_t(width_.prod()), -1.) {}

    double operator()(const Index3 &lag) {
        const auto compute = [&] { return model_.correlation(lag.cast<double>().cwiseProduct(step_)); };
        if ((lag.array().abs() > radius_.array()).any())
            return compute();
        const Index3 index = lag + radius_;
        auto &value = table_[index.x() + width_.x() * (index.y() + width_.y() * index.z())];
        if (value < 0)
            value = compute();
        return value;
    }
};

struct Conditional {
    double mean, variance;
};

class KrigingWorkspace {
    const Grid &grid_;
    const Model &model_;
    CorrelationCache correlation_;
    std::vector<Index3> locations_;
    Eigen::MatrixXd matrix_, rhs_;

    Eigen::Index assemble(std::size_t cell, const std::vector<std::size_t> &neighbors,
                          const std::vector<double> &known, double center, bool ordinary) {
        const auto count = neighbors.size();
        if (count > locations_.size()) {
            constexpr auto max_entries = (std::min)(std::size_t((std::numeric_limits<Eigen::Index>::max)()),
                                                     (std::numeric_limits<std::size_t>::max)() / sizeof(double));
            if (count > max_entries / count)
                throw std::length_error("SGS: Матрица кригинга слишком велика");
            const auto capacity = static_cast<Eigen::Index>(count);
            matrix_.resize(capacity, capacity);
            rhs_.resize(capacity, 3);
            locations_.resize(count);
        }
        const auto n = static_cast<Eigen::Index>(count);
        const Index3 target_cell = coordinates(grid_, cell);
        for (Eigen::Index i = 0; i < n; ++i)
            locations_[i] = coordinates(grid_, neighbors[i]);

        for (Eigen::Index j = 0; j < n; ++j) {
            matrix_(j, j) = 1.;
            for (Eigen::Index i = j + 1; i < n; ++i)
                matrix_(i, j) = correlation_(locations_[i] - locations_[j]);
            rhs_(j, 0) = correlation_(locations_[j] - target_cell);
            rhs_(j, 1) = known[neighbors[j]] - center;
        }
        if (ordinary)
            rhs_.col(2).head(n).setOnes();
        return n;
    }

public:
    KrigingWorkspace(const Grid &grid, const Model &model)
        : grid_(grid), model_(model), correlation_(grid, model) {}

    Conditional condition(const Options &opt, std::size_t cell, const std::vector<std::size_t> &neighbors,
                          const std::vector<double> &known) {
        if (neighbors.empty())
            return {opt.mean, model_.sill};
        const bool ordinary = opt.kriging == Kriging::ordinary;
        const double center = ordinary ? known[neighbors.front()] : opt.mean;
        const auto n = assemble(cell, neighbors, known, center, ordinary);

        auto K = matrix_.topLeftCorner(n, n);
        auto rhs = rhs_.topLeftCorner(n, ordinary ? 3 : 2);
        Eigen::LLT<Eigen::Ref<Eigen::MatrixXd>, Eigen::Lower> chol(K);
        if (chol.info() != Eigen::Success)
            throw std::runtime_error("SGS: С учётом точности вычислений матрица ковариации не является положительно определённой");
        for (Eigen::Index j = 0; j < rhs.cols(); ++j) {
            auto column = rhs.col(j);
            chol.matrixL().solveInPlace(column);
        }
        const auto target = rhs.col(0), residual = rhs.col(1);
        const double squared = target.squaredNorm();
        double mean = center + target.dot(residual), variance = 1 - squared;
        if (ordinary) {
            const auto ones = rhs.col(2);
            const double delta = 1 - target.dot(ones);
            const double norm = ones.squaredNorm();
            if (!(norm > 0 && std::isfinite(norm)))
                throw std::runtime_error("SGS: Расчёт обычного кригинга численно неустойчив");
            mean += (delta / norm) * ones.dot(residual);
            variance += (delta / norm) * delta;
        }
        const double tolerance = 64 * std::numeric_limits<double>::epsilon() * double(n) * (1 + squared);
        if (!std::isfinite(variance) || variance < -tolerance)
            throw std::runtime_error("SGS: Недопустимая условная дисперсия. Проверьте обусловленность матрицы ковариации");
        variance = (std::max)(0.0, variance) * model_.sill;
        if (!std::isfinite(mean) || !std::isfinite(variance))
            throw std::overflow_error("SGS: Переполнение при расчёте условного среднего или дисперсии");
        return {mean, variance};
    }
};

class Colocated {
    Statistics secondary_;
    double rho_, mean_, scale_;

public:
    Colocated(const Options &options, double sill, const std::vector<double> &secondary,
              const std::vector<double> &known, const std::vector<int> &regions)
        : rho_(options.correlation_coefficient), mean_(options.mean), scale_(std::sqrt(sill)) {
        require(secondary.size() == known.size(), "SGS: Размер дополнительной сетки не совпадает с размером основной");
        std::vector<double> active, primary_pairs, secondary_pairs;
        for (std::size_t i = 0; i < secondary.size(); ++i) {
            if (!regions.empty() && regions[i] < 0) continue;
            require(std::isfinite(secondary[i]), "SGS: Значение дополнительной переменной должно быть конечным числом");
            active.push_back(secondary[i]);
            if (options.estimate_correlation && std::isfinite(known[i])) {
                primary_pairs.push_back(known[i]);
                secondary_pairs.push_back(secondary[i]);
            }
        }
        secondary_ = gaussian_surface::marginal::statistics(active);
        require(secondary_.standard_deviation > 0, "SGS: Все значения дополнительной сетки одинаковы");
        if (options.estimate_correlation)
            rho_ = gaussian_surface::marginal::correlation(primary_pairs, secondary_pairs);
        else
            require(std::abs(rho_) <= 1., "SGS: Коэффициент корреляции должен быть в диапазоне от −1 до 1");
    }

    Conditional condition(Conditional prior, double secondary) const {
        if (rho_ == 0.) return prior;
        const double y = (secondary - secondary_.mean) / secondary_.standard_deviation;
        const double noise = 1. - rho_*rho_;
        if (noise == 0.) return {mean_ + scale_*rho_*y, 0.};
        const double relative = prior.variance / scale_ / scale_;
        const double denominator = noise + rho_*rho_*relative;
        const double gain = rho_*relative / denominator;
        return {prior.mean + gain * (scale_*y - rho_*(prior.mean - mean_)),
                prior.variance * (noise / denominator)};
    }
};

inline std::vector<double> simulate_field(const Grid &grid, const Covariance &covariance,
                                         Options options, const std::vector<CellData> &hard,
                                         const std::vector<int> &regions, const NormalScores *transform,
                                         const std::vector<double> *base, const std::vector<double> &secondary) {
    const std::size_t count = grid.nx * grid.ny * grid.nz;
    require(!base || base->size() == count, "SGS: Размер базовой поверхности не совпадает с размером сетки");
    require(regions.empty() || regions.size() == count, "SGS: Размер массива областей не совпадает с размером сетки");
    require(std::isfinite(options.mean) && options.max_neighbors > 0 &&
                (options.kriging == Kriging::simple || options.kriging == Kriging::ordinary),
            "SGS: Неверно заданы среднее значение, тип кригинга или максимальное число соседей");
    gaussian_surface::marginal::validate(options);
    const bool use_scores = options.distribution != Distribution::gaussian;
    require(!transform || !use_scores, "SGS: Выберите что-то одно — таблицу преобразования или распределение");
    Model model(covariance);
    auto region = [&regions](std::size_t cell) { return regions.empty() ? 0 : regions[cell]; };
    std::vector<double> values(count, std::numeric_limits<double>::quiet_NaN());

    for (const CellData &datum : hard) {
        require(datum.cell < count && region(datum.cell) >= 0,
                "SGS: Ячейка с заданным значением не существует или неактивна");
        require(std::isfinite(datum.value) && (!transform || transform->contains(datum.value)),
                "SGS: Заданное значение должно быть конечным и попадать в диапазон преобразования");
        double &existing = values[datum.cell];
        require(std::isnan(existing) || existing == datum.value,
                "SGS: В одной ячейке заданы разные значения");
        existing = datum.value;
    }

    std::vector<std::size_t> path;
    std::vector<double> samples;
    if (use_scores)
        samples.reserve(hard.size());

    for (std::size_t cell = 0; cell < count; ++cell) {
        if (region(cell) < 0)
            continue;
        double &value = values[cell];
        if (base)
            require(std::isfinite((*base)[cell]), "SGS: Значение базовой поверхности в активной ячейке должно быть конечным числом");
        if (std::isnan(value)) {
            path.push_back(cell);
            continue;
        }
        if (base) {
            value -= (*base)[cell];
            if (!std::isfinite(value)) {
                if (use_scores)
                    throw std::invalid_argument("SGS: Выборка для оценки распределения содержит бесконечное или неопределённое значение");
                throw std::overflow_error("SGS: Переполнение при вычитании базовой отметки из заданного значения");
            }
        }
        if (use_scores)
            samples.push_back(value);
        else if (transform)
            value = transform->forward(value);
    }

    std::optional<gaussian_surface::marginal::ScoreTransform> scores;
    if (use_scores) {
        scores.emplace(options, std::move(samples));
        for (double &value : values) {
            if (std::isnan(value))
                continue;
            value = scores->forward(value);
            require(std::isfinite(value), "SGS: Переполнение при преобразовании к нормальному распределению");
        }
        model.sill = 1.;
        options.mean = 0.;
    }

    Neighborhood search(grid, options.search, regions, values);
    std::optional<Colocated> colocated;
    if (options.colocated_cokriging)
        colocated.emplace(options, model.sill, secondary, values, regions);

    std::mt19937_64 rng(options.seed);
    std::shuffle(path.begin(), path.end(), rng);
    std::normal_distribution<double> normal;
    std::vector<std::size_t> neighbors;
    KrigingWorkspace solver(grid, model);

    for (std::size_t cell : path) {
        search.nearest(cell, options.max_neighbors, values, neighbors);
        auto moments = solver.condition(options, cell, neighbors, values);
        if (colocated)
            moments = colocated->condition(moments, secondary[cell]);
        values[cell] = moments.mean + std::sqrt(moments.variance) * normal(rng);
        if (!std::isfinite(values[cell]))
            throw std::overflow_error("SGS: Переполнение при расчёте моделируемого значения");
        search.mark(cell);
    }

    if (base || transform || scores) {
        for (std::size_t cell : path) {
            if (scores)
                values[cell] = scores->inverse(values[cell]);
            else if (transform)
                values[cell] = transform->inverse(values[cell]);
            if (base)
                values[cell] += (*base)[cell];
            if (!std::isfinite(values[cell]))
                throw std::overflow_error("SGS: Переполнение при обратном преобразовании значений");
        }
        for (const CellData &datum : hard)
            values[datum.cell] = datum.value;
    }
    return values;
}
}

inline std::vector<double> simulate(const Grid &grid, const Covariance &covariance,
                                    const Options &options = {}, const std::vector<CellData> &hard = {},
                                    const std::vector<int> &regions = {},
                                    const NormalScores *transform = nullptr,
                                    const std::vector<double> &secondary = {}) {
    grid.validate();
    return detail::simulate_field(grid, covariance, options, hard, regions, transform, nullptr, secondary);
}

struct SurfaceGrid {
    std::size_t nx, ny;
    double x0, y0, dx, dy;
};

inline std::vector<double> simulate_surface(const SurfaceGrid &grid, const std::vector<double> &base,
                                            const Covariance &covariance, const Options &options = {},
                                            const std::vector<CellData> &hard = {},
                                            const std::vector<int> &regions = {},
                                            const std::vector<double> &secondary = {}) {
    const Grid layer{grid.nx, grid.ny, 1, {grid.x0, grid.y0, 0}, {grid.dx, grid.dy, 1}};
    layer.validate();
    return detail::simulate_field(layer, covariance, options, hard, regions, nullptr, &base, secondary);
}

struct SurfaceCellGrid {
    std::size_t nx, ny;
    double minx, maxx, miny, maxy;
};

struct SurfacePoint {
    double x, y, value;
    double weight = 1;
};

namespace detail {

struct SurfaceCells {
    Grid layer;
    std::vector<CellData> hard;
};

inline SurfaceCells prepare_surface_cells(const SurfaceCellGrid &grid, const std::vector<SurfacePoint> &points) {
    require(grid.nx && grid.ny, "SGS: Число ячеек поверхности по каждой оси должно быть положительным");
    const double dx = (grid.maxx - grid.minx) / double(grid.nx);
    const double dy = (grid.maxy - grid.miny) / double(grid.ny);
    const Grid layer{grid.nx, grid.ny, 1, {grid.minx + dx / 2, grid.miny + dy / 2, 0}, {dx, dy, 1}};
    layer.validate();

    auto cell_index = [](double coordinate, double minimum, double maximum, double step,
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
    };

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

    std::map<std::size_t, WeightedMean> cells;
    for (const SurfacePoint &point : points) {
        require(std::isfinite(point.value) && std::isfinite(point.weight) && point.weight >= 0,
                "SGS: Отметка точки должна быть конечным числом, а вес — конечным и неотрицательным");
        const auto ix = cell_index(point.x, grid.minx, grid.maxx, dx, grid.nx);
        const auto iy = cell_index(point.y, grid.miny, grid.maxy, dy, grid.ny);
        if (point.weight > 0)
            cells[iy * grid.nx + ix].add(point.value, point.weight);
    }

    std::vector<CellData> hard;
    hard.reserve(cells.size());
    for (const auto &cell : cells)
        hard.push_back({cell.first, static_cast<double>(cell.second.mean)});
    return {layer, std::move(hard)};
}
}

inline Statistics estimate_statistics(const SurfaceCellGrid &grid, const std::vector<double> &base,
                                      const std::vector<SurfacePoint> &points, const std::vector<int> &regions = {}) {
    const auto cells = detail::prepare_surface_cells(grid, points);
    detail::require(base.size() == grid.nx * grid.ny, "SGS: Размер базовой поверхности не совпадает с размером сетки");
    detail::require(regions.empty() || regions.size() == base.size(), "SGS: Размер массива областей не совпадает с размером сетки");
    std::vector<double> samples;
    samples.reserve(cells.hard.size());
    for (const auto &datum : cells.hard) {
        detail::require(regions.empty() || regions[datum.cell] >= 0, "SGS: Контрольная точка попала в неактивную ячейку");
        const double value = datum.value - base[datum.cell];
        detail::require(std::isfinite(value), "SGS: Выборка для оценки распределения содержит бесконечное или неопределённое значение");
        samples.push_back(value);
    }
    return gaussian_surface::marginal::statistics(samples);
}

inline std::vector<double> simulate_surface_cells(const SurfaceCellGrid &grid,
                                                  const std::vector<double> &base,
                                                  const std::vector<SurfacePoint> &points,
                                                  const Covariance &covariance,
                                                  const Options &options = {},
                                                  const std::vector<int> &regions = {},
                                                  const std::vector<double> &secondary = {}) {
    const auto cells = detail::prepare_surface_cells(grid, points);
    return detail::simulate_field(cells.layer, covariance, options, cells.hard, regions, nullptr, &base, secondary);
}

}
#endif
