#ifndef GAUSSIAN_SURFACE_SGS_HPP
#define GAUSSIAN_SURFACE_SGS_HPP

// Independent sequential Gaussian simulation on a Cartesian 3-D grid, C++17 and Eigen 3.4.
// A random path visits every active, unknown cell. Each draw conditions on
// exact cell observations and earlier draws in its region and search ellipsoid.
// The optional empirical transform maps the property to/from Gaussian scores.
// Example in a function body (after including this header):
//   sgs::Grid grid{40,30,8,{0,0,0},{10,10,1}};
//   sgs::Covariance cov{0.1,{{sgs::Kernel::spherical,0.9,{{80,35,5},30,0,0}}}};
//   sgs::Options opt; opt.seed=42; opt.search={{100,60,8},30,0,0};
//   auto table=sgs::NormalScores::fit({0.08,0.12,0.16,0.20,0.24});
//   auto porosity=sgs::simulate(grid,cov,opt,{{grid.index(2,3,0),0.16}}, {}, &table);
// Use a representative distribution for fit(); use different seeds for an ensemble.
// See docs/sgs.md for methodology. SLB describes the 2024.1 retirement of GSLIB
// under "Property Modeling" in the cumulative Petrel 2024.5 release notes:
// https://www.software.slb.com/software-news/support-news/petrel/petrel-studio-2024-5

/*
 * Последовательное гауссовское моделирование непрерывного свойства
 *
 * После осреднения каротажа до масштаба ячейки задайте по одному точному значению
 * свойства на ячейку. Для пористости опорное распределение берут из представительной
 * совокупности осреднённых значений той же фации и зоны. NormalScores::fit группирует
 * совпадающие значения, находит середину вероятностной массы группы и применяет
 * обратную функцию распределения стандартной нормали. Веса задают вклад в это
 * распределение. Для моделирования нормальных скоров обычно берут mean=0 и sill=1.
 * Если данные уже в нужном гауссовском пространстве, параметр transform опускают.
 *
 * Структуры ковариации суммируются. Для лага h в локальных осях структуры
 * r² = (h1/a)² + (h2/b)² + (h3/c)². При h≠0 каждая структура даёт вклад
 * partial_sill * rho(r). Сферическая rho=(1-r)²(1+r/2) при r<1, далее 0.
 * Экспоненциальная rho=exp(-ln(20)r), гауссовская rho=exp(-ln(20)r²).
 * C(0) равно сумме partial_sill и nugget. Полувариограмма gamma(h)=C(0)-C(h).
 * Эллипсоид поиска задаётся отдельно. Ближайшие соседи выбираются по расстоянию
 * в его нормированных координатах, на равном вычисленном расстоянии — по индексу.
 *
 * На каждом шаге d объединяет значения ближайших наблюдений и уже заполненных
 * ячеек своего региона. Пусть Kij=C(ui-uj), ci=C(ui-u). В простом кригинге
 * решается K w=c. Условное среднее m=mean+w'(d-mean*1), дисперсия v=C(0)-w'c.
 * В обычном кригинге K w+lambda*1=c и 1'w=1, тогда m=w'd, v=C(0)-w'c-lambda.
 * Следующее значение равно m+sqrt(v)*epsilon при независимом epsilon~N(0,1).
 * При пустой окрестности используются options.mean и полная априорная дисперсия.
 * Холецкий применяется к нормированной K. Потеря положительной определённости
 * порождает исключение. Ограничение соседей приближает полное обусловливание.
 *
 * Регионы с разными ID изолированы. Для разных гистограмм или вариограмм выполняют
 * отдельный вызов на каждый домен. Обратное преобразование ограничено минимумом
 * и максимумом таблицы, поэтому на границах возможны скопления значений. Для QC
 * проверьте точное воспроизведение скважинных ячеек, гистограммы по доменам,
 * направленные вариограммы скоров и разброс в ансамбле с разными seed. Идентичная
 * сборка с теми же параметрами и seed воспроизводит реализацию. Операции shuffle
 * и normal_distribution зависят от стандартной библиотеки C++.
 *
 * Эта реализация задаёт собственные численные соглашения для декартовой сетки.
 * В Petrel скважинные кривые сначала осредняют в ячейках (Scale up well logs).
 * В Petrophysical modeling выбирают свойство, зону/фацию, метод Sequential Gaussian
 * simulation, вариограмму и распределение. В практикуме KAU для пористости Ness 2
 * использованы экспоненциальная модель, дальности 3500/1500/10 и азимут 25 градусов.
 * Это настройки одного упражнения. В работе по Montney пористость откалибровали
 * по керну, осреднили в ячейках и смоделировали SGS на сетке 75 x 75 x 1.6 м.
 * Для проницаемости авторы применили установленную зависимость от пористости.
 * Историческая программа SGSIM описана в GSLIB, 2-е изд., раздел V.7.2. Сборка
 * Petrel, параметры поиска, геометрия и хвосты распределения важны для сравнения.
 * Численный эталон этого файла — условный гауссов закон на малой сетке.
 * KAU, практикум по Petrel, раздел 11.2
 * https://www.kau.edu.sa/Files/0002053/Subjects/Week11.pdf#page=3
 * Clarkson и др., Montney, раздел 2.1.1
 * https://www.mdpi.com/1996-1073/14/19/6007
 * Deutsch и Journel, историческое описание GSLIB
 * https://claytonvdeutsch.com/wp-content/uploads/2019/03/GSLIB-Book-Second-Edition.pdf
 * SLB, Petrel Petrophysical Modeling
 * https://www.slb.com/products-and-services/delivering-digital-at-scale/software/petrel-subsurface-software/petrel/petrel-geology-and-modeling/petrel-petrophysical-modeling
 * R. Ortiz, C. V. Deutsch, Multivariate Gaussian Distribution (2022), раздел SGS
 * https://geostatisticslessons.com/pdfs/multigaussian.pdf
 */

#include <Eigen/Cholesky>
#include <Eigen/Core>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <queue>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

// Keep this block identical in sgs.hpp and surface_grfs.hpp. Either header
// works alone, and the shared guard preserves type identity in both orders.
#ifndef GAUSSIAN_SURFACE_DISTRIBUTION_HPP
#define GAUSSIAN_SURFACE_DISTRIBUTION_HPP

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
            "Distribution: invalid distribution");
    require(options.distribution != Distribution::gaussian || (!options.minimum && !options.maximum),
            "Distribution: distribution bounds require normal or empirical mode");
}

inline Statistics statistics(const std::vector<double>& data) {
    require(!data.empty(), "Distribution: estimating a distribution requires control points");
    const auto ends = std::minmax_element(data.begin(), data.end());
    // Center before accumulating to retain small variations at large datums.
    long double sum = 0;
    for (double z : data) sum += static_cast<long double>(z) - data.front();
    const long double mean = data.front() + sum / data.size();
    long double norm = 0;
    for (double z : data) norm = std::hypot(norm, z - mean);
    const double sd = static_cast<double>(norm / std::sqrt(static_cast<long double>(data.size())));
    require(std::isfinite(mean) && std::isfinite(sd), "Distribution: statistics overflow");
    return {static_cast<double>(mean), sd, *ends.first, *ends.second};
}

// Both algorithms estimate Pearson correlation in their simulation space.
// Subtract a reference before centering to resolve small variations on a large datum.
inline double correlation(const std::vector<double>& x, const std::vector<double>& y) {
    require(x.size() == y.size() && x.size() >= 2, "Correlation requires at least two paired observations");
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
    require(xx > 0. && yy > 0., "Correlation requires variation in both paired variables");
    const double rho = static_cast<double>(xy / (std::sqrt(xx) * std::sqrt(yy)));
    require(std::isfinite(rho), "Correlation overflow");
    return std::clamp(rho, -1., 1.);
}

class ScoreTransform {
    std::vector<double> values_, ranks_;
    double mean_ = 0., sd_ = 1.;
    double cdf_start_ = 0., mass_ = 1.;
    bool reflected_ = false, truncated_ = false;

    static double cdf(double z) { return 0.5 * std::erfc(-z / std::sqrt(2.)); }

    static double quantile(double p) {
        // Work in the smaller tail to avoid cancellation near probability one.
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
                require(value >= 0., "Distribution: relative expansion must be nonnegative");
                const double margin = (stats.maximum - stats.minimum) * (value / 100.);
                value = low ? stats.minimum - margin : stats.maximum + margin;
            }
            require(std::isfinite(value), "Distribution: invalid distribution bound");
            return value;
        };
        if (opt.minimum) lower = bound(*opt.minimum, opt.minimum_relative, true);
        else if (empirical) lower = stats.minimum;
        if (opt.maximum) upper = bound(*opt.maximum, opt.maximum_relative, false);
        else if (empirical) upper = stats.maximum;
        require(lower <= upper, "Distribution: reversed distribution bounds");
        for (double z : data)
            require(z >= lower && z <= upper, "Distribution: observation outside distribution bounds");

        if (empirical) {
            std::sort(data.begin(), data.end());
            // A repeated value has a single score at the midpoint of its rank interval.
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
        require(std::isfinite(sd_) && sd_ >= 0., "Distribution: invalid standard deviation");
        if (sd_ == 0.) {
            require(mean_ >= lower && mean_ <= upper, "Distribution: constant mean outside bounds");
            for (double z : data) require(z == mean_, "Distribution: zero deviation conflicts with controls");
            return;
        }
        truncated_ = opt.minimum || opt.maximum;
        if (!truncated_) return;
        require(lower < upper, "Distribution: truncated normal requires a nonempty interval");
        // Reflect positive intervals into the left tail, including e.g. [9,10].
        reflected_ = lower > mean_;
        const double a = (lower-mean_)/sd_, b = (upper-mean_)/sd_;
        cdf_start_ = cdf(reflected_ ? -b : a);
        mass_ = cdf(reflected_ ? -a : b) - cdf_start_;
        require(mass_ > 0., "Distribution: unresolved truncated normal probability");
    }

    // Only observed quantities are passed through the forward transform.
    double forward(double z) const {
        if (!values_.empty()) {
            const auto it = std::lower_bound(values_.begin(), values_.end(), z);
            require(it != values_.end() && *it == z, "Distribution: empirical score requires a sample value");
            return quantile(ranks_[static_cast<std::size_t>(it - values_.begin())]);
        }
        if (sd_ == 0.) return 0.;
        const double score = (z - mean_) / sd_;
        if (!truncated_) return score;
        const double p = (cdf(reflected_ ? -score : score) - cdf_start_) / mass_;
        // Finite endpoint scores keep the kriging right-hand side finite.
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

} // namespace gaussian_surface::marginal

#endif // GAUSSIAN_SURFACE_DISTRIBUTION_HPP

namespace sgs {

struct Vec3 {
    double x = 0, y = 0, z = 0;
};

namespace detail {
inline void require(bool ok, const char *message) {
    if (!ok)
        throw std::invalid_argument(message);
}
inline bool finite(Vec3 v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }
inline std::size_t product(std::size_t a, std::size_t b) {
    if (a && b > (std::numeric_limits<std::size_t>::max)() / a)
        throw std::length_error("SGS size exceeds size_t");
    return a * b;
}
} // namespace detail

struct Grid {
    std::size_t nx = 1, ny = 1, nz = 1;
    Vec3 origin{}; // Centre of (0,0,0); Cartesian X east, Y north, Z up.
    Vec3 spacing{1, 1, 1};

    std::size_t size() const {
        detail::require(nx && ny && nz, "SGS grid dimensions must be positive");
        return detail::product(detail::product(nx, ny), nz);
    }
    void validate() const {
        (void)size();
        detail::require(detail::finite(origin) && detail::finite(spacing) && spacing.x > 0 &&
                            spacing.y > 0 && spacing.z > 0,
                        "SGS grid needs finite origin and positive finite spacing");
        auto check_axis = [](std::size_t count, double first, double step) {
            const double extent = double(count - 1) * step;
            const double last = std::fma(double(count - 1), step, first);
            detail::require(std::isfinite(extent) && std::isfinite(last), "SGS grid coordinates overflow");
            if (count == 1)
                return;
            const double magnitude = (std::max)(std::fabs(first), std::fabs(last));
            const double resolution = magnitude - std::nextafter(magnitude, 0.0);
            detail::require(last > first && step >= resolution && double(count - 1) < 0x1p52,
                            "SGS grid spacing is unresolved at this coordinate magnitude");
        };
        check_axis(nx, origin.x, spacing.x);
        check_axis(ny, origin.y, spacing.y);
        check_axis(nz, origin.z, spacing.z);
    }
    std::size_t index(std::size_t i, std::size_t j, std::size_t k) const {
        (void)size();
        if (i >= nx || j >= ny || k >= nz)
            throw std::out_of_range("SGS grid index");
        return i + nx * (j + ny * k);
    }
    // Explicit assignment to the containing voxel. Lower faces are inclusive,
    // upper faces exclusive. Upscale multiple log samples externally first.
    std::size_t cell_at(Vec3 point) const {
        validate();
        auto cell = [](double x, double first, double step, std::size_t count) {
            const double coordinate = (x - first) / step;
            double i = std::floor(coordinate);
            if (coordinate - i >= 0.5)
                ++i;
            if (!(i >= 0 && i < double(count)))
                throw std::out_of_range("SGS point outside grid");
            return static_cast<std::size_t>(i);
        };
        return index(cell(point.x, origin.x, spacing.x, nx), cell(point.y, origin.y, spacing.y, ny),
                     cell(point.z, origin.z, spacing.z, nz));
    }
};

// Semiaxes in the same length units as the grid. Azimuth rotates from north
// towards east. Positive dip tilts the first axis down. Positive roll rotates
// the second axis (initially horizontal, left of the first) towards the third
// axis (initially up when dip is zero), around the first by the right-hand rule.
struct Ellipsoid {
    Vec3 ranges{1, 1, 1};
    double azimuth_deg = 0, dip_deg = 0, roll_deg = 0;
};
enum class Kernel { spherical, exponential, gaussian };
struct Structure {
    Kernel kernel = Kernel::spherical;
    double partial_sill = 1;
    Ellipsoid geometry{};
};
struct Covariance {
    double nugget = 0; // Independent cell-scale variance, including at observed cells.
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
    double mean = 0; // Known constant for SK; unconditional fallback for OK.
    Ellipsoid search{{8, 8, 8}, 0, 0, 0};
    std::size_t max_neighbors = 16;

    // Normal and empirical modes work in unit-variance score space. For
    // surfaces the distribution, including mean and bounds, is on residuals.
    Distribution distribution = Distribution::gaussian;
    double standard_deviation = 1.;
    bool estimate_normal = false;
    std::optional<double> minimum, maximum;
    bool minimum_relative = false, maximum_relative = false;

    // The secondary grid is supplied separately and has the same indexing.
    bool colocated_cokriging = false;
    double correlation_coefficient = 0.8;
    bool estimate_correlation = false;
};
struct CellData {
    std::size_t cell;
    double value;
};

namespace detail {
// Keep the public Vec3 aggregate independent of Eigen. Internally all rotations
// act on column vectors, with the local axes stored in the rows of axes_.
using Vector = Eigen::Vector3d;
inline Vector to_eigen(Vec3 v) { return {v.x, v.y, v.z}; }

inline double squared_length(const Vector &v) {
    // Preserve the XYZ summation order for ties in the search ellipsoid.
    return v.head<2>().squaredNorm() + v.z() * v.z();
}

class Frame {
    Eigen::Matrix3d axes_;
    Vector ranges_;

public:
    explicit Frame(const Ellipsoid &e) : ranges_(to_eigen(e.ranges)) {
        require(ranges_.allFinite() && ranges_.minCoeff() > 0 &&
                    std::isfinite(e.azimuth_deg) && std::isfinite(e.dip_deg) && std::isfinite(e.roll_deg),
                "SGS invalid ellipsoid ranges or angles");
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
        // A rotated enclosing box bounds the ellipsoid, as does its longest radius.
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
        require(std::isfinite(sill) && sill >= 0, "SGS invalid nugget");
        for (const Structure &s : model.structures) {
            require(std::isfinite(s.partial_sill) && s.partial_sill >= 0, "SGS invalid partial sill");
            require(s.kernel == Kernel::spherical || s.kernel == Kernel::gaussian ||
                        s.kernel == Kernel::exponential,
                    "SGS unknown kernel");
            terms_.push_back({s.kernel, s.partial_sill, Frame(s.geometry)});
            sill += s.partial_sill;
        }
        require(std::isfinite(sill) && sill > 0, "SGS total sill must be positive and finite");
        for (auto &term : terms_)
            term.fraction /= sill;
    }
    // Correlation is precisely 0.05 at unit normalized distance for the two
    // asymptotic models. Spherical correlation reaches zero at unit distance.
    double correlation(const Vector &lag) const {
        if ((lag.array() == 0).all())
            return 1;
        double result = 0;
        constexpr double log20 = 2.9957322735539909934;
        for (const auto &term : terms_) {
            if (term.fraction == 0)
                continue;
            const double r2 = squared_length(term.frame.normalize(lag));
            if (std::isnan(r2))
                throw std::overflow_error("SGS covariance coordinate overflow");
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
} // namespace detail

inline double Covariance::sill() const { return detail::Model(*this).sill; }
inline double Covariance::value(Vec3 lag) const {
    detail::require(detail::finite(lag), "SGS covariance lag must be finite");
    const detail::Model prepared(*this);
    return prepared.sill * prepared.correlation(detail::to_eigen(lag));
}

// Weighted empirical distribution. Equal values share their group's midrank.
// Interpolate linearly in Gaussian-score coordinates and clamp both tails to
// the observed endpoints. All observations for a simulation must be supported
// by its table. Use distinct tables/calls for domains with different marginals.
class NormalScores {
    std::vector<double> values_, scores_;
    NormalScores() = default;

    static double lower_quantile(double p) {
        if (!(p > 0))
            throw std::range_error("SGS normal-score probability underflow");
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
        detail::require(std::isfinite(x), "SGS transform input must be finite");
        if (from.empty())
            throw std::logic_error("SGS empty normal-score table");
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
        detail::require(!values.empty() && (weights.empty() || values.size() == weights.size()),
                        "SGS normal-score fit needs values and matching optional weights");
        std::vector<std::pair<double, double>> rows;
        double max_weight = 0;
        for (std::size_t i = 0; i < values.size(); ++i) {
            const double w = weights.empty() ? 1 : weights[i];
            detail::require(std::isfinite(values[i]) && std::isfinite(w) && w >= 0,
                            "SGS nonfinite value or invalid normal-score weight");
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
        detail::require(mass.size() >= 2, "SGS normal-score fit needs two distinct positive-weight values");
        // Compute each tail from its nearer end; 1-CDF loses small upper-tail weights.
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
                throw std::range_error("SGS normal-score weights exceed numeric resolution");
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

// The tree is built once per region in dimensionless search coordinates.
// Its split planes prune by ellipsoidal distance; subtree counts prune cells
// that have not yet received any data. A capped heap keeps the nearest points.
struct KdNode {
    Vector position;
    std::size_t cell, informed_count = 0;
    Eigen::Index axis = 0;
};
using Neighbor = std::pair<double, std::size_t>; // squared distance, then linear cell index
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
            if (dist <= radius2(heap, cap) && (heap.size() < cap || candidate < heap.top())) {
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

// Grid::validate bounds each axis below 2^52. Subtract integer coordinates
// before scaling so that large map origins never enter a covariance lag.
using Index3 = Eigen::Matrix<std::int64_t, 3, 1>;
inline Index3 coordinates(const Grid &grid, std::size_t cell) {
    const auto row = cell / grid.nx;
    return {std::int64_t(cell % grid.nx), std::int64_t(row % grid.ny), std::int64_t(row / grid.ny)};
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

    // Only enumerate a bounded box. For a wide search, sparse mask or multiple
    // domains the trees skip empty subtrees and never materialize that box.
    bool prepare_offsets(const Frame &frame, const Ellipsoid &search) {
        constexpr int max_box_cells = 32768;
        if (!regions_.empty()) {
            const int first = regions_.front();
            const auto same_region = [first](int id) { return id == first; };
            if (first < 0 || !std::all_of(regions_.begin(), regions_.end(), same_region))
                return false;
        }
        const Vector step = to_eigen(grid_.spacing);
        const Vector last = coordinates(grid_, grid_.size() - 1).cast<double>();
        const double shortest = to_eigen(search.ranges).minCoeff();
        if (shortest < (std::numeric_limits<double>::min)())
            return false;
        // An offset and a difference of normalized positions round differently.
        // Bound the slack in squared distance near the unit sphere by the
        // coordinate scale. Only the original positions decide membership.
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
            require(position.allFinite(), "SGS grid exceeds search-coordinate range");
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
            // Include the entire near-tie group, then order by exact distance and cell.
            if (candidates_.size() == cap)
                cutoff = offset.distance2 + 2 * slack_;
        }
        std::sort(candidates_.begin(), candidates_.end());
        out.resize((std::min)(cap, candidates_.size()));
        for (std::size_t i = 0; i < out.size(); ++i)
            out[i] = candidates_[i].second;
    }
};

// One table per realization. Signed lags matter when the axes are rotated.
// Fill only entries that occur, and evaluate longer lags directly.
class CorrelationCache {
    const Model &model_;
    Vector step_;
    Index3 radius_, width_;
    std::vector<double> table_;

public:
    CorrelationCache(const Grid &grid, const Model &model)
        : model_(model), step_(to_eigen(grid.spacing)),
          radius_(coordinates(grid, grid.size() - 1).cwiseMin(Index3(32, 32, 8))),
          width_(2 * radius_ + Index3::Ones()), table_(std::size_t(width_.prod()), -1.) {}

    double operator()(const Index3 &lag) {
        const auto compute = [&] { return model_.correlation(lag.cast<double>().cwiseProduct(step_)); };
        if ((lag.array().abs() > radius_.array()).any())
            return compute();
        const Index3 index = lag + radius_;
        auto &value = table_[index.x() + width_.x() * (index.y() + width_.y() * index.z())];
        if (value < 0) // All supported kernels are nonnegative.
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
        // The nonempty square matrix must fit both Eigen's index and a byte count.
        constexpr auto max_entries = (std::min)(std::size_t((std::numeric_limits<Eigen::Index>::max)()),
                                                (std::numeric_limits<std::size_t>::max)() / sizeof(double));
        if (neighbors.size() > max_entries / neighbors.size())
            throw std::length_error("SGS kriging matrix too large");
        const auto n = static_cast<Eigen::Index>(neighbors.size());
        if (n > matrix_.rows()) {
            matrix_.resize(n, n);
            rhs_.resize(n, 3);
            locations_.resize(neighbors.size());
        }
        const Index3 target_cell = coordinates(grid_, cell);
        for (Eigen::Index i = 0; i < n; ++i)
            locations_[i] = coordinates(grid_, neighbors[i]);

        // Only the lower triangle is read. Keep buffers when the neighborhood shrinks.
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
        // Center ordinary kriging on a neighbor, independently of the prior mean.
        const double center = ordinary ? known[neighbors.front()] : opt.mean;
        const auto n = assemble(cell, neighbors, known, center, ordinary);

        // K = L Lᵀ. The moments need only L⁻¹ times each right-hand side.
        auto K = matrix_.topLeftCorner(n, n);
        auto rhs = rhs_.topLeftCorner(n, ordinary ? 3 : 2);
        Eigen::LLT<Eigen::Ref<Eigen::MatrixXd>, Eigen::Lower> chol(K);
        if (chol.info() != Eigen::Success)
            throw std::runtime_error("SGS covariance matrix not numerically positive definite");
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
                throw std::runtime_error("SGS unstable ordinary kriging");
            mean += (delta / norm) * ones.dot(residual);
            variance += (delta / norm) * delta;
        }
        const double tolerance = 64 * std::numeric_limits<double>::epsilon() * double(n) * (1 + squared);
        if (!std::isfinite(variance) || variance < -tolerance)
            throw std::runtime_error("SGS invalid conditional variance; inspect covariance conditioning");
        variance = (std::max)(0.0, variance) * model_.sill;
        if (!std::isfinite(mean) || !std::isfinite(variance))
            throw std::overflow_error("SGS conditional moments overflow");
        return {mean, variance};
    }
};

// Colocated Markov model: Y = rho * (X - m)/sigma + sqrt(1-rho^2) * e.
// Given a local kriging estimate for X, condition on Y at this cell only.
// The secondary variable is standardized once across the active grid.
class Colocated {
    Statistics secondary_;
    double rho_, mean_, scale_;

public:
    Colocated(const Options &options, double sill, const std::vector<double> &secondary,
              const std::vector<double> &known, const std::vector<int> &regions)
        : rho_(options.correlation_coefficient), mean_(options.mean), scale_(std::sqrt(sill)) {
        require(secondary.size() == known.size(), "SGS secondary grid size mismatch");
        std::vector<double> active, primary_pairs, secondary_pairs;
        for (std::size_t i = 0; i < secondary.size(); ++i) {
            if (!regions.empty() && regions[i] < 0) continue;
            require(std::isfinite(secondary[i]), "SGS secondary value is not finite");
            active.push_back(secondary[i]);
            if (options.estimate_correlation && std::isfinite(known[i])) {
                primary_pairs.push_back(known[i]);
                secondary_pairs.push_back(secondary[i]);
            }
        }
        secondary_ = gaussian_surface::marginal::statistics(active);
        require(secondary_.standard_deviation > 0, "SGS constant secondary grid");
        if (options.estimate_correlation)
            rho_ = gaussian_surface::marginal::correlation(primary_pairs, secondary_pairs);
        require(std::isfinite(rho_) && std::abs(rho_) <= 1., "SGS correlation outside [-1,1]");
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
    grid.validate();
    const std::size_t count = grid.size();
    detail::require(!base || base->size() == count, "SGS base surface size mismatch");
    detail::require(regions.empty() || regions.size() == count, "SGS region array size mismatch");
    detail::require(std::isfinite(options.mean) && options.max_neighbors > 0 &&
                        (options.kriging == Kriging::simple || options.kriging == Kriging::ordinary),
                    "SGS invalid mean, kriging type or neighbor cap");
    gaussian_surface::marginal::validate(options);
    const bool use_scores = options.distribution != Distribution::gaussian;
    require(!transform || !use_scores, "SGS choose either a custom table or a distribution");
    detail::Model model(covariance);
    auto region = [&regions](std::size_t cell) { return regions.empty() ? 0 : regions[cell]; };
    std::vector<double> values(count, std::numeric_limits<double>::quiet_NaN());
    for (const CellData &datum : hard) {
        detail::require(datum.cell < count && region(datum.cell) >= 0,
                        "SGS hard cell is invalid or inactive");
        detail::require(std::isfinite(datum.value) && (!transform || transform->contains(datum.value)),
                        "SGS hard value must be finite and within transform support");
        double &existing = values[datum.cell];
        detail::require(std::isnan(existing) || existing == datum.value,
                        "SGS conflicting values in one cell");
        existing = datum.value;
    }
    std::optional<gaussian_surface::marginal::ScoreTransform> scores;
    if (use_scores) {
        // Fit once per occupied cell, after resolving duplicates and weights.
        std::vector<double> samples;
        samples.reserve(hard.size());
        for (std::size_t i = 0; i < count; ++i) {
            if (std::isnan(values[i])) continue;
            if (base) values[i] -= (*base)[i];
            require(std::isfinite(values[i]), "SGS nonfinite distribution sample");
            samples.push_back(values[i]);
        }
        scores.emplace(options, std::move(samples));
        // Model already holds the normalized contribution of each structure.
        model.sill = 1.;
        options.mean = 0.;
    }
    std::vector<std::size_t> path;
    for (std::size_t cell = 0; cell < count; ++cell) {
        const int id = region(cell);
        if (id < 0)
            continue;
        if (base)
            detail::require(std::isfinite((*base)[cell]), "SGS active base elevation must be finite");
        if (std::isnan(values[cell]))
            path.push_back(cell);
        else if (scores) {
            values[cell] = scores->forward(values[cell]);
            require(std::isfinite(values[cell]), "SGS normal score overflow");
        } else if (transform)
            values[cell] = transform->forward(values[cell]);
        else if (base) {
            values[cell] -= (*base)[cell];
            if (!std::isfinite(values[cell]))
                throw std::overflow_error("SGS hard elevation residual overflow");
        }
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
        if (colocated) moments = colocated->condition(moments, secondary[cell]);
        values[cell] = moments.mean + std::sqrt(moments.variance) * normal(rng);
        if (!std::isfinite(values[cell]))
            throw std::overflow_error("SGS simulated value overflow");
        search.mark(cell);
    }
    if (base || transform || scores) {
        // Previously drawn neighbors must remain in score space until the
        // entire path has been simulated. Preserve hard values bit for bit.
        for (std::size_t cell : path) {
            if (scores) values[cell] = scores->inverse(values[cell]);
            if (transform) values[cell] = transform->inverse(values[cell]);
            if (base) values[cell] += (*base)[cell];
            if (!std::isfinite(values[cell]))
                throw std::overflow_error("SGS back-transform overflow");
        }
        for (const CellData &datum : hard)
            values[datum.cell] = datum.value;
    }
    return values;
}
} // namespace detail

// One realization, x index fastest. Empty regions = single active domain.
// Negative region IDs are inactive (returned as NaN). All nonnegative IDs
// share options and covariance, but condition exclusively on their own data.
// Cell data are exact point-support constraints at grid centers; a conflicting
// duplicate or a datum in an inactive cell throws. If a table is supplied,
// data and results are in property units; covariance and mean are in score space.
inline std::vector<double> simulate(const Grid &grid, const Covariance &covariance,
                                    const Options &options = {}, const std::vector<CellData> &hard = {},
                                    const std::vector<int> &regions = {},
                                    const NormalScores *transform = nullptr,
                                    const std::vector<double> &secondary = {}) {
    return detail::simulate_field(grid, covariance, options, hard, regions, transform, nullptr, secondary);
}

struct SurfaceGrid {
    std::size_t nx, ny;    // Number of nodes along X and Y.
    double x0, y0, dx, dy; // Lower-left node and positive steps.
};

// Absolute elevations in and out, indexed by iy * nx + ix (bottom row first).
// The base is the trend. Covariance and options.mean describe the residuals.
// Optional hard elevations are absolute and refer to nodes by the same index.
// Inactive nodes (regions < 0) return NaN; their base values are ignored.
inline std::vector<double> simulate_surface(const SurfaceGrid &grid, const std::vector<double> &base,
                                            const Covariance &covariance, const Options &options = {},
                                            const std::vector<CellData> &hard = {},
                                            const std::vector<int> &regions = {},
                                            const std::vector<double> &secondary = {}) {
    const Grid layer{grid.nx, grid.ny, 1, {grid.x0, grid.y0, 0}, {grid.dx, grid.dy, 1}};
    return detail::simulate_field(layer, covariance, options, hard, regions, nullptr, &base, secondary);
}

struct SurfaceCellGrid {
    std::size_t nx, ny;            // Number of cells along X and Y.
    double minx, maxx, miny, maxy; // Outer edges, in the same units as the points.
};

struct SurfacePoint {
    double x, y, value; // Absolute elevation.
    double weight = 1;  // Nonnegative relative weight within the containing cell.
};

namespace detail {
struct SurfaceCells {
    Grid layer;
    std::vector<CellData> hard;
};

inline SurfaceCells prepare_surface_cells(const SurfaceCellGrid &grid, const std::vector<SurfacePoint> &points) {
    detail::require(grid.nx && grid.ny, "SGS surface cell counts must be positive");
    const double dx = (grid.maxx - grid.minx) / double(grid.nx);
    const double dy = (grid.maxy - grid.miny) / double(grid.ny);
    const Grid layer{grid.nx, grid.ny, 1, {grid.minx + dx / 2, grid.miny + dy / 2, 0}, {dx, dy, 1}};
    layer.validate();

    auto cell_index = [](double coordinate, double minimum, double maximum, double step,
                         std::size_t count) {
        if (!(coordinate >= minimum && coordinate <= maximum))
            throw std::out_of_range("SGS surface point outside grid");
        // Compare coordinates to the grid edges directly. Subtracting the
        // minimum and dividing by the step can round a shared edge to its left.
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
            // Roundoff in the two fractions must not push the mean outside the sample interval.
            mean = std::clamp(combined, (std::min)(mean, sample), (std::max)(mean, sample));
            total = sum;
        }
    };

    std::map<std::size_t, WeightedMean> cells;
    for (const SurfacePoint &point : points) {
        detail::require(std::isfinite(point.value) && std::isfinite(point.weight) && point.weight >= 0,
                        "SGS surface point needs a finite elevation and nonnegative finite weight");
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
} // namespace detail

// Statistics of residuals at the centers of the occupied cells. The point
// weights determine the elevation within a cell, not its frequency.
inline Statistics estimate_statistics(const SurfaceCellGrid &grid, const std::vector<double> &base,
                                      const std::vector<SurfacePoint> &points, const std::vector<int> &regions = {}) {
    const auto cells = detail::prepare_surface_cells(grid, points);
    detail::require(base.size() == cells.layer.size(), "SGS base surface size mismatch");
    detail::require(regions.empty() || regions.size() == base.size(), "SGS region array size mismatch");
    std::vector<double> samples;
    samples.reserve(cells.hard.size());
    for (const auto &datum : cells.hard) {
        detail::require(regions.empty() || regions[datum.cell] >= 0, "SGS inactive control cell");
        const double value = datum.value - base[datum.cell];
        detail::require(std::isfinite(value), "SGS nonfinite distribution sample");
        samples.push_back(value);
    }
    return gaussian_surface::marginal::statistics(samples);
}

// The base and result contain nx * ny values at the cell centers. Index is
// iy * nx + ix, from left to right within a row and bottom to top across rows.
// The outer edges are included. A point on a shared edge goes to the cell with
// the larger index along that axis. Points outside the grid cause an error.
// Positive-weight points in a cell give one exact, weighted-average elevation
// at its center. Zero-weight points contribute nothing. Covariance and mean
// describe residuals from the base, as in simulate_surface. Optional regions
// follow the same indexing and rules as in simulate_surface.
//
// Example with three columns and two rows:
//   const sgs::SurfaceCellGrid grid{3, 2, 100, 160, 200, 220};
//   const std::vector<double> base{10, 11, 12, 13, 14, 15};
//   const std::vector<sgs::SurfacePoint> points{{105, 202, 10, 1}, {115, 208, 14, 3}};
//   auto result = sgs::simulate_surface_cells(grid, base, points, sgs::Covariance{});
//   // result[0] == 13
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

} // namespace sgs
#endif // GAUSSIAN_SURFACE_SGS_HPP
