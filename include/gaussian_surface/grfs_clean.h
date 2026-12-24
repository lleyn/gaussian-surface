#ifndef GAUSSIAN_SURFACE_SURFACE_GRFS_H
#define GAUSSIAN_SURFACE_SURFACE_GRFS_H

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <thread>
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

namespace surface_grfs {

struct Grid {
    std::size_t nx, ny;
    double x0, y0, dx, dy;
};

struct Point {
    double x, y;
    double value;
};

enum class Kernel { spherical, exponential, gaussian, matern32 };

struct Structure {
    Kernel kernel;
    double partial_sill;
    double major_range, minor_range;
    double azimuth_deg = 0;
};

struct Covariance {
    double nugget = 0;
    std::vector<Structure> structures{{Kernel::spherical, 1, 1, 1, 0}};
};

enum class Kriging { simple, ordinary };

enum class SearchMode { global, local };

using gaussian_surface::marginal::Distribution;
using gaussian_surface::marginal::Statistics;

struct Options {
    std::optional<double> mean;

    std::size_t fft_threads = 1;
    std::size_t max_embedding_nodes = 16 * 1024 * 1024;
    std::size_t max_control_points = 2048;
    Kriging kriging = Kriging::simple;
    SearchMode search_mode = SearchMode::global;
    std::size_t max_neighbors = 12;
    bool approximate_search = false;

    double simulation_extent_factor = 1.;

    Distribution distribution = Distribution::gaussian;
    double standard_deviation = 1.;
    bool estimate_normal = false;
    std::optional<double> minimum, maximum;
    bool minimum_relative = false, maximum_relative = false;

    bool colocated_cokriging = false;
    double correlation_coefficient = 0.8;
    bool estimate_correlation = false;
};

struct PreparationInfo {
    std::size_t embedding_nx, embedding_ny, control_points;
    bool compact_correction;
};

namespace detail {

using gaussian_surface::marginal::ScoreTransform;
using gaussian_surface::marginal::statistics;

using gaussian_surface::marginal::require;

inline Grid validate_grid(Grid grid, const Options& options) {
    require(options.fft_threads > 0 && options.max_embedding_nodes > 0,
            "GRFS: Число потоков БПФ и лимит узлов расширенной сетки должны быть положительными");
    gaussian_surface::marginal::validate(options);
    require(!options.mean || std::isfinite(*options.mean), "GRFS: Неверно задано среднее значение");
    require(options.kriging == Kriging::simple || options.kriging == Kriging::ordinary,
            "GRFS: Неверно задан тип кригинга");
    require(options.search_mode == SearchMode::global || options.search_mode == SearchMode::local,
            "GRFS: Неверно задан режим поиска");
    require(options.max_neighbors > 0, "GRFS: Максимальное число соседей (max_neighbors) должно быть положительным");
    require(std::isfinite(options.simulation_extent_factor) && options.simulation_extent_factor >= 0,
            "GRFS: Коэффициент расширения сетки (simulation_extent_factor) должен быть конечным и неотрицательным");
    auto check_axis = [](std::size_t n, double first, double step) {
        require(n > 0 && n < static_cast<std::size_t>((std::numeric_limits<std::ptrdiff_t>::max)()) / 4 &&
                static_cast<double>(n - 1) < 0x1p52, "GRFS: Неверно заданы размеры сетки");
        require(std::isfinite(first) && std::isfinite(step) && step > 0, "GRFS: Неверно задана геометрия сетки");
        const double extent = static_cast<double>(n - 1) * step;
        const double last = std::fma(static_cast<double>(n - 1), step, first);
        require(std::isfinite(extent) && std::isfinite(last), "GRFS: Переполнение при расчёте границ сетки");
        if (n > 1) {
            const double magnitude = (std::max)(std::abs(first), std::abs(last));
            require(last > first && step >= magnitude - std::nextafter(magnitude, 0.),
                    "GRFS: Точности координат недостаточно, чтобы различить соседние узлы сетки");
        }
    };
    check_axis(grid.nx, grid.x0, grid.dx);
    check_axis(grid.ny, grid.y0, grid.dy);
    if (grid.nx > options.max_embedding_nodes / grid.ny)
        throw std::length_error("GRFS: Число узлов исходной сетки превышает лимит для расширенной сетки");
    return grid;
}

class Model {
    struct Term {
        Structure spec;
        double sine, cosine;
    };
    double dx_, dy_, sill_;
    std::vector<Term> terms_;
    std::size_t radius_x_ = 0, radius_y_ = 0;
    bool compact_ = true;

    static std::size_t support_steps(double extent, double spacing) {
        const double steps = std::ceil(extent / spacing);
        constexpr auto cap = (std::numeric_limits<std::ptrdiff_t>::max)() / 4;
        if (!(steps < static_cast<double>(cap))) return static_cast<std::size_t>(cap);
        return static_cast<std::size_t>(steps);
    }
public:
    Model(const Grid& grid, const Covariance& covariance)
        : dx_(grid.dx), dy_(grid.dy), sill_(covariance.nugget) {
        require(std::isfinite(sill_) && sill_ >= 0, "GRFS: Неверно задан эффект самородка");
        for (const auto& s : covariance.structures) {
            require(std::isfinite(s.partial_sill) && s.partial_sill >= 0 &&
                    std::isfinite(s.major_range) && s.major_range > 0 &&
                    std::isfinite(s.minor_range) && s.minor_range > 0 &&
                    std::isfinite(s.azimuth_deg), "GRFS: Неверно заданы параметры структуры ковариации");
            require(s.kernel == Kernel::spherical || s.kernel == Kernel::exponential ||
                    s.kernel == Kernel::gaussian || s.kernel == Kernel::matern32, "GRFS: Неизвестный тип ядра ковариации");
            if (s.partial_sill == 0) continue;
            const double angle = std::remainder(s.azimuth_deg, 360.) * 0.01745329251994329577;
            const double sine = std::sin(angle), cosine = std::cos(angle);
            terms_.push_back({s, sine, cosine});
            sill_ += s.partial_sill;
            radius_x_ = (std::max)(radius_x_, support_steps(
                std::hypot(s.major_range * sine, s.minor_range * cosine), dx_));
            radius_y_ = (std::max)(radius_y_, support_steps(
                std::hypot(s.major_range * cosine, s.minor_range * sine), dy_));
            if (s.kernel != Kernel::spherical) compact_ = false;
        }
        require(std::isfinite(sill_) && sill_ > 0, "GRFS: Суммарная дисперсия должна быть конечной и положительной");
        for (auto& t : terms_)
            t.spec.partial_sill /= sill_;
    }

    double sill() const { return sill_; }

    bool compact() const { return compact_; }

    std::size_t radius_x() const { return radius_x_; }

    std::size_t radius_y() const { return radius_y_; }

    double correlation(std::ptrdiff_t hx, std::ptrdiff_t hy) const {
        if (hx == 0 && hy == 0) return 1.;
        const double x = static_cast<double>(hx) * dx_, y = static_cast<double>(hy) * dy_;
        if (!std::isfinite(x) || !std::isfinite(y))
            throw std::overflow_error("GRFS: Переполнение при расчёте смещения на расширенной сетке");
        double result = 0.;
        for (const auto& t : terms_) {
            const double a = (t.sine * x + t.cosine * y) / t.spec.major_range;
            const double b = (t.cosine * x - t.sine * y) / t.spec.minor_range;
            const double r2 = a*a + b*b;
            if (std::isnan(r2)) throw std::overflow_error("GRFS: Переполнение при повороте вектора смещения");
            constexpr double log20 = 2.9957322735539909934;
            double rho;
            switch (t.spec.kernel) {
                case Kernel::spherical: {
                    if (r2 >= 1.) continue;
                    const double r = std::sqrt(r2);
                    rho = (1.-r) * (1.-r) * (1.+0.5*r);
                    break;
                }
                case Kernel::exponential: rho = std::exp(-log20 * std::sqrt(r2)); break;
                case Kernel::gaussian: rho = std::exp(-log20 * r2); break;
                case Kernel::matern32: {
                    const double v = 4.743864518390578 * std::sqrt(r2);
                    rho = std::isfinite(v) ? (1.+v) * std::exp(-v) : 0.;
                    break;
                }
                default: throw std::logic_error("GRFS: Неизвестный тип ядра ковариации");
            }
            result += t.spec.partial_sill * rho;
        }
        return result;
    }
};

struct SupportNode {
    std::size_t x, y;
    std::size_t index;
    double weight;
};

struct Constraint {
    double target, x, y;
    std::array<SupportNode, 4> nodes{};
    std::size_t count = 0;
    double evaluate(const std::vector<double>& field) const {
        double z = 0;
        for (std::size_t i = 0; i < count; ++i)
            z += nodes[i].weight * field[nodes[i].index];
        return z;
    }
};

struct AxisLocation {
    std::size_t lo, hi;
    double fraction;
};

inline AxisLocation locate(double value, double first, double step, std::size_t n) {
    const double last = std::fma(static_cast<double>(n - 1), step, first);
    require(value >= first && value <= last, "GRFS: Точка находится за пределами сетки");
    if (value == last) return {n-1, n-1, 0};
    const double pos = (value - first) / step;
    const auto nearest = (std::min)(static_cast<std::size_t>(std::round(pos)), n-1);
    if (value == std::fma(static_cast<double>(nearest), step, first))
        return {nearest, nearest, 0};
    const auto lo = (std::min)(static_cast<std::size_t>(pos), n-2);
    return {lo, lo+1, std::clamp(pos-static_cast<double>(lo), 0., 1.)};
}

inline std::vector<Constraint> prepare_points(const Grid& g, const std::vector<Point>& points,
                                              std::size_t limit) {
    std::map<std::pair<double,double>, double> unique;
    for (const auto& p : points) {
        require(std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.value), "GRFS: Данные наблюдения должны быть конечными числами");
        const auto item = unique.emplace(std::make_pair(p.x,p.y), p.value);
        require(item.second || item.first->second == p.value, "GRFS: В одной точке заданы разные значения");
        if (unique.size() > limit) throw std::length_error("GRFS: Превышено допустимое число контрольных точек");
    }
    std::vector<Constraint> result;
    result.reserve(unique.size());
    for (const auto& p : unique) {
        const auto x = locate(p.first.first, g.x0, g.dx, g.nx);
        const auto y = locate(p.first.second, g.y0, g.dy, g.ny);
        Constraint c{p.second, p.first.first, p.first.second};
        auto add = [&](std::size_t i, std::size_t j, double weight) {
            if (weight > 0) c.nodes[c.count++] = {i,j,i + j*g.nx,weight};
        };
        add(x.lo, y.lo, (1.-x.fraction)*(1.-y.fraction));
        add(x.hi, y.lo, x.fraction*(1.-y.fraction));
        add(x.lo, y.hi, (1.-x.fraction)*y.fraction);
        add(x.hi, y.hi, x.fraction*y.fraction);
        result.push_back(c);
    }
    return result;
}

inline std::vector<double> quantities(const std::vector<Constraint>& points,
                                      const std::vector<double>& trend) {
    std::vector<double> data;
    data.reserve(points.size());
    for (const auto& p : points) {
        const double z = trend.empty() ? p.target : p.target - p.evaluate(trend);
        require(std::isfinite(z), "GRFS: После вычитания тренда получено бесконечное или неопределённое значение");
        data.push_back(z);
    }
    return data;
}

class SurfaceFftPlan {
    using Complex = std::complex<double>;
    std::vector<std::size_t> reverse_;
    std::vector<Complex> forward_roots_;
    std::vector<Complex> chirp_, convolution_;

    template<bool Inverse>
    void apply(Complex* row) const {
        const std::size_t n = reverse_.size();
        for (std::size_t j = 1; j < n; ++j)
            if (j < reverse_[j]) std::swap(row[j], row[reverse_[j]]);
        for (std::size_t j = 0; j + 1 < n; j += 2) {
            const Complex a = row[j], b = row[j + 1];
            row[j] = a + b;
            row[j + 1] = a - b;
        }
        for (std::size_t half = 2; half < n; half *= 2) {
            const std::size_t width = 2 * half;
            const std::size_t stride = n / width;
            for (std::size_t block = 0; block < n; block += width) {
                for (std::size_t k = 0; k < half; ++k) {
                    const Complex w = Inverse ? std::conj(forward_roots_[k * stride])
                                              : forward_roots_[k * stride];
                    const Complex u = row[block + k];
                    const Complex v = row[block + half + k] * w;
                    row[block + k] = u + v;
                    row[block + half + k] = u - v;
                }
            }
        }
    }

public:
    void reset(std::size_t length) {
        chirp_.clear();
        convolution_.clear();
        std::size_t n = length;
        if (length & (length - 1)) {
            n = 1;
            while (n < 2 * length - 1) {
                if (n > convolution_.max_size() / 2)
                    throw std::length_error("GRFS: Переполнение при расчёте размера рабочего буфера БПФ");
                n *= 2;
            }
        }
        reverse_.resize(n);
        reverse_[0] = 0;
        for (std::size_t i = 1; i < n; ++i)
            reverse_[i] = (reverse_[i / 2] >> 1) + ((i & 1) ? n / 2 : 0);
        forward_roots_.resize(n / 2);
        constexpr double tau = 6.283185307179586476925286766559;
        for (std::size_t i = 0; i < n / 2; ++i) {
            const double phase = -tau * static_cast<double>(i) / static_cast<double>(n);
            forward_roots_[i] = {std::cos(phase), std::sin(phase)};
        }
        if (n == length) return;
        chirp_.resize(length);
        convolution_.resize(n);
        std::size_t square = 0;
        for (std::size_t i = 0; i < length; ++i) {
            const double phase = -0.5 * tau * static_cast<double>(square) / static_cast<double>(length);
            chirp_[i] = {std::cos(phase), std::sin(phase)};
            convolution_[i] = std::conj(chirp_[i]);
            if (i) convolution_[n-i] = convolution_[i];
            square = (square + 2*i + 1) % (2*length);
        }
        apply<false>(convolution_.data());
        for (auto& v : convolution_)
            v /= static_cast<double>(n);
    }

    std::size_t workspace() const { return convolution_.size(); }

    void transform(Complex* row, bool inverse, std::vector<Complex>& scratch) const {
        if (chirp_.empty()) {
            if (inverse) apply<true>(row);
            else apply<false>(row);
            return;
        }
        std::fill(scratch.begin(), scratch.end(), Complex{});
        for (std::size_t i = 0; i < chirp_.size(); ++i)
            scratch[i] = chirp_[i] * (inverse ? std::conj(row[i]) : row[i]);
        apply<false>(scratch.data());
        for (std::size_t i = 0; i < scratch.size(); ++i)
            scratch[i] *= convolution_[i];
        apply<true>(scratch.data());
        for (std::size_t i = 0; i < chirp_.size(); ++i) {
            const auto v = scratch[i] * chirp_[i];
            row[i] = inverse ? std::conj(v) : v;
        }
    }
};

class Spectral {
    using Complex = std::complex<double>;
    using Buffer = std::vector<Complex>;
    std::size_t grid_x_, grid_y_;
    std::size_t mx_, my_;
    std::size_t workers_;
    SurfaceFftPlan fft_x_, fft_y_;
    std::vector<double> amplitudes_;
    std::vector<double> kernel_;
    bool clipped_ = false;
    bool periodic_;

    static std::size_t initial_length(std::size_t n, bool compact, std::size_t radius, double factor) {
        if (factor == 0 || n == 1) return n;
        const auto base = compact ? (std::min)(n - 1, radius) : n - 1;
        const double pad = std::ceil(factor * static_cast<double>(base));
        const auto limit = static_cast<std::size_t>((std::numeric_limits<std::ptrdiff_t>::max)());
        if (!(pad < static_cast<double>(limit - n))) throw std::length_error("GRFS: Переполнение при расчёте размера расширенной сетки");
        const auto required = n + static_cast<std::size_t>(pad);
        std::size_t m = 1;
        while (m < required) {
            if (m > limit / 2) throw std::length_error("GRFS: Переполнение при округлении размера сетки до степени двойки");
            m *= 2;
        }
        return m;
    }

    static std::ptrdiff_t signed_lag(std::size_t pos, std::size_t n) {
        if (pos <= n / 2) return static_cast<std::ptrdiff_t>(pos);
        return -static_cast<std::ptrdiff_t>(n - pos);
    }

    static std::size_t wrap(std::ptrdiff_t lag, std::size_t n) {
        return lag < 0 ? n - static_cast<std::size_t>(-lag) : static_cast<std::size_t>(lag);
    }

    std::size_t batch_count(std::size_t count) const {
        return mx_ * my_ < 32768 ? 1 : (std::min)(workers_, count);
    }

    template<class Function>
    void batches(std::size_t count, const Function& fn) const {
        const std::size_t nt = batch_count(count);
        if (nt <= 1) {
            fn(0, count, 0);
            return;
        }
        std::vector<std::thread> threads;
        threads.reserve(nt - 1);
        const std::size_t base = count / nt, extra = count % nt;
        const auto start = [&](std::size_t t) { return t * base + (std::min)(t, extra); };
        try {
            for (std::size_t t = 1; t < nt; ++t)
                threads.emplace_back([&, t] { fn(start(t), start(t + 1), t); });
            fn(0, start(1), 0);
        } catch (...) {
            for (auto& thread : threads)
                thread.join();
            throw;
        }
        for (auto& thread : threads)
            thread.join();
    }

    void rows(Buffer& data, std::size_t width, std::size_t height,
              const SurfaceFftPlan& plan, bool inverse) const {
        std::vector<Buffer> scratch(batch_count(height));
        for (auto& buffer : scratch)
            buffer.resize(plan.workspace());
        batches(height, [&](std::size_t begin, std::size_t end, std::size_t worker) {
            for (std::size_t row = begin; row < end; ++row)
                plan.transform(data.data() + row * width, inverse, scratch[worker]);
        });
    }

    void transpose(const Buffer& src, Buffer& dst, std::size_t width, std::size_t height) const {
        constexpr std::size_t tile = 32;
        const std::size_t strips = 1 + (width - 1) / tile;
        batches(strips, [&](std::size_t begin, std::size_t end, std::size_t) {
            for (std::size_t strip = begin; strip < end; ++strip) {
                const auto x0 = strip * tile;
                const auto x1 = (std::min)(x0 + tile, width);
                for (std::size_t y0 = 0; y0 < height; y0 += tile) {
                    const auto y1 = (std::min)(y0 + tile, height);
                    for (std::size_t y = y0; y < y1; ++y)
                        for (std::size_t x = x0; x < x1; ++x)
                            dst[x * height + y] = src[y * width + x];
                }
            }
        });
    }

    void transform(Buffer& data, bool inverse) const {
        if (my_ == 1) { rows(data, mx_, 1, fft_x_, inverse); return; }
        if (mx_ == 1) { rows(data, my_, 1, fft_y_, inverse); return; }
        rows(data, mx_, my_, fft_x_, inverse);
        Buffer scratch(data.size());
        transpose(data, scratch, mx_, my_);
        rows(scratch, my_, mx_, fft_y_, inverse);
        transpose(scratch, data, my_, mx_);
    }

    std::size_t opposite(std::size_t x, std::size_t y) const {
        return (y ? my_ - y : 0) * mx_ + (x ? mx_ - x : 0);
    }

    bool build(const Model& model) {
        const std::size_t count = mx_ * my_;
        fft_x_.reset(mx_);
        fft_y_.reset(my_);
        Buffer freq(count);
        kernel_.resize(count);
        for (std::size_t y = 0; y < my_; ++y) {
            const auto hy = signed_lag(y, my_);
            for (std::size_t x = 0; x < mx_; ++x) {
                const auto hx = signed_lag(x, mx_);
                double c = model.correlation(hx, hy);
                if (2*x == mx_ || 2*y == my_)
                    c = 0.5 * (c + model.correlation(-hx, hy));
                freq[y * mx_ + x] = kernel_[y * mx_ + x] = c;
            }
        }
        transform(freq, false);
        double peak = 0, smallest = 0, imaginary = 0;
        for (const auto& z : freq) {
            if (!(std::isfinite(z.real()) && std::isfinite(z.imag())))
                throw std::runtime_error("GRFS: Спектр ковариации содержит бесконечное или неопределённое значение");
            peak = (std::max)(peak, std::abs(z.real()));
            smallest = (std::min)(smallest, z.real());
            imaginary = (std::max)(imaginary, std::abs(z.imag()));
        }
        const double tolerance = 1e-12 * (std::max)(1.0, peak);
        if (imaginary > tolerance) throw std::runtime_error("GRFS: Нарушена центральная симметрия ковариации");
        if (smallest < -tolerance && !periodic_) return false;
        amplitudes_.resize(count);
        long double sum = 0;
        bool clipped = false;
        for (std::size_t y = 0; y < my_; ++y) {
            for (std::size_t x = 0; x < mx_; ++x) {
                const auto i = y * mx_ + x, j = opposite(x, y);
                const double lambda = 0.5 * (freq[i].real() + freq[j].real());
                clipped = clipped || lambda < 0;
                amplitudes_[i] = (std::max)(0.0, lambda);
                sum += amplitudes_[i];
            }
        }
        const double variance = static_cast<double>(sum / static_cast<long double>(count));
        if (!(std::isfinite(variance) && variance > 0)) throw std::runtime_error("GRFS: Неверное значение спектральной дисперсии");
        for (std::size_t i = 0; i < count; ++i) {
            const double lambda = amplitudes_[i] / variance;
            amplitudes_[i] = std::sqrt(lambda);
            if (clipped) freq[i] = lambda;
        }
        clipped_ = clipped;
        if (clipped) {
            transform(freq, true);
            const double scale = 1.0 / static_cast<double>(count);
            for (std::size_t i = 0; i < count; ++i)
                kernel_[i] = freq[i].real() * scale;
        } else {
            for (double& c : kernel_)
                c /= variance;
        }
        return true;
    }

    std::vector<double> crop(const Buffer& buffer, double scale) const {
        std::vector<double> result(grid_x_ * grid_y_);
        for (std::size_t y = 0; y < grid_y_; ++y)
            for (std::size_t x = 0; x < grid_x_; ++x)
                result[y * grid_x_ + x] = buffer[y * mx_ + x].real() * scale;
        return result;
    }

public:
    Spectral(const Grid& grid, const Model& model, const Options& opt)
        : grid_x_(grid.nx), grid_y_(grid.ny),
          mx_(initial_length(grid.nx, model.compact(), model.radius_x(), opt.simulation_extent_factor)),
          my_(initial_length(grid.ny, model.compact(), model.radius_y(), opt.simulation_extent_factor)),
          workers_(opt.fft_threads), periodic_(opt.simulation_extent_factor == 0) {
        const auto hw = std::thread::hardware_concurrency();
        if (hw) workers_ = (std::min)(workers_, static_cast<std::size_t>(hw));
        const std::size_t usable = (std::min)(opt.max_embedding_nodes, Buffer{}.max_size());
        if (mx_ > usable / my_)
            throw std::length_error("GRFS: Превышен лимит узлов расширенной сетки (max_embedding_nodes). Проверьте радиус влияния и геометрию сетки");
        while (!build(model)) {
            if (mx_ > usable / my_ / 2)
                throw std::runtime_error("GRFS: При подборе сетки для спектрального моделирования достигнут лимит узлов (max_embedding_nodes)");
            const double xr = static_cast<double>(model.radius_x()) / static_cast<double>(mx_);
            const double yr = static_cast<double>(model.radius_y()) / static_cast<double>(my_);
            if (grid_y_ == 1 || (grid_x_ > 1 && xr >= yr)) mx_ *= 2;
            else my_ *= 2;
        }
    }

    std::size_t nx() const { return mx_; }

    std::size_t ny() const { return my_; }

    bool clipped() const { return clipped_; }

    double correlation(std::ptrdiff_t hx, std::ptrdiff_t hy) const {
        return kernel_[wrap(hy, my_) * mx_ + wrap(hx, mx_)];
    }

    std::vector<double> sample(std::uint64_t seed) const {
        std::mt19937_64 rng(seed);
        std::normal_distribution<double> normal;
        Buffer freq(mx_ * my_);
        constexpr double inv_sqrt2 = 0.70710678118654752440084436210485;
        for (std::size_t y = 0; y < my_; ++y) {
            for (std::size_t x = 0; x < mx_; ++x) {
                const auto i = y * mx_ + x, j = opposite(x, y);
                if (i > j) continue;
                const double a = normal(rng) * amplitudes_[i];
                if (i == j) {
                    freq[i] = a;
                } else {
                    const double b = normal(rng) * amplitudes_[i];
                    freq[i] = Complex(a * inv_sqrt2, b * inv_sqrt2);
                    freq[j] = std::conj(freq[i]);
                }
            }
        }
        transform(freq, true);
        return crop(freq, 1.0 / std::sqrt(static_cast<double>(freq.size())));
    }

    std::vector<double> convolve(const std::vector<double>& cropped) const {
        if (cropped.size() != grid_x_ * grid_y_) throw std::invalid_argument("GRFS: Неверный размер входных данных для свёртки");
        Buffer freq(mx_ * my_);
        for (std::size_t y = 0; y < grid_y_; ++y)
            for (std::size_t x = 0; x < grid_x_; ++x)
                freq[y * mx_ + x] = cropped[y * grid_x_ + x];
        transform(freq, false);
        for (std::size_t i = 0; i < freq.size(); ++i)
            freq[i] *= amplitudes_[i] * amplitudes_[i];
        transform(freq, true);
        return crop(freq, 1.0 / static_cast<double>(freq.size()));
    }
};

inline double node_covariance(std::size_t x, std::size_t y, const Constraint& p, const Spectral& spectral) {
    double value = 0;
    for (std::size_t j = 0; j < p.count; ++j) {
        const auto& v = p.nodes[j];
        const auto hx = static_cast<std::ptrdiff_t>(x) - static_cast<std::ptrdiff_t>(v.x);
        const auto hy = static_cast<std::ptrdiff_t>(y) - static_cast<std::ptrdiff_t>(v.y);
        value += v.weight * spectral.correlation(hx, hy);
    }
    return value;
}

template<class Entry>
inline void factor_constraints(std::vector<double>& lower, std::size_t n, Entry covariance) {
    if (n && n > lower.max_size() / n)
        throw std::length_error("GRFS: Переполнение при расчёте размера матрицы контрольных точек");
    lower.resize(n*n);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j <= i; ++j) {
            const double entry = covariance(i, j);
            double pivot = entry;
            for (std::size_t k = 0; k < j; ++k)
                pivot -= lower[i*n+k] * lower[j*n+k];
            if (j == i) {
                if (!(pivot > 64. * std::numeric_limits<double>::epsilon() * entry))
                    throw std::invalid_argument("GRFS: Контрольные точки с точными значениями образуют зависимую или плохо обусловленную систему");
                lower[i*n+i] = std::sqrt(pivot);
            } else {
                lower[i*n+j] = pivot / lower[j*n+j];
            }
        }
    }
}

inline void solve_constraints(const std::vector<double>& lower, std::vector<double>& rhs) {
    const auto n = rhs.size();
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < i; ++j)
            rhs[i] -= lower[i*n+j] * rhs[j];
        rhs[i] /= lower[i*n+i];
    }
    for (std::size_t i = n; i-- > 0;) {
        rhs[i] /= lower[i*n+i];
        for (std::size_t j = 0; j < i; ++j)
            rhs[j] -= lower[i*n+j] * rhs[i];
    }
}

class KrigingSystem {
    std::vector<double> lower_, inverse_ones_;
    double denominator_ = 0;
public:
    template<class PointAt>
    void prepare(std::size_t n, PointAt at, const Spectral& spectral, Kriging kriging) {
        factor_constraints(lower_, n, [&](std::size_t i, std::size_t j) {
            const auto& p = at(i);
            const auto& q = at(j);
            double entry = 0;
            for (std::size_t a = 0; a < p.count; ++a) {
                const auto& u = p.nodes[a];
                for (std::size_t b = 0; b < q.count; ++b) {
                    const auto& v = q.nodes[b];
                    const auto hx = static_cast<std::ptrdiff_t>(u.x) - static_cast<std::ptrdiff_t>(v.x);
                    const auto hy = static_cast<std::ptrdiff_t>(u.y) - static_cast<std::ptrdiff_t>(v.y);
                    entry += u.weight * v.weight * spectral.correlation(hx, hy);
                }
            }
            return entry;
        });
        inverse_ones_.clear();
        if (kriging == Kriging::ordinary) {
            inverse_ones_.assign(n, 1.);
            solve_constraints(lower_, inverse_ones_);
            denominator_ = std::accumulate(inverse_ones_.begin(), inverse_ones_.end(), 0.);
            require(std::isfinite(denominator_) && denominator_ > 0, "GRFS: Матрица обычного кригинга вырождена");
        }
    }

    double solve(std::vector<double>& rhs) const {
        solve_constraints(lower_, rhs);
        if (inverse_ones_.empty()) return 0.;
        const double offset = std::accumulate(rhs.begin(), rhs.end(), 0.) / denominator_;
        for (std::size_t i = 0; i < rhs.size(); ++i)
            rhs[i] -= offset * inverse_ones_[i];
        return offset;
    }
};

class NeighborSearch {
    struct Location {
        double x, y;
        std::size_t id;
    };
    std::vector<Location> tree_;
    std::size_t count_;
    double tolerance_;

    void split(std::size_t first, std::size_t end, bool by_x) {
        if (end - first < 2) return;
        const auto mid = first + (end - first)/2;
        std::nth_element(tree_.begin()+first, tree_.begin()+mid, tree_.begin()+end,
                         [by_x](const Location& a, const Location& b) {
            return std::make_pair(by_x ? a.x : a.y, a.id) < std::make_pair(by_x ? b.x : b.y, b.id);
        });
        split(first, mid, !by_x);
        split(mid+1, end, !by_x);
    }

    using Heap = std::vector<std::pair<double, std::size_t>>;

    void visit(double x, double y, std::size_t first, std::size_t end, bool by_x, Heap& heap) const {
        if (first == end) return;
        const auto mid = first + (end - first)/2;
        const auto& p = tree_[mid];
        const auto candidate = std::make_pair(std::hypot(x-p.x, y-p.y), p.id);
        if (heap.size() < count_) {
            heap.push_back(candidate);
            std::push_heap(heap.begin(), heap.end());
        } else if (candidate < heap.front()) {
            std::pop_heap(heap.begin(), heap.end());
            heap.back() = candidate;
            std::push_heap(heap.begin(), heap.end());
        }
        const double delta = by_x ? x-p.x : y-p.y;
        const bool left = delta < 0;
        visit(x, y, left ? first : mid+1, left ? mid : end, !by_x, heap);
        if (heap.size() < count_ || std::abs(delta) * tolerance_ <= heap.front().first)
            visit(x, y, left ? mid+1 : first, left ? end : mid, !by_x, heap);
    }
public:
    NeighborSearch(const std::vector<Constraint>& points, const Options& opt)
        : count_(opt.max_neighbors), tolerance_(opt.approximate_search ? 1.1 : 1.) {
        tree_.reserve(points.size());
        for (const auto& p : points)
            tree_.push_back({p.x, p.y, tree_.size()});
        split(0, tree_.size(), true);
    }

    void nearest(double x, double y, Heap& heap, std::vector<std::size_t>& ids) const {
        heap.clear();
        visit(x, y, 0, tree_.size(), true, heap);
        ids.clear();
        for (const auto& item : heap)
            ids.push_back(item.second);
        std::sort(ids.begin(), ids.end());
    }
};

class Projection {
    struct Block {
        std::vector<std::size_t> ids;
        std::vector<double> lower;
    };
    std::vector<Block> blocks_;

    static void bind_one(const Constraint& p, double target, const ScoreTransform& bounds,
                         std::vector<double>& field) {
        for (std::size_t pass = 0; pass < p.count; ++pass) {
            const double error = target - p.evaluate(field);
            if (error == 0.) return;
            const double limit = error > 0. ? bounds.upper : bounds.lower;
            double norm = 0.;
            for (std::size_t i = 0; i < p.count; ++i) {
                const auto& node = p.nodes[i];
                if (field[node.index] != limit) norm += node.weight * node.weight;
            }
            if (norm == 0.) return;
            for (std::size_t i = 0; i < p.count; ++i) {
                const auto& node = p.nodes[i];
                auto& value = field[node.index];
                if (value != limit)
                    value = std::clamp(value + error * node.weight / norm, bounds.lower, bounds.upper);
            }
        }
    }

public:
    void prepare(const std::vector<Constraint>& points) {
        std::vector<std::size_t> parent(points.size());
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
            for (std::size_t j = 0; j < points[i].count; ++j) {
                auto item = owner.emplace(points[i].nodes[j].index, i);
                if (!item.second) parent[root(i)] = root(item.first->second);
            }
        }
        std::map<std::size_t, Block> groups;
        for (std::size_t i = 0; i < points.size(); ++i)
            groups[root(i)].ids.push_back(i);
        for (auto& item : groups) {
            auto& block = item.second;
            if (block.ids.size() == 1 && points[block.ids.front()].count == 1) continue;
            factor_constraints(block.lower, block.ids.size(), [&](std::size_t i, std::size_t j) {
                const auto& a = points[block.ids[i]];
                const auto& b = points[block.ids[j]];
                double dot = 0;
                for (std::size_t u = 0; u < a.count; ++u)
                    for (std::size_t v = 0; v < b.count; ++v)
                        if (a.nodes[u].index == b.nodes[v].index)
                            dot += a.nodes[u].weight * b.nodes[v].weight;
                return dot;
            });
            blocks_.push_back(std::move(block));
        }
    }

    void apply(const std::vector<Constraint>& points, const std::vector<double>& targets,
               std::vector<double>& field, const ScoreTransform* bounds = nullptr) const {
        std::vector<double> rhs;
        for (const auto& block : blocks_) {
            if (bounds && block.ids.size() == 1) {
                const auto id = block.ids.front();
                bind_one(points[id], targets[id], *bounds, field);
                continue;
            }
            for (int pass = 0; ; ++pass) {
                rhs.clear();
                bool done = bounds != nullptr;
                for (auto id : block.ids) {
                    const double error = targets[id] - points[id].evaluate(field);
                    rhs.push_back(error);
                    if (done && std::abs(error) > 1.e-12 * (1. + std::abs(targets[id])))
                        done = false;
                }
                if (done) break;
                if (pass == 10000)
                    throw std::runtime_error("GRFS: Границы несовместимы с наблюдениями или расчёт проекции не сошёлся");
                solve_constraints(block.lower, rhs);
                for (std::size_t i = 0; i < block.ids.size(); ++i) {
                    const auto& p = points[block.ids[i]];
                    for (std::size_t j = 0; j < p.count; ++j)
                        field[p.nodes[j].index] += p.nodes[j].weight * rhs[i];
                }
                if (!bounds) break;
                for (auto id : block.ids) {
                    const auto& p = points[id];
                    const double target = targets[id];
                    const bool fixed = p.count == 1 || target == bounds->lower || target == bounds->upper;
                    for (std::size_t j = 0; j < p.count; ++j) {
                        auto& value = field[p.nodes[j].index];
                        value = fixed ? target : std::clamp(value, bounds->lower, bounds->upper);
                    }
                }
            }
        }
    }
};

class LocalKriging {
    NeighborSearch tree_;
    Kriging kriging_;
public:
    LocalKriging(const std::vector<Constraint>& points, const Options& opt)
        : tree_(points, opt), kriging_(opt.kriging) {}

    void correct(const Grid& grid, const Spectral& spectral, const std::vector<Constraint>& points,
                 const std::vector<double>& residuals,
                 std::vector<double>& field) const {
        std::vector<std::pair<double, std::size_t>> heap;
        std::vector<std::size_t> ids, previous;
        std::vector<double> coefficients;
        KrigingSystem system;
        double offset = 0;
        for (std::size_t j = 0; j < grid.ny; ++j) {
            const double y = std::fma(static_cast<double>(j), grid.dy, grid.y0);
            for (std::size_t i = 0; i < grid.nx; ++i) {
                const double x = std::fma(static_cast<double>(i), grid.dx, grid.x0);
                tree_.nearest(x, y, heap, ids);
                if (ids != previous) {
                    system.prepare(ids.size(), [&](std::size_t k) -> const Constraint& {
                        return points[ids[k]];
                    }, spectral, kriging_);
                    coefficients.clear();
                    for (auto id : ids)
                        coefficients.push_back(residuals[id]);
                    offset = system.solve(coefficients);
                    previous = ids;
                }
                double correction = offset;
                for (std::size_t k = 0; k < ids.size(); ++k)
                    correction += coefficients[k] * node_covariance(i, j, points[ids[k]], spectral);
                field[j*grid.nx+i] += correction;
            }
        }
    }
};

inline std::vector<double> validate_trend(const Grid& grid, std::vector<double> trend) {
    require(trend.empty() || trend.size() == grid.nx * grid.ny, "GRFS: Размер массива тренда не совпадает с размером сетки");
    for (double z : trend)
        require(std::isfinite(z), "GRFS: Значение тренда должно быть конечным числом");
    return trend;
}

}

inline Statistics estimate_statistics(const Grid& grid, const std::vector<Point>& points,
                                      const std::vector<double>& trend = {}, const Options& options = {}) {
    detail::validate_grid(grid, options);
    detail::require(trend.empty() || trend.size() == grid.nx * grid.ny, "GRFS: Неверный размер массива тренда");
    const auto observations = detail::prepare_points(grid, points, options.max_control_points);
    return detail::statistics(detail::quantities(observations, trend));
}

class Simulator {
    Grid grid_;
    std::vector<double> trend_;
    std::vector<detail::Constraint> points_;
    std::vector<double> quantities_;
    std::optional<detail::ScoreTransform> transform_;
    detail::Model model_;
    detail::Spectral spectral_;
    detail::KrigingSystem global_;
    std::optional<detail::LocalKriging> local_;
    detail::Projection projection_;
    std::vector<double> targets_;
    double scale_, mean_;
    std::vector<double> secondary_offset_;
    double innovation_scale_ = 1.;
    std::size_t rx_ = 0, ry_ = 0, width_ = 0;
    std::vector<double> stencil_;

    void prepare_secondary(const Options& options, std::vector<double> secondary) {
        detail::require(secondary.size() == grid_.nx * grid_.ny, "GRFS: Размер дополнительной сетки не совпадает с размером основной");
        const auto stats = detail::statistics(secondary);
        detail::require(stats.standard_deviation > 0., "GRFS: Все значения дополнительной сетки одинаковы");
        double rho = options.correlation_coefficient;
        if (options.estimate_correlation) {
            std::vector<double> paired;
            paired.reserve(points_.size());
            for (const auto& point : points_)
                paired.push_back(point.evaluate(secondary));
            rho = gaussian_surface::marginal::correlation(targets_, paired);
        } else {
            detail::require(std::abs(rho) <= 1., "GRFS: Коэффициент корреляции должен быть в диапазоне от −1 до 1");
        }
        if (rho == 0.) return;
        innovation_scale_ = std::sqrt(1. - rho*rho);
        for (auto& value : secondary)
            value = rho * ((value - stats.mean) / stats.standard_deviation);
        secondary_offset_ = std::move(secondary);
    }

    void prepare_correction() {
        if (!model_.compact() || spectral_.clipped()) return;
        rx_ = (std::min)(model_.radius_x(), grid_.nx - 1);
        ry_ = (std::min)(model_.radius_y(), grid_.ny - 1);
        if (spectral_.nx() - grid_.nx < rx_ || spectral_.ny() - grid_.ny < ry_) return;
        width_ = 2*rx_ + 1;
        const auto height = 2*ry_ + 1;
        std::size_t sources = 0;
        for (const auto& point : points_)
            sources += point.count;
        const double m = static_cast<double>(spectral_.nx() * spectral_.ny());
        const double area = static_cast<double>(width_) * static_cast<double>(height);
        if (area > m || static_cast<double>(sources) * area > m * (1. + std::log2(m)) ||
            width_ > stencil_.max_size() / height) return;
        stencil_.resize(width_ * height);
        for (std::size_t y = 0; y < height; ++y) {
            for (std::size_t x = 0; x < width_; ++x) {
                const auto hx = static_cast<std::ptrdiff_t>(x) - static_cast<std::ptrdiff_t>(rx_);
                const auto hy = static_cast<std::ptrdiff_t>(y) - static_cast<std::ptrdiff_t>(ry_);
                stencil_[y*width_+x] = spectral_.correlation(hx, hy);
            }
        }
    }

    void correct(std::vector<double>& field, const std::vector<double>& coefficients) const {
        if (stencil_.empty()) {
            std::vector<double> impulses(field.size());
            for (std::size_t i = 0; i < points_.size(); ++i) {
                for (std::size_t s = 0; s < points_[i].count; ++s) {
                    const auto& node = points_[i].nodes[s];
                    impulses[node.index] += node.weight * coefficients[i];
                }
            }
            const auto correction = spectral_.convolve(impulses);
            for (std::size_t i = 0; i < field.size(); ++i)
                field[i] += correction[i];
            return;
        }
        for (std::size_t i = 0; i < points_.size(); ++i) {
            for (std::size_t s = 0; s < points_[i].count; ++s) {
                const auto& node = points_[i].nodes[s];
                const double weight = coefficients[i] * node.weight;
                const auto x0 = node.x > rx_ ? node.x - rx_ : 0;
                const auto y0 = node.y > ry_ ? node.y - ry_ : 0;
                const auto x1 = (std::min)(node.x + rx_, grid_.nx - 1);
                const auto y1 = (std::min)(node.y + ry_, grid_.ny - 1);
                for (std::size_t y = y0; y <= y1; ++y) {
                    const auto offset = (y + ry_ - node.y)*width_ + (x0 + rx_ - node.x);
                    for (std::size_t x = x0; x <= x1; ++x)
                        field[y*grid_.nx+x] += weight * stencil_[offset + (x-x0)];
                }
            }
        }
    }

public:
    Simulator(Grid grid, const Covariance& covariance, const std::vector<Point>& points = {},
              std::vector<double> trend = {}, Options options = {},
              std::vector<double> secondary = {})
        : grid_(detail::validate_grid(grid, options)), trend_(detail::validate_trend(grid_, std::move(trend))),
          points_(detail::prepare_points(grid_, points, options.max_control_points)),
          quantities_(options.distribution == Distribution::gaussian ? std::vector<double>{}
                                                                   : detail::quantities(points_, trend_)),
          transform_(options.distribution == Distribution::gaussian ? std::nullopt
                           : std::make_optional<detail::ScoreTransform>(options, quantities_)),
          model_(grid_, covariance),
          spectral_(grid_, model_, options),
          scale_(std::sqrt(model_.sill())), mean_(options.mean.value_or(0.)) {
        if (!transform_ && trend_.empty() && !points_.empty() && (!options.mean || options.kriging == Kriging::ordinary)) {
            mean_ = 0.;
            double largest = 0.;
            for (const auto& p : points_)
                largest = (std::max)(largest, std::abs(p.target));
            if (largest > 0.) {
                double sum = 0.;
                for (const auto& p : points_)
                    sum += p.target / largest;
                mean_ = (sum / static_cast<double>(points_.size())) * largest;
            }
        }
        targets_.reserve(points_.size());
        for (std::size_t i = 0; i < points_.size(); ++i) {
            const auto& p = points_[i];
            const double residual = transform_ ? transform_->forward(quantities_[i])
                : (p.target - (trend_.empty() ? mean_ : p.evaluate(trend_))) / scale_;
            if (!std::isfinite(residual)) throw std::overflow_error("GRFS: Переполнение при стандартизации отметки поверхности");
            targets_.push_back(residual);
        }
        if (options.colocated_cokriging) prepare_secondary(options, std::move(secondary));
        if (points_.empty()) return;
        const bool local = options.search_mode == SearchMode::local && options.max_neighbors < points_.size();
        if (local || transform_) projection_.prepare(points_);
        if (local) {
            local_.emplace(points_, options);
        } else {
            global_.prepare(points_.size(), [&](std::size_t i) -> const detail::Constraint& {
                return points_[i];
            }, spectral_, options.kriging);
            prepare_correction();
        }
    }

    PreparationInfo info() const {
        return {spectral_.nx(), spectral_.ny(), points_.size(), !stencil_.empty()};
    }

    std::vector<double> generate(std::uint64_t seed) const {
        auto field = spectral_.sample(seed);
        if (!secondary_offset_.empty()) {
            for (std::size_t i = 0; i < field.size(); ++i)
                field[i] = secondary_offset_[i] + innovation_scale_ * field[i];
        }
        if (!points_.empty()) {
            auto rhs = targets_;
            for (std::size_t i = 0; i < rhs.size(); ++i)
                rhs[i] -= points_[i].evaluate(field);
            if (local_) {
                local_->correct(grid_, spectral_, points_, rhs, field);
                projection_.apply(points_, targets_, field);
            } else {
                const double offset = global_.solve(rhs);
                correct(field, rhs);
                if (offset != 0.) {
                    for (double& value : field)
                        value += offset;
                }
            }
        }
        if (transform_) {
            for (auto& value : field) {
                if (!std::isfinite(value)) throw std::overflow_error("GRFS: Переполнение при расчёте нормализованного значения");
                value = transform_->inverse(value);
            }
            for (std::size_t i = 0; i < points_.size(); ++i)
                if (points_[i].count == 1) field[points_[i].nodes[0].index] = quantities_[i];
            projection_.apply(points_, quantities_, field, &*transform_);
            if (!trend_.empty()) {
                for (std::size_t i = 0; i < field.size(); ++i)
                    field[i] += trend_[i];
            }
        } else {
            for (std::size_t i = 0; i < field.size(); ++i)
                field[i] = field[i] * scale_ + (trend_.empty() ? mean_ : trend_[i]);
        }
        for (double value : field)
            if (!std::isfinite(value)) throw std::overflow_error("GRFS: Переполнение при расчёте отметки поверхности");

        const double reference = transform_ ? 1. : (std::max)(1., scale_);
        for (const auto& p : points_) {
            double magnitude = (std::max)(std::abs(p.target), reference);
            for (std::size_t s = 0; s < p.count; ++s)
                magnitude = (std::max)(magnitude, std::abs(field[p.nodes[s].index]));
            if (!(std::abs(p.evaluate(field) - p.target) <= 1e-9 * magnitude))
                throw std::runtime_error("GRFS: Отклонение от заданного значения в контрольной точке превышает допустимую погрешность");
        }
        return field;
    }
};

}
#endif
