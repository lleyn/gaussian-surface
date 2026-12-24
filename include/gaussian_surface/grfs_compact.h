#pragma once

// GRFS на прямоугольной сетке. Подготовка выполняется один раз для всех вызовов generate().
#include <Eigen/Cholesky>
#include <pocketfft_hdronly.h>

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
#include <type_traits>
#include <utility>
#include <vector>

#include "neighbor_search.h"
#include "surface_statistics.h"

namespace surface_grfs {
inline namespace compact {

using DefaultSearch = neighbor_search::KdTree<2>;

// 1. Сетка и параметры. Порядок узлов в массиве поля задаёт индекс y * nx + x.
struct Grid {
    std::size_t nx, ny;
    double x0, y0, dx, dy;
};
struct Point { double x, y, value; };

enum class Kernel { spherical, exponential, gaussian, matern32 };

struct Structure {
    Kernel kernel;
    double partial_sill, major_range, minor_range;
    double azimuth_deg = 0;
};

struct Covariance {
    double nugget = 0.;
    std::vector<Structure> structures{{Kernel::spherical, 1, 1, 1, 0}};
};

enum class Kriging { simple, ordinary };
enum class SearchMode { global, local };

using gaussian_surface::marginal::Distribution;
using gaussian_surface::marginal::Statistics;

struct Options {
    std::optional<double> mean;
    std::size_t fft_threads = 1, max_embedding_nodes = 16 * 1024 * 1024, max_control_points = 2048;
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
};

struct PreparationInfo {
    std::size_t embedding_nx, embedding_ny, control_points;
    bool compact_correction;
};

namespace detail {

using gaussian_surface::marginal::ScoreTransform;
using gaussian_surface::marginal::require;
using Values = std::vector<double>;
using Indices = std::vector<std::size_t>;

// 2. Одинаковые требования к входным данным для статистики и моделирования.
inline Grid validate_grid(Grid grid, const Options& options, const Values& trend) {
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
    require(trend.empty() || trend.size() == grid.nx * grid.ny, "GRFS: Размер массива тренда не совпадает с размером сетки");
    for (double z : trend) require(std::isfinite(z), "GRFS: Значение тренда должно быть конечным числом");
    return grid;
}

// 3. Ковариация. Угол и дальности задают направление и масштаб связи между узлами.
class Model {
    struct Term { Structure spec; double sine, cosine; };
    double dx_, dy_;
    std::vector<Term> terms_;

    static std::size_t support_steps(double extent, double spacing) {
        const double steps = std::ceil(extent / spacing);
        constexpr auto cap = (std::numeric_limits<std::ptrdiff_t>::max)() / 4;
        if (!(steps < static_cast<double>(cap))) return static_cast<std::size_t>(cap);
        return static_cast<std::size_t>(steps);
    }
public:
    double sill;
    std::size_t radius_x = 0, radius_y = 0;
    bool compact = true;

    Model(const Grid& grid, const Covariance& covariance)
        : dx_(grid.dx), dy_(grid.dy), sill(covariance.nugget) {
        require(std::isfinite(sill) && sill >= 0, "GRFS: Неверно задан эффект самородка");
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
            sill += s.partial_sill;
            const double rx = std::hypot(s.major_range * sine, s.minor_range * cosine);
            const double ry = std::hypot(s.major_range * cosine, s.minor_range * sine);
            radius_x = (std::max)(radius_x, support_steps(rx, dx_));
            radius_y = (std::max)(radius_y, support_steps(ry, dy_));
            if (s.kernel != Kernel::spherical) compact = false;
        }
        require(std::isfinite(sill) && sill > 0, "GRFS: Суммарная дисперсия должна быть конечной и положительной");
        for (auto& t : terms_) t.spec.partial_sill /= sill;
    }

    double correlation(std::ptrdiff_t hx, std::ptrdiff_t hy) const {
        if (hx == 0 && hy == 0) return 1.;
        const double x = static_cast<double>(hx) * dx_, y = static_cast<double>(hy) * dy_;
        if (!std::isfinite(x) || !std::isfinite(y))
            throw std::overflow_error("GRFS: Переполнение при расчёте смещения на расширенной сетке");
        double result = 0.;
        for (const auto& t : terms_) {
            const double a = (t.sine * x + t.cosine * y) / t.spec.major_range;
            const double b = (t.cosine * x - t.sine * y) / t.spec.minor_range;
            const double r2 = a * a + b * b;
            if (std::isnan(r2)) throw std::overflow_error("GRFS: Переполнение при повороте вектора смещения");
            result += t.spec.partial_sill * kernel_value(t.spec.kernel, r2);
        }
        return result;
    }

private:
    static double kernel_value(Kernel kernel, double r2) {
        constexpr double log20 = 2.9957322735539909934;
        switch (kernel) {
            case Kernel::spherical: {
                if (r2 >= 1.) return 0.;
                const double r = std::sqrt(r2);
                return (1. - r) * (1. - r) * (1. + 0.5 * r);
            }
            case Kernel::exponential: return std::exp(-log20 * std::sqrt(r2));
            case Kernel::gaussian: return std::exp(-log20 * r2);
            case Kernel::matern32: {
                const double v = 4.743864518390578 * std::sqrt(r2);
                return std::isfinite(v) ? (1. + v) * std::exp(-v) : 0.;
            }
        }
        throw std::logic_error("GRFS: Неизвестный тип ядра ковариации");
    }
};

// 4. Контрольная точка опирается на один, два или четыре узла.
struct SupportNode {
    std::size_t x, y, index;
    double weight;
};

struct Constraint {
    double target, x, y;
    std::array<SupportNode, 4> nodes{};
    std::size_t count = 0;
    const SupportNode* begin() const { return nodes.data(); }
    const SupportNode* end() const { return begin() + count; }

    double evaluate(const Values& field) const {
        double z = 0.;
        for (const auto& node : *this) z += node.weight * field[node.index];
        return z;
    }
    double residual(const Values& trend, double mean = 0.) const {
        return target - (trend.empty() ? mean : evaluate(trend));
    }
};
using Observations = std::vector<Constraint>;
struct AxisLocation { std::size_t lo, hi; double fraction; };

inline AxisLocation locate(double value, double first, double step, std::size_t n) {
    const double last = std::fma(static_cast<double>(n - 1), step, first);
    require(value >= first && value <= last, "GRFS: Точка находится за пределами сетки");
    if (value == last) return {n - 1, n - 1, 0};
    const double pos = (value - first) / step;
    const auto nearest = (std::min)(static_cast<std::size_t>(std::round(pos)), n - 1);
    if (value == std::fma(double(nearest), step, first)) return {nearest, nearest, 0};
    const auto lo = (std::min)(static_cast<std::size_t>(pos), n - 2);
    return {lo, lo + 1, std::clamp(pos - static_cast<double>(lo), 0., 1.)};
}

inline Observations prepare_points(const Grid& g, const std::vector<Point>& points, std::size_t limit) {
    std::map<std::pair<double, double>, double> unique;
    for (const auto& p : points) {
        require(std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.value),
                "GRFS: Данные наблюдения должны быть конечными числами");
        const auto [it, inserted] = unique.emplace(std::make_pair(p.x, p.y), p.value);
        require(inserted || it->second == p.value, "GRFS: В одной точке заданы разные значения");
        if (unique.size() > limit) throw std::length_error("GRFS: Превышено допустимое число контрольных точек");
    }
    Observations result;
    result.reserve(unique.size());
    for (const auto& [xy, value] : unique) {
        const auto x = locate(xy.first, g.x0, g.dx, g.nx);
        const auto y = locate(xy.second, g.y0, g.dy, g.ny);
        Constraint c{value, xy.first, xy.second};
        auto add = [&](std::size_t i, std::size_t j, double weight) {
            if (weight > 0) c.nodes[c.count++] = {i, j, i + j * g.nx, weight};
        };
        add(x.lo, y.lo, (1. - x.fraction) * (1. - y.fraction));
        add(x.hi, y.lo, x.fraction * (1. - y.fraction));
        add(x.lo, y.hi, (1. - x.fraction) * y.fraction);
        add(x.hi, y.hi, x.fraction * y.fraction);
        result.push_back(c);
    }
    return result;
}

inline Values quantities(const Observations& points, const Values& trend) {
    Values data;
    data.reserve(points.size());
    for (const auto& p : points) {
        const double z = p.residual(trend);
        require(std::isfinite(z), "GRFS: После вычитания тренда получено бесконечное или неопределённое значение");
        data.push_back(z);
    }
    return data;
}

// 5. Частоты случайного поля. По X достаточно хранить половину спектра.
namespace fft = ::POCKETFFT_NAMESPACE;

class Spectral {
    using Complex = std::complex<double>;
    using Buffer = std::vector<Complex>;
    std::size_t grid_x_, grid_y_, mx_, my_, workers_;
    Values amplitudes_, kernel_;
    bool clipped_ = false;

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

    static std::size_t wrap(std::ptrdiff_t d, std::size_t n) { return d < 0 ? n - std::size_t(-d) : std::size_t(d); }
    std::size_t columns() const { return mx_ / 2 + 1; }

    fft::stride_t real_strides() const { return {std::ptrdiff_t(mx_ * sizeof(double)), sizeof(double)}; }
    fft::stride_t complex_strides() const { return {std::ptrdiff_t(columns() * sizeof(Complex)), sizeof(Complex)}; }

    Buffer forward(const Values& data) const {
        Buffer freq(my_ * columns());
        fft::r2c({my_, mx_}, real_strides(), complex_strides(), {0, 1}, fft::FORWARD,
                 data.data(), freq.data(), 1., workers_);
        return freq;
    }

    // Обратное преобразование по X выполняем только для строк выходной сетки.
    void inverse(Buffer& freq, Values& data, std::size_t rows, double scale) const {
        const auto strides = complex_strides();
        if (my_ > 1)
            fft::c2c({my_, columns()}, strides, strides, {0}, fft::BACKWARD,
                     freq.data(), freq.data(), 1., workers_);
        fft::c2r({rows, mx_}, strides, real_strides(), 1, fft::BACKWARD,
                 freq.data(), data.data(), scale, workers_);
    }

    bool self_conjugate_x(std::size_t x) const { return x == 0 || 2 * x == mx_; }

    // C(x, y) = C(-x, -y). Вторую половину строк получаем отражением обеих осей.
    void fill_kernel(const Model& model) {
        kernel_.resize(mx_ * my_);
        for (std::size_t y = 0; y <= my_ / 2; ++y) {
            const auto hy = static_cast<std::ptrdiff_t>(y);
            for (std::size_t x = 0; x < mx_; ++x) {
                const auto hx = std::ptrdiff_t(x) - (x > mx_ / 2 ? std::ptrdiff_t(mx_) : 0);
                double c = model.correlation(hx, hy);
                if (2 * x == mx_ || 2 * y == my_) c = 0.5 * (c + model.correlation(-hx, hy));
                kernel_[y * mx_ + x] = c;
            }
            if (y && 2 * y < my_) {
                const auto row = kernel_.begin() + y * mx_;
                const auto mirror = kernel_.begin() + (my_ - y) * mx_;
                *mirror = *row;
                std::reverse_copy(row + 1, row + mx_, mirror + 1);
            }
        }
    }

    // Сильно отрицательные значения требуют большей сетки, если расширение разрешено.
    static bool spectrum_fits(const Buffer& freq, bool periodic) {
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
        return periodic || smallest >= -tolerance;
    }

    void normalize_spectrum(Buffer& freq) {
        const std::size_t count = mx_ * my_;
        amplitudes_.resize(freq.size());
        long double sum = 0;
        for (std::size_t y = 0; y < my_; ++y) {
            const auto mirror_y = y ? my_ - y : 0;
            for (std::size_t x = 0; x < columns(); ++x) {
                const auto i = y * columns() + x;
                const bool paired = self_conjugate_x(x);
                double lambda = freq[i].real();
                if (paired) lambda = 0.5 * (lambda + freq[mirror_y * columns() + x].real());
                if (lambda < 0.) clipped_ = true;
                amplitudes_[i] = (std::max)(0.0, lambda);
                sum += paired ? amplitudes_[i] : 2. * amplitudes_[i];
            }
        }
        const double variance = static_cast<double>(sum / count);
        if (!(std::isfinite(variance) && variance > 0)) throw std::runtime_error("GRFS: Неверное значение спектральной дисперсии");
        for (std::size_t i = 0; i < freq.size(); ++i) {
            const double lambda = amplitudes_[i] / variance;
            amplitudes_[i] = std::sqrt(lambda);
            if (clipped_) freq[i] = lambda;
        }
        // При обрезке отрицательных значений обновляем и ковариацию для кригинга.
        if (clipped_) inverse(freq, kernel_, my_, 1. / double(count));
        else if (variance != 1.)
            for (double& c : kernel_) c /= variance;
    }

public:
    Spectral(const Grid& grid, const Model& model, const Options& opt)
        : grid_x_(grid.nx), grid_y_(grid.ny),
          mx_(initial_length(grid.nx, model.compact, model.radius_x, opt.simulation_extent_factor)),
          my_(initial_length(grid.ny, model.compact, model.radius_y, opt.simulation_extent_factor)),
          workers_(opt.fft_threads) {
        if (const auto hw = std::thread::hardware_concurrency()) workers_ = (std::min)(workers_, std::size_t(hw));
        const std::size_t usable = (std::min)(opt.max_embedding_nodes, Buffer{}.max_size());
        if (mx_ > usable / my_)
            throw std::length_error("GRFS: Превышен лимит узлов расширенной сетки (max_embedding_nodes). Проверьте радиус влияния и геометрию сетки");
        for (;;) {
            fill_kernel(model);
            auto freq = forward(kernel_);
            if (spectrum_fits(freq, opt.simulation_extent_factor == 0)) {
                normalize_spectrum(freq);
                return;
            }
            if (mx_ > usable / my_ / 2)
                throw std::runtime_error("GRFS: При подборе сетки для спектрального моделирования достигнут лимит узлов (max_embedding_nodes)");
            const double xr = double(model.radius_x) / mx_, yr = double(model.radius_y) / my_;
            if (grid_y_ == 1 || (grid_x_ > 1 && xr >= yr)) mx_ *= 2;
            else my_ *= 2;
        }
    }

    std::size_t nx() const { return mx_; }
    std::size_t ny() const { return my_; }
    bool clipped() const { return clipped_; }
    void release_kernel() { Values().swap(kernel_); }
    double correlation(std::ptrdiff_t hx, std::ptrdiff_t hy) const {
        return kernel_[wrap(hy, my_) * mx_ + wrap(hx, mx_)];
    }

    // Обходим частоты в фиксированном порядке, чтобы повторять результат по seed.
    Values sample(std::uint64_t seed) const {
        std::mt19937_64 rng(seed);
        std::normal_distribution<double> normal;
        Buffer freq(amplitudes_.size());
        constexpr double inv_sqrt2 = 0.70710678118654752440084436210485;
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
                    freq[i] = Complex(a * inv_sqrt2, (mirrored ? -b : b) * inv_sqrt2);
                    if (self_conjugate_x(x))
                        freq[mirror_y * columns() + x] = std::conj(freq[i]);
                }
            }
        }
        Values field(mx_ * grid_y_);
        inverse(freq, field, grid_y_, 1. / std::sqrt(static_cast<double>(mx_ * my_)));
        if (grid_x_ == mx_) return field;
        Values result;
        result.reserve(grid_x_ * grid_y_);
        for (std::size_t y = 0; y < grid_y_; ++y) {
            const auto row = field.begin() + y * mx_;
            result.insert(result.end(), row, row + grid_x_);
        }
        return result;
    }

    void add_correction(Values& field, const Observations& points, const Values& coefficients) const {
        Values impulses(mx_ * my_);
        for (std::size_t i = 0; i < points.size(); ++i)
            for (const auto& node : points[i])
                impulses[node.y * mx_ + node.x] += node.weight * coefficients[i];
        auto freq = forward(impulses);
        for (std::size_t i = 0; i < freq.size(); ++i)
            freq[i] *= amplitudes_[i] * amplitudes_[i];
        inverse(freq, impulses, grid_y_, 1. / static_cast<double>(mx_ * my_));
        for (std::size_t y = 0; y < grid_y_; ++y)
            for (std::size_t x = 0; x < grid_x_; ++x)
                field[y * grid_x_ + x] += impulses[y * mx_ + x];
    }

    // Ковариации берём из того же ядра, по которому сгенерировано поле.
    double correlation(std::size_t x, std::size_t y, const SupportNode& node) const {
        return correlation(std::ptrdiff_t(x) - std::ptrdiff_t(node.x), std::ptrdiff_t(y) - std::ptrdiff_t(node.y));
    }
    double covariance(std::size_t x, std::size_t y, const Constraint& point) const {
        double sum = 0.;
        for (const auto& v : point) sum += v.weight * correlation(x, y, v);
        return sum;
    }
    double covariance(const Constraint& a, const Constraint& b) const {
        double sum = 0.;
        for (const auto& u : a)
            for (const auto& v : b)
                sum += u.weight * v.weight * correlation(u.x, u.y, v);
        return sum;
    }
};

// 6. Кригинг и точная привязка используют общее разложение Холецкого.
class Cholesky {
    Eigen::MatrixXd lower_;
    Eigen::VectorXd diagonal_;

public:
    static void check_size(std::size_t count) {
        constexpr auto max_entries = (std::min)(std::size_t((std::numeric_limits<Eigen::Index>::max)()),
                                                 (std::numeric_limits<std::size_t>::max)() / sizeof(double));
        if (count && count > max_entries / count)
            throw std::length_error("GRFS: Переполнение при расчёте размера матрицы контрольных точек");
    }

    template<class Entry>
    void factor(std::size_t count, Entry entry) {
        check_size(count);
        const auto n = static_cast<Eigen::Index>(count);
        lower_.resize(n, n);
        for (std::size_t j = 0; j < count; ++j)
            for (std::size_t i = j; i < count; ++i)
                lower_(i, j) = entry(i, j);

        // Даже при успешном разложении очень малый остаток означает зависимые данные.
        diagonal_ = lower_.diagonal();
        Eigen::LLT<Eigen::Ref<Eigen::MatrixXd>> chol(lower_);
        constexpr double tolerance = 64. * std::numeric_limits<double>::epsilon();
        require(chol.info() == Eigen::Success &&
                (lower_.diagonal().array().square() > tolerance * diagonal_.array()).all(),
                "GRFS: Контрольные точки с точными значениями образуют зависимую или плохо обусловленную систему");
    }

    void solve(Values& rhs) const {
        Eigen::Map<Eigen::VectorXd> x(rhs.data(), lower_.rows());
        lower_.triangularView<Eigen::Lower>().solveInPlace(x);
        lower_.transpose().triangularView<Eigen::Upper>().solveInPlace(x);
    }
};

class KrigingSystem {
    Cholesky matrix_;
    Values inverse_ones_;
    double denominator_ = 0.;

public:
    template<class Entry>
    void prepare(std::size_t n, Entry covariance, Kriging kriging) {
        matrix_.factor(n, covariance);
        inverse_ones_.clear();
        if (kriging == Kriging::simple) return;
        inverse_ones_.assign(n, 1.);
        matrix_.solve(inverse_ones_);
        denominator_ = std::accumulate(inverse_ones_.begin(), inverse_ones_.end(), 0.);
        require(std::isfinite(denominator_) && denominator_ > 0, "GRFS: Матрица обычного кригинга вырождена");
    }

    // На входе отклонения в точках. На выходе коэффициенты и общая поправка к среднему.
    double solve(Values& rhs) const {
        matrix_.solve(rhs);
        if (inverse_ones_.empty()) return 0.;
        const double offset = std::accumulate(rhs.begin(), rhs.end(), 0.) / denominator_;
        for (std::size_t i = 0; i < rhs.size(); ++i)
            rhs[i] -= offset * inverse_ones_[i];
        return offset;
    }
};

// 7. Точки с общими узлами привязываем вместе, сохраняя границы распределения.
class Projection {
    struct Block { Indices ids; Cholesky matrix; };
    std::vector<Block> blocks_;

    // Для отдельной точки достаточно распределить ошибку по узлам, не достигшим границы.
    static void bind_one(const Constraint& p, double target, const ScoreTransform& bounds, Values& field) {
        for (std::size_t pass = 0; pass < p.count; ++pass) {
            const double error = target - p.evaluate(field);
            if (error == 0.) return;
            const double limit = error > 0. ? bounds.upper : bounds.lower;
            double norm = 0.;
            for (const auto& node : p)
                if (field[node.index] != limit) norm += node.weight * node.weight;
            if (norm == 0.) return;
            for (const auto& node : p) {
                auto& value = field[node.index];
                if (value != limit) value = std::clamp(value + error * node.weight / norm, bounds.lower, bounds.upper);
            }
        }
    }

public:
    void prepare(const Grid& g, const Observations& points) {
        // Координаты уже уникальны. Для точных узлов общих опор быть не может.
        if (std::all_of(points.begin(), points.end(), [&](const auto& p) {
            const auto& node = p.nodes[0];
            return p.count == 1 && p.x == std::fma(double(node.x), g.dx, g.x0)
                                && p.y == std::fma(double(node.y), g.dy, g.y0);
        })) return;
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
        for (std::size_t i = 0; i < points.size(); ++i)
            for (const auto& node : points[i]) {
                const auto [it, inserted] = owner.emplace(node.index, i);
                if (!inserted) parent[root(i)] = root(it->second);
            }
        std::vector<Indices> groups(points.size());
        for (std::size_t i = 0; i < points.size(); ++i) groups[root(i)].push_back(i);
        for (auto& ids : groups) {
            if (ids.empty() || (ids.size() == 1 && points[ids.front()].count == 1)) continue;
            auto& block = blocks_.emplace_back();
            block.ids = std::move(ids);
            block.matrix.factor(block.ids.size(), [&](std::size_t i, std::size_t j) {
                double dot = 0;
                for (const auto& u : points[block.ids[i]])
                    for (const auto& v : points[block.ids[j]])
                        if (u.index == v.index) dot += u.weight * v.weight;
                return dot;
            });
        }
    }

    void apply(const Observations& points, const Values& targets, Values& field,
               const ScoreTransform* bounds = nullptr) const {
        Values rhs;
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
                    if (done && std::abs(error) > 1.e-12 * (1. + std::abs(targets[id]))) done = false;
                }
                if (done) break;
                if (pass == 10000)
                    throw std::runtime_error("GRFS: Границы несовместимы с наблюдениями или расчёт проекции не сошёлся");
                block.matrix.solve(rhs);
                for (std::size_t i = 0; i < block.ids.size(); ++i)
                    for (const auto& node : points[block.ids[i]])
                        field[node.index] += node.weight * rhs[i];
                if (!bounds) break;
                for (auto id : block.ids) {
                    const auto& p = points[id];
                    const double target = targets[id];
                    const bool fixed = p.count == 1 || target == bounds->lower || target == bounds->upper;
                    for (const auto& node : p) {
                        auto& value = field[node.index];
                        value = fixed ? target : std::clamp(value, bounds->lower, bounds->upper);
                    }
                }
            }
        }
    }
};

// 8. Локальный кригинг. Рабочие массивы принадлежат одному вызову generate().
template<class SearchEngine>
class LocalKriging {
    SearchEngine search_;
    neighbor_search::Query query_;
    Kriging kriging_;

    // Для каждой пары соседей храним одно значение ковариации в нижнем треугольнике.
    static std::size_t index(std::size_t i, std::size_t j) { return i * (i + 1) / 2 + j; }

    void select(double x, double y, std::size_t count, neighbor_search::Candidates& found, Indices& ids) const {
        found.clear();
        search_.nearest({x, y}, query_, found);
        ids.resize(found.size());
        std::transform(found.begin(), found.end(), ids.begin(), [](const auto& c) { return c.second; });
        std::sort(ids.begin(), ids.end());
        if constexpr (!std::is_same_v<SearchEngine, DefaultSearch>) {
            require(ids.size() == query_.count && !ids.empty() && ids.back() < count &&
                    std::adjacent_find(ids.begin(), ids.end()) == ids.end(),
                    "GRFS: Внешний поиск вернул неверный набор соседей");
        }
    }

public:
    LocalKriging(const Observations& points, const Options& opt)
        : query_{opt.max_neighbors, std::numeric_limits<double>::infinity(), opt.approximate_search},
          kriging_(opt.kriging) {
        for (std::size_t i = 0; i < points.size(); ++i) search_.add({points[i].x, points[i].y}, i, true);
        search_.build();
    }

    void correct(const Grid& grid, const Spectral& spectral, const Observations& points,
                 const Values& residuals, Values& field) const {
        const auto n = query_.count;
        Cholesky::check_size(n);
        neighbor_search::Candidates found;
        Indices ids, prepared, previous(n);
        Values covariance(index(n, 0)), next(covariance.size()), coefficients(n);
        KrigingSystem system;
        double offset = 0.;

        // Списки отсортированы. Ковариации общих пар переносим из предыдущей системы.
        auto update = [&] {
            for (std::size_t i = 0, j = 0; i < n; ++i) {
                while (j < prepared.size() && prepared[j] < ids[i]) ++j;
                previous[i] = j < prepared.size() && prepared[j] == ids[i] ? j : n;
                coefficients[i] = residuals[ids[i]];
            }
            system.prepare(n, [&](std::size_t i, std::size_t j) {
                const auto a = previous[i], b = previous[j];
                auto& value = next[index(i, j)];
                value = a < n && b < n ? covariance[index(a, b)] : spectral.covariance(points[ids[i]], points[ids[j]]);
                return value;
            }, kriging_);
            covariance.swap(next);
            offset = system.solve(coefficients);
            prepared.swap(ids);
        };

        for (std::size_t j = 0; j < grid.ny; ++j) {
            const double y = std::fma(static_cast<double>(j), grid.dy, grid.y0);
            for (std::size_t i = 0; i < grid.nx; ++i) {
                const double x = std::fma(static_cast<double>(i), grid.dx, grid.x0);
                select(x, y, points.size(), found, ids);
                if (ids != prepared) update();
                double correction = offset;
                for (std::size_t k = 0; k < n; ++k)
                    correction += coefficients[k] * spectral.covariance(i, j, points[prepared[k]]);
                field[j * grid.nx + i] += correction;
            }
        }
    }
};

// 9. Глобальный кригинг. Для короткой сферической модели готовим прямую поправку.
class GlobalKriging {
    KrigingSystem system_;
    std::size_t rx_ = 0, ry_ = 0, width_ = 0;
    Values stencil_;

public:
    bool direct() const { return !stencil_.empty(); }

    void prepare(const Grid& g, const Observations& points, const Model& model, const Spectral& spectral, Kriging type) {
        system_.prepare(points.size(), [&](std::size_t i, std::size_t j) {
            return spectral.covariance(points[i], points[j]);
        }, type);
        if (!model.compact || spectral.clipped()) return;
        rx_ = (std::min)(model.radius_x, g.nx - 1);
        ry_ = (std::min)(model.radius_y, g.ny - 1);
        if (spectral.nx() - g.nx < rx_ || spectral.ny() - g.ny < ry_) return;
        width_ = 2 * rx_ + 1;
        const auto height = 2 * ry_ + 1;
        std::size_t sources = 0;
        for (const auto& p : points) sources += p.count;
        const double m = double(spectral.nx() * spectral.ny()), area = double(width_) * double(height);
        if (area > m || sources * area > m * (1. + std::log2(m)) || width_ > stencil_.max_size() / height) return;
        stencil_.reserve(width_ * height);
        const auto rx = std::ptrdiff_t(rx_), ry = std::ptrdiff_t(ry_);
        for (auto y = -ry; y <= ry; ++y)
            for (auto x = -rx; x <= rx; ++x)
                stencil_.push_back(spectral.correlation(x, y));
    }

    void correct(const Grid& g, const Spectral& spectral, const Observations& points,
                 Values& residuals, Values& field) const {
        const double offset = system_.solve(residuals);
        if (direct()) {
            for (std::size_t i = 0; i < points.size(); ++i)
                for (const auto& node : points[i]) add_node(g, node, residuals[i] * node.weight, field);
        } else spectral.add_correction(field, points, residuals);
        if (offset != 0.)
            for (double& value : field) value += offset;
    }

private:
    void add_node(const Grid& g, const SupportNode& node, double weight, Values& field) const {
        const auto x0 = node.x > rx_ ? node.x - rx_ : 0;
        const auto y0 = node.y > ry_ ? node.y - ry_ : 0;
        const auto x1 = (std::min)(node.x + rx_, g.nx - 1);
        const auto y1 = (std::min)(node.y + ry_, g.ny - 1);
        for (std::size_t y = y0; y <= y1; ++y) {
            const auto offset = (y + ry_ - node.y) * width_ + (x0 + rx_ - node.x);
            for (std::size_t x = x0; x <= x1; ++x)
                field[y * g.nx + x] += weight * stencil_[offset + (x - x0)];
        }
    }
};

} // namespace detail

// 10. Статистика наблюдений и генерация поверхностей.
inline Statistics estimate_statistics(const Grid& grid, const std::vector<Point>& points,
                                      const std::vector<double>& trend = {}, const Options& options = {}) {
    detail::validate_grid(grid, options, trend);
    const auto data = detail::prepare_points(grid, points, options.max_control_points);
    return gaussian_surface::marginal::statistics(detail::quantities(data, trend));
}

template<class Search = DefaultSearch>
class BasicSimulator {
    using Values = detail::Values;
    Grid grid_;
    Values trend_;
    detail::Observations points_;
    Values quantities_, targets_;
    std::optional<detail::ScoreTransform> transform_;
    detail::Model model_;
    detail::Spectral spectral_;
    detail::GlobalKriging global_;
    std::optional<detail::LocalKriging<Search>> local_;
    detail::Projection projection_;
    double scale_, mean_;

    // Масштабируем слагаемые, чтобы не переполнить сумму больших отметок.
    double observation_mean() const {
        double largest = 0., sum = 0.;
        for (const auto& p : points_) largest = (std::max)(largest, std::abs(p.target));
        if (largest == 0.) return 0.;
        for (const auto& p : points_) sum += p.target / largest;
        return (sum / double(points_.size())) * largest;
    }

    void prepare_targets(const Options& opt) {
        if (!transform_ && trend_.empty() && !points_.empty() && (!opt.mean || opt.kriging == Kriging::ordinary))
            mean_ = observation_mean();
        targets_.reserve(points_.size());
        for (std::size_t i = 0; i < points_.size(); ++i) {
            const double z = transform_ ? transform_->forward(quantities_[i]) : points_[i].residual(trend_, mean_) / scale_;
            if (!std::isfinite(z)) throw std::overflow_error("GRFS: Переполнение при стандартизации отметки поверхности");
            targets_.push_back(z);
        }
    }

    void condition(Values& field) const {
        auto residuals = targets_;
        for (std::size_t i = 0; i < points_.size(); ++i) residuals[i] -= points_[i].evaluate(field);
        if (local_) {
            local_->correct(grid_, spectral_, points_, residuals, field);
            projection_.apply(points_, targets_, field);
        } else global_.correct(grid_, spectral_, points_, residuals, field);
    }

    void restore_values(Values& field) const {
        if (!transform_) {
            if (trend_.empty() && mean_ == 0. && scale_ == 1.) return;
            for (std::size_t i = 0; i < field.size(); ++i)
                field[i] = field[i] * scale_ + (trend_.empty() ? mean_ : trend_[i]);
            return;
        }
        for (double& value : field) {
            if (!std::isfinite(value)) throw std::overflow_error("GRFS: Переполнение при расчёте нормализованного значения");
            value = transform_->inverse(value);
        }
        // После нелинейного преобразования снова привязываем узловые и межузловые точки.
        for (std::size_t i = 0; i < points_.size(); ++i)
            if (points_[i].count == 1) field[points_[i].nodes[0].index] = quantities_[i];
        projection_.apply(points_, quantities_, field, &*transform_);
        if (!trend_.empty())
            for (std::size_t i = 0; i < field.size(); ++i) field[i] += trend_[i];
    }

    void check_result(const Values& field) const {
        if (!std::all_of(field.begin(), field.end(), [](double v) { return std::isfinite(v); }))
            throw std::overflow_error("GRFS: Переполнение при расчёте отметки поверхности");
        const double reference = transform_ ? 1. : (std::max)(1., scale_);
        for (const auto& p : points_) {
            double magnitude = (std::max)(std::abs(p.target), reference);
            for (const auto& node : p) magnitude = (std::max)(magnitude, std::abs(field[node.index]));
            if (!(std::abs(p.evaluate(field) - p.target) <= 1e-9 * magnitude))
                throw std::runtime_error("GRFS: Отклонение от заданного значения в контрольной точке превышает допустимую погрешность");
        }
    }

public:
    BasicSimulator(Grid grid, const Covariance& covariance, const std::vector<Point>& points = {},
                   std::vector<double> trend = {}, Options options = {})
        : grid_(detail::validate_grid(grid, options, trend)), trend_(std::move(trend)),
          points_(detail::prepare_points(grid_, points, options.max_control_points)),
          quantities_(options.distribution == Distribution::gaussian ? Values{} : detail::quantities(points_, trend_)),
          transform_(options.distribution == Distribution::gaussian ? std::nullopt
                     : std::make_optional<detail::ScoreTransform>(options, quantities_)),
          model_(grid_, covariance), spectral_(grid_, model_, options),
          scale_(std::sqrt(model_.sill)), mean_(options.mean.value_or(0.)) {
        prepare_targets(options);
        const bool local = options.search_mode == SearchMode::local && options.max_neighbors < points_.size();
        if (local || transform_) projection_.prepare(grid_, points_);
        if (local) local_.emplace(points_, options);
        else if (!points_.empty()) global_.prepare(grid_, points_, model_, spectral_, options.kriging);
        // Только локальный кригинг обращается к полной таблице при каждой реализации.
        if (!local) spectral_.release_kernel();
    }

    PreparationInfo info() const { return {spectral_.nx(), spectral_.ny(), points_.size(), global_.direct()}; }

    std::vector<double> generate(std::uint64_t seed) const {
        auto field = spectral_.sample(seed);
        if (!points_.empty()) condition(field);
        restore_values(field);
        check_result(field);
        return field;
    }
};

using Simulator = BasicSimulator<>;

} // namespace compact
} // namespace surface_grfs
