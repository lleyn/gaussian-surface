#ifndef GAUSSIAN_SURFACE_SURFACE_GRFS_H
#define GAUSSIAN_SURFACE_SURFACE_GRFS_H

// GRFS. Моделирование поверхности по контрольным точкам на прямоугольной сетке.
// Для сборки нужны C++17, Eigen и pocketfft.h.
// Начните с Simulator::generate() в разделе 12. Для каждой новой поверхности
// достаточно передать другой seed уже подготовленному симулятору.
//
//  1–3   Статистика, распределение, входные данные и проверка параметров.
//  4–5   Ковариация и привязка точек к сетке.
//  6     Получение случайного поля через PocketFFT.
//  7–10  Кригинг и точное воспроизведение контрольных значений.
// 11–12  Оценка статистики и построение готовой поверхности.

#include <Eigen/Cholesky>
#include <pocketfft.h>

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

// ────────────────────────────────────────────────────────────────────────
// 1. Статистика и распределения. Общая часть для SGS и GRFS
// ────────────────────────────────────────────────────────────────────────

#include "surface_statistics.h"
#include "neighbor_search.h"

namespace surface_grfs {

using DefaultSearch = neighbor_search::KdTree<2>;

// ────────────────────────────────────────────────────────────────────────
// 2. Входные данные, настройки и сведения о подготовленной сетке
// ────────────────────────────────────────────────────────────────────────

// Номер узла в массиве равен y * nx + x. Первый узел имеет координаты (x0, y0).
struct Grid {
    std::size_t nx, ny;
    double x0, y0, dx, dy;
};

// Допуск учитывает округление x0 + i * шаг, но остаётся малой долей шага.
inline double snap_to_edge(double x, double first, double last, double step) {
    const double scale = (std::max)(std::abs(first), std::abs(last));
    const double tolerance = (std::min)(step * 1.e-7, 4. * std::numeric_limits<double>::epsilon() * scale);
    if (std::abs(x - first) <= tolerance) return first;
    if (std::abs(x - last) <= tolerance) return last;
    return x;
}

struct Point {
    double x, y;
    double value;
};

enum class Kernel { spherical, exponential, gaussian, matern32 };

// Одна составляющая ковариации. Дальности задаются в единицах координат.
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

    // Ресурсы и поиск соседей
    std::size_t fft_threads = 1;
    std::size_t max_embedding_nodes = 16 * 1024 * 1024;
    std::size_t max_control_points = 2048;
    Kriging kriging = Kriging::simple;
    SearchMode search_mode = SearchMode::global;
    std::size_t max_neighbors = 12;
    bool approximate_search = false;

    // Ноль оставляет сетку периодической без расширения.
    double simulation_extent_factor = 1.;

    // Распределение значений после вычитания тренда
    Distribution distribution = Distribution::gaussian;
    double standard_deviation = 1.;
    bool estimate_normal = false;
    std::optional<double> minimum, maximum;
    bool minimum_relative = false, maximum_relative = false;
    bool optimize_fft_size = false;  // Разрешить длины из множителей 2, 3 и 5.
    bool cache_local_weights = false;  // Запомнить соседей и веса для серии реализаций.
};

struct PreparationInfo {
    std::size_t embedding_nx, embedding_ny, control_points;
    bool compact_correction;
};

namespace detail {

using gaussian_surface::marginal::ScoreTransform;
using gaussian_surface::marginal::statistics;
using gaussian_surface::marginal::require;

// ────────────────────────────────────────────────────────────────────────
// 3. Проверка параметров, геометрии сетки и тренда
// ────────────────────────────────────────────────────────────────────────

inline void validate_options(const Options& options) {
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
}

inline void check_axis(std::size_t n, double first, double step) {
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
}

inline void validate_trend(const Grid& grid, const std::vector<double>& trend) {
    require(trend.empty() || trend.size() == grid.nx * grid.ny,
            "GRFS: Размер массива тренда не совпадает с размером сетки");
    for (double z : trend)
        require(std::isfinite(z), "GRFS: Значение тренда должно быть конечным числом");
}

inline Grid validate_grid(Grid grid, const Options& options, const std::vector<double>& trend) {
    validate_options(options);
    check_axis(grid.nx, grid.x0, grid.dx);
    check_axis(grid.ny, grid.y0, grid.dy);
    if (grid.nx > options.max_embedding_nodes / grid.ny)
        throw std::length_error("GRFS: Число узлов исходной сетки превышает лимит для расширенной сетки");
    validate_trend(grid, trend);
    return grid;
}

// ────────────────────────────────────────────────────────────────────────
// 4. Модель ковариации. Как расстояние и направление влияют на связь узлов
// ────────────────────────────────────────────────────────────────────────

class Model {
    struct Term {
        Structure spec;
        double sine, cosine;
    };
    double dx_, dy_, sill_;
    std::vector<Term> terms_;
    std::size_t radius_x_ = 0, radius_y_ = 0;
    bool compact_ = true;

public:
    Model(const Grid& grid, const Covariance& covariance)
        : dx_(grid.dx), dy_(grid.dy), sill_(covariance.nugget) {
        require(std::isfinite(sill_) && sill_ >= 0, "GRFS: Неверно задан эффект самородка");
        for (const auto& structure : covariance.structures)
            add_structure(structure);
        normalize_weights();
    }

    double sill() const { return sill_; }
    bool compact() const { return compact_; }
    std::size_t radius_x() const { return radius_x_; }
    std::size_t radius_y() const { return radius_y_; }

    double correlation(std::ptrdiff_t hx, std::ptrdiff_t hy) const {
        if (hx == 0 && hy == 0) return 1.;
        const double x = static_cast<double>(hx) * dx_;
        const double y = static_cast<double>(hy) * dy_;
        if (!std::isfinite(x) || !std::isfinite(y))
            throw std::overflow_error("GRFS: Переполнение при расчёте смещения на расширенной сетке");

        double result = 0.;
        for (const auto& term : terms_) {
            const double r2 = squared_distance(term, x, y);
            result += term.spec.partial_sill * kernel_value(term.spec.kernel, r2);
        }
        return result;
    }

private:
    static void validate_structure(const Structure& s) {
        require(std::isfinite(s.partial_sill) && s.partial_sill >= 0 &&
                std::isfinite(s.major_range) && s.major_range > 0 &&
                std::isfinite(s.minor_range) && s.minor_range > 0 &&
                std::isfinite(s.azimuth_deg), "GRFS: Неверно заданы параметры структуры ковариации");
        require(s.kernel == Kernel::spherical || s.kernel == Kernel::exponential ||
                s.kernel == Kernel::gaussian || s.kernel == Kernel::matern32,
                "GRFS: Неизвестный тип ядра ковариации");
    }

    void add_structure(const Structure& s) {
        validate_structure(s);
        if (s.partial_sill == 0) return;
        constexpr double radians_per_degree = 0.01745329251994329577;
        const double angle = std::remainder(s.azimuth_deg, 360.) * radians_per_degree;
        terms_.push_back({s, std::sin(angle), std::cos(angle)});
        sill_ += s.partial_sill;
        if (s.kernel != Kernel::spherical) compact_ = false;
        extend_radii(terms_.back());
    }

    void normalize_weights() {
        require(std::isfinite(sill_) && sill_ > 0, "GRFS: Суммарная дисперсия должна быть конечной и положительной");
        for (auto& term : terms_)
            term.spec.partial_sill /= sill_;
    }

    // Проекции повёрнутого эллипса определяют запас узлов по каждой оси.
    void extend_radii(const Term& term) {
        const auto& s = term.spec;
        const double x = std::hypot(s.major_range * term.sine, s.minor_range * term.cosine);
        const double y = std::hypot(s.major_range * term.cosine, s.minor_range * term.sine);
        radius_x_ = (std::max)(radius_x_, support_steps(x, dx_));
        radius_y_ = (std::max)(radius_y_, support_steps(y, dy_));
    }

    static std::size_t support_steps(double extent, double spacing) {
        const double steps = std::ceil(extent / spacing);
        constexpr auto cap = (std::numeric_limits<std::ptrdiff_t>::max)() / 4;
        if (!(steps < static_cast<double>(cap))) return static_cast<std::size_t>(cap);
        return static_cast<std::size_t>(steps);
    }

    // Поворачиваем смещение к осям эллипса и измеряем его в долях радиусов.
    static double squared_distance(const Term& term, double x, double y) {
        const double major = (term.sine * x + term.cosine * y) / term.spec.major_range;
        const double minor = (term.cosine * x - term.sine * y) / term.spec.minor_range;
        const double r2 = major * major + minor * minor;
        if (std::isnan(r2))
            throw std::overflow_error("GRFS: Переполнение при повороте вектора смещения");
        return r2;
    }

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

// ────────────────────────────────────────────────────────────────────────
// 5. Контрольные точки. Привязка координат к узлам сетки
// ────────────────────────────────────────────────────────────────────────

struct SupportNode {
    std::size_t x, y;
    std::size_t index;
    double weight;
};

struct Constraint {
    double target, x, y;
    std::array<SupportNode, 4> nodes{};
    std::size_t count = 0;

    void add_node(std::size_t x_index, std::size_t y_index, std::size_t nx, double weight) {
        if (weight > 0)
            nodes[count++] = {x_index, y_index, x_index + y_index * nx, weight};
    }

    const SupportNode* begin() const { return nodes.data(); }
    const SupportNode* end() const { return begin() + count; }

    // Внутри ячейки значение точки задают четыре узла, на ребре два, в узле один.
    double evaluate(const std::vector<double>& field) const {
        double z = 0.;
        for (const auto& node : *this) z += node.weight * field[node.index];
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
    if (value == last) return {n - 1, n - 1, 0};
    const double pos = (value - first) / step;
    const auto nearest = (std::min)(static_cast<std::size_t>(std::round(pos)), n - 1);
    if (value == std::fma(static_cast<double>(nearest), step, first))
        return {nearest, nearest, 0};
    const auto lo = (std::min)(static_cast<std::size_t>(pos), n - 2);
    return {lo, lo + 1, std::clamp(pos - static_cast<double>(lo), 0., 1.)};
}

using Observations = std::map<std::pair<double, double>, double>;

inline Observations unique_observations(const Grid& g, const std::vector<Point>& points, std::size_t limit) {
    Observations unique;
    const auto xmax = std::fma(double(g.nx - 1), g.dx, g.x0);
    const auto ymax = std::fma(double(g.ny - 1), g.dy, g.y0);
    for (auto p : points) {
        require(std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.value),
                "GRFS: Данные наблюдения должны быть конечными числами");
        p.x = snap_to_edge(p.x, g.x0, xmax, g.dx);
        p.y = snap_to_edge(p.y, g.y0, ymax, g.dy);
        const auto [it, inserted] = unique.emplace(std::make_pair(p.x, p.y), p.value);
        require(inserted || it->second == p.value, "GRFS: В одной точке заданы разные значения");
        if (unique.size() > limit)
            throw std::length_error("GRFS: Превышено допустимое число контрольных точек");
    }
    return unique;
}

inline Constraint bind_point(const Grid& grid, const Point& point) {
    const auto x = locate(point.x, grid.x0, grid.dx, grid.nx);
    const auto y = locate(point.y, grid.y0, grid.dy, grid.ny);
    const double left = 1. - x.fraction;
    const double bottom = 1. - y.fraction;
    Constraint result{point.value, point.x, point.y};
    result.add_node(x.lo, y.lo, grid.nx, left * bottom);
    result.add_node(x.hi, y.lo, grid.nx, x.fraction * bottom);
    result.add_node(x.lo, y.hi, grid.nx, left * y.fraction);
    result.add_node(x.hi, y.hi, grid.nx, x.fraction * y.fraction);
    return result;
}

inline std::vector<Constraint> prepare_points(const Grid& grid, const std::vector<Point>& points,
                                              std::size_t limit) {
    const auto unique = unique_observations(grid, points, limit);
    std::vector<Constraint> result;
    result.reserve(unique.size());
    for (const auto& [xy, value] : unique)
        result.push_back(bind_point(grid, {xy.first, xy.second, value}));
    return result;
}

// Если задан тренд, распределение строится по отклонениям от него.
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

// ────────────────────────────────────────────────────────────────────────
// 6. Спектральное моделирование. Рабочая сетка и преобразования PocketFFT
// ────────────────────────────────────────────────────────────────────────

namespace fft = ::POCKETFFT_NAMESPACE;

class Spectral {
    using Complex = std::complex<double>;
    using Buffer = std::vector<Complex>;
    std::size_t grid_x_, grid_y_;
    std::size_t mx_, my_;
    std::size_t workers_;
    std::vector<double> amplitudes_;
    std::vector<double> kernel_;
    bool clipped_ = false;
    bool periodic_;

public:
    Spectral(const Grid& grid, const Model& model, const Options& opt)
        : grid_x_(grid.nx), grid_y_(grid.ny),
          mx_(initial_length(grid.nx, model.compact(), model.radius_x(), opt)),
          my_(initial_length(grid.ny, model.compact(), model.radius_y(), opt)),
          workers_(opt.fft_threads), periodic_(opt.simulation_extent_factor == 0) {
        const auto hw = std::thread::hardware_concurrency();
        if (hw) workers_ = (std::min)(workers_, static_cast<std::size_t>(hw));
        prepare_spectrum(model, opt.max_embedding_nodes);
    }

    std::size_t nx() const { return mx_; }
    std::size_t ny() const { return my_; }
    bool clipped() const { return clipped_; }
    void release_kernel() { std::vector<double>().swap(kernel_); }

    double correlation(std::ptrdiff_t hx, std::ptrdiff_t hy) const {
        return kernel_[wrap(hy, my_) * mx_ + wrap(hx, mx_)];
    }

    // До привязки к точкам каждый узел имеет нулевое среднее и единичную дисперсию.
    std::vector<double> sample(std::uint64_t seed) const {
        auto freq = random_spectrum(seed);
        std::vector<double> field(mx_ * grid_y_);
        inverse(freq, field, grid_y_, 1. / std::sqrt(static_cast<double>(mx_ * my_)));
        return crop(std::move(field));
    }

    // Через свёртку распространяем поправки от контрольных точек по всей сетке.
    void add_correction(std::vector<double>& field, const std::vector<Constraint>& points,
                        const std::vector<double>& coefficients) const {
        auto impulses = scatter(points, coefficients);
        convolve(impulses);
        for (std::size_t y = 0; y < grid_y_; ++y)
            for (std::size_t x = 0; x < grid_x_; ++x)
                field[y * grid_x_ + x] += impulses[y * mx_ + x];
    }

private:
    // 6.1. Расширение сетки уменьшает влияние периодических повторов на краях.
    static std::size_t initial_length(std::size_t n, bool compact, std::size_t radius, const Options& opt) {
        const double factor = opt.simulation_extent_factor;
        if (factor == 0 || n == 1) return n;
        const auto base = compact ? (std::min)(n - 1, radius) : n - 1;
        const double pad = std::ceil(factor * static_cast<double>(base));
        const auto limit = static_cast<std::size_t>((std::numeric_limits<std::ptrdiff_t>::max)());
        if (!(pad < static_cast<double>(limit - n)))
            throw std::length_error("GRFS: Переполнение при расчёте размера расширенной сетки");
        const auto required = n + static_cast<std::size_t>(pad);
        if (opt.optimize_fft_size) return fft::detail::util::good_size_real(required);
        return next_power_of_two(required, limit);
    }

    static std::size_t next_power_of_two(std::size_t required, std::size_t limit) {
        std::size_t m = 1;
        while (m < required) {
            if (m > limit / 2)
                throw std::length_error("GRFS: Переполнение при округлении размера сетки до степени двойки");
            m *= 2;
        }
        return m;
    }

    void prepare_spectrum(const Model& model, std::size_t limit) {
        const auto usable = (std::min)(limit, Buffer{}.max_size());
        if (mx_ > usable / my_)
            throw std::length_error(
                "GRFS: Превышен лимит узлов расширенной сетки (max_embedding_nodes). Проверьте радиус влияния и геометрию сетки");
        while (!build(model))
            expand_grid(model, usable);
    }

    // Удваиваем ту сторону, где радиус влияния занимает большую долю сетки.
    void expand_grid(const Model& model, std::size_t usable) {
        if (mx_ > usable / my_ / 2)
            throw std::runtime_error(
                "GRFS: При подборе сетки для спектрального моделирования достигнут лимит узлов (max_embedding_nodes)");
        const double xr = static_cast<double>(model.radius_x()) / static_cast<double>(mx_);
        const double yr = static_cast<double>(model.radius_y()) / static_cast<double>(my_);
        if (grid_y_ == 1 || (grid_x_ > 1 && xr >= yr)) mx_ *= 2;
        else my_ *= 2;
    }

    // 6.2. Перевод между индексом массива и смещением относительно нулевого узла.
    static std::ptrdiff_t signed_lag(std::size_t pos, std::size_t n) {
        if (pos <= n / 2) return static_cast<std::ptrdiff_t>(pos);
        return -static_cast<std::ptrdiff_t>(n - pos);
    }

    static std::size_t wrap(std::ptrdiff_t lag, std::size_t n) {
        return lag < 0 ? n - static_cast<std::size_t>(-lag) : static_cast<std::size_t>(lag);
    }

    // 6.3. Храним частоты от нуля до середины спектра по X включительно.
    std::size_t columns() const { return mx_ / 2 + 1; }

    fft::stride_t real_strides() const {
        return {static_cast<std::ptrdiff_t>(mx_ * sizeof(double)), sizeof(double)};
    }

    fft::stride_t complex_strides() const {
        return {static_cast<std::ptrdiff_t>(columns() * sizeof(Complex)), sizeof(Complex)};
    }

    Buffer forward(const std::vector<double>& data) const {
        Buffer freq(my_ * columns());
        fft::r2c({my_, mx_}, real_strides(), complex_strides(), {0, 1}, fft::FORWARD,
                 data.data(), freq.data(), 1., workers_);
        return freq;
    }

    // По Y работаем в том же буфере, по X восстанавливаем только нужные строки.
    void inverse(Buffer& freq, std::vector<double>& data, std::size_t rows, double scale) const {
        const auto strides = complex_strides();
        if (my_ > 1)
            fft::c2c({my_, columns()}, strides, strides, {0}, fft::BACKWARD,
                     freq.data(), freq.data(), 1., workers_);
        fft::c2r({rows, mx_}, strides, real_strides(), 1, fft::BACKWARD,
                 freq.data(), data.data(), scale, workers_);
    }

    bool self_conjugate_x(std::size_t x) const {
        return x == 0 || 2 * x == mx_;
    }

    // 6.4. Из ковариации получаем амплитуду каждой частоты.
    bool build(const Model& model) {
        fill_kernel(model);
        auto freq = forward(kernel_);
        if (!spectrum_fits(freq)) return false;
        const double variance = collect_power(freq);
        normalize_spectrum(freq, variance);
        return true;
    }

    void fill_kernel(const Model& model) {
        kernel_.resize(mx_ * my_);
        for (std::size_t y = 0; y < my_; ++y) {
            const auto hy = signed_lag(y, my_);
            for (std::size_t x = 0; x < mx_; ++x) {
                const auto hx = signed_lag(x, mx_);
                double c = model.correlation(hx, hy);
                // На середине периода оба направления смещения попадают в один узел.
                if (2 * x == mx_ || 2 * y == my_)
                    c = 0.5 * (c + model.correlation(-hx, hy));
                kernel_[y * mx_ + x] = c;
            }
        }
    }

    // Сильно отрицательные значения требуют большей сетки, если расширение разрешено.
    bool spectrum_fits(const Buffer& freq) const {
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
        return periodic_ || smallest >= -tolerance;
    }

    double frequency_power(const Buffer& freq, std::size_t x, std::size_t y) const {
        const double power = freq[y * columns() + x].real();
        if (!self_conjugate_x(x)) return power;
        const auto mirror_y = y ? my_ - y : 0;
        return 0.5 * (power + freq[mirror_y * columns() + x].real());
    }

    double collect_power(const Buffer& freq) {
        amplitudes_.resize(freq.size());
        clipped_ = false;
        long double sum = 0;
        for (std::size_t y = 0; y < my_; ++y) {
            for (std::size_t x = 0; x < columns(); ++x) {
                const double power = frequency_power(freq, x, y);
                if (power < 0) clipped_ = true;
                const double valid_power = (std::max)(0., power);
                amplitudes_[y * columns() + x] = valid_power;
                // Учитываем и вторую половину спектра, которую не храним в памяти.
                sum += self_conjugate_x(x) ? valid_power : 2. * valid_power;
            }
        }
        return static_cast<double>(sum / static_cast<long double>(mx_ * my_));
    }

    void normalize_spectrum(Buffer& freq, double variance) {
        if (!(std::isfinite(variance) && variance > 0))
            throw std::runtime_error("GRFS: Неверное значение спектральной дисперсии");
        for (std::size_t i = 0; i < freq.size(); ++i) {
            const double power = amplitudes_[i] / variance;
            amplitudes_[i] = std::sqrt(power);
            if (clipped_) freq[i] = power;
        }
        // После обрезки кригинг должен использовать ту же ковариацию, что и генератор.
        if (clipped_) {
            inverse(freq, kernel_, my_, 1. / static_cast<double>(mx_ * my_));
        } else {
            for (double& value : kernel_) value /= variance;
        }
    }

    // 6.5. Генератор принадлежит одному вызову sample. Порядок обхода важен для seed.
    struct Noise {
        std::mt19937_64 rng;
        std::normal_distribution<double> normal;

        explicit Noise(std::uint64_t seed) : rng(seed) {}

        Complex draw(double amplitude, bool real_only, bool mirrored) {
            const double a = normal(rng) * amplitude;
            if (real_only) return a;
            const double b = normal(rng) * amplitude;
            constexpr double inv_sqrt2 = 0.70710678118654752440084436210485;
            return {a * inv_sqrt2, (mirrored ? -b : b) * inv_sqrt2};
        }
    };

    Buffer random_spectrum(std::uint64_t seed) const {
        Noise noise(seed);
        Buffer freq(amplitudes_.size());
        for (std::size_t y = 0; y <= my_ / 2; ++y)
            draw_row(freq, y, noise);
        return freq;
    }

    // Частоты за серединой строки записываем в зеркальную строку с обратным знаком мнимой части.
    void draw_row(Buffer& freq, std::size_t y, Noise& noise) const {
        const auto mirror_y = y ? my_ - y : 0;
        const auto width = y == mirror_y ? columns() : mx_;
        for (std::size_t x = 0; x < width; ++x) {
            const bool mirrored = x >= columns();
            const auto i = mirrored ? mirror_y * columns() + (mx_ - x) : y * columns() + x;
            const bool real_only = y == mirror_y && self_conjugate_x(x);
            freq[i] = noise.draw(amplitudes_[i], real_only, mirrored);
            if (!real_only && self_conjugate_x(x))
                freq[mirror_y * columns() + x] = std::conj(freq[i]);
        }
    }

    std::vector<double> crop(std::vector<double> data) const {
        if (grid_x_ == mx_) return data;
        std::vector<double> result(grid_x_ * grid_y_);
        for (std::size_t y = 0; y < grid_y_; ++y)
            std::copy_n(data.data() + y * mx_, grid_x_, result.data() + y * grid_x_);
        return result;
    }

    // 6.6. Собираем вклады точек в узлах и умножаем их спектр на спектр ковариации.
    std::vector<double> scatter(const std::vector<Constraint>& points,
                                const std::vector<double>& coefficients) const {
        std::vector<double> impulses(mx_ * my_);
        for (std::size_t i = 0; i < points.size(); ++i)
            for (const auto& node : points[i])
                impulses[node.y * mx_ + node.x] += node.weight * coefficients[i];
        return impulses;
    }

    void convolve(std::vector<double>& impulses) const {
        auto freq = forward(impulses);
        for (std::size_t i = 0; i < freq.size(); ++i)
            freq[i] *= amplitudes_[i] * amplitudes_[i];
        inverse(freq, impulses, grid_y_, 1. / static_cast<double>(mx_ * my_));
    }
};

// ────────────────────────────────────────────────────────────────────────
// 7. Система кригинга. Связи между точками и расчёт коэффициентов
// ────────────────────────────────────────────────────────────────────────

inline double node_correlation(std::size_t x, std::size_t y, const SupportNode& node,
                               const Spectral& spectral) {
    const auto hx = static_cast<std::ptrdiff_t>(x) - static_cast<std::ptrdiff_t>(node.x);
    const auto hy = static_cast<std::ptrdiff_t>(y) - static_cast<std::ptrdiff_t>(node.y);
    return spectral.correlation(hx, hy);
}

inline double node_covariance(std::size_t x, std::size_t y, const Constraint& point,
                              const Spectral& spectral) {
    double value = 0.;
    for (const auto& node : point)
        value += node.weight * node_correlation(x, y, node, spectral);
    return value;
}

// Точки могут находиться между узлами. Учитываем веса с обеих сторон.
inline double point_covariance(const Constraint& a, const Constraint& b, const Spectral& spectral) {
    double value = 0.;
    for (const auto& u : a)
        for (const auto& v : b)
            value += u.weight * v.weight * node_correlation(u.x, u.y, v, spectral);
    return value;
}

// Разложение выполняется на месте. Нижний треугольник используем повторно
// для поправок кригинга и для точной привязки точек с общими узлами.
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

    void solve(std::vector<double>& rhs) const {
        Eigen::Map<Eigen::VectorXd> x(rhs.data(), lower_.rows());
        lower_.triangularView<Eigen::Lower>().solveInPlace(x);
        lower_.transpose().triangularView<Eigen::Upper>().solveInPlace(x);
    }
};

class KrigingSystem {
    Cholesky matrix_;
    std::vector<double> inverse_ones_;
    double denominator_ = 0.;

public:
    template<class Entry>
    void prepare(std::size_t n, Entry covariance, Kriging kriging) {
        matrix_.factor(n, covariance);
        inverse_ones_.clear();
        if (kriging == Kriging::ordinary) prepare_mean(n);
    }

    // На входе отклонения в точках. На выходе коэффициенты и общая поправка к среднему.
    double solve(std::vector<double>& rhs, double weight_sum = 0.) const {
        matrix_.solve(rhs);
        if (inverse_ones_.empty()) return 0.;
        // Для обыкновенного кригинга сумма весов узла равна 1, сумма коэффициентов невязки равна 0.
        const double offset = (std::accumulate(rhs.begin(), rhs.end(), 0.) - weight_sum) / denominator_;
        for (std::size_t i = 0; i < rhs.size(); ++i)
            rhs[i] -= offset * inverse_ones_[i];
        return offset;
    }

private:
    // Обычный кригинг оценивает неизвестное среднее из той же системы.
    void prepare_mean(std::size_t n) {
        inverse_ones_.assign(n, 1.);
        matrix_.solve(inverse_ones_);
        denominator_ = std::accumulate(inverse_ones_.begin(), inverse_ones_.end(), 0.);
        require(std::isfinite(denominator_) && denominator_ > 0,
                "GRFS: Матрица обычного кригинга вырождена");
    }
};

// ────────────────────────────────────────────────────────────────────────
// 8. Локальный кригинг. Поиск соседей и повторное использование решения
// ────────────────────────────────────────────────────────────────────────

template<class Search>
class LocalKriging {
    using Indices = std::vector<std::size_t>;
    using Values = std::vector<double>;
    using Observations = std::vector<Constraint>;
    Search search_;
    neighbor_search::Query query_;
    Kriging kriging_;
    Indices cached_ids_;
    Values cached_weights_;

    // Для каждой пары соседей храним одно значение ковариации в нижнем треугольнике.
    static std::size_t index(std::size_t i, std::size_t j) { return i * (i + 1) / 2 + j; }

    struct Neighborhood {
        neighbor_search::Candidates found;
        Indices ids, prepared, previous;
        Values covariance, next;
        KrigingSystem system;

        explicit Neighborhood(std::size_t n) : previous(n), covariance(index(n, 0)), next(covariance.size()) {}

        void match_points() {
            for (std::size_t i = 0, j = 0; i < ids.size(); ++i) {
                while (j < prepared.size() && prepared[j] < ids[i]) ++j;
                previous[i] = j < prepared.size() && prepared[j] == ids[i] ? j : ids.size();
            }
        }

        // Заново вычисляем ковариации только для пар с новыми точками.
        void factor(const Observations& points, const Spectral& spectral, Kriging kriging) {
            match_points();
            const auto n = ids.size();
            system.prepare(n, [&](std::size_t i, std::size_t j) {
                const auto a = previous[i], b = previous[j];
                auto& value = next[index(i, j)];
                value = a < n && b < n ? covariance[index(a, b)] : point_covariance(points[ids[i]], points[ids[j]], spectral);
                return value;
            }, kriging);
            covariance.swap(next);
            prepared.swap(ids);
        }
    };

    bool select(double x, double y, std::size_t count, Neighborhood& work) const {
        auto& ids = work.ids;
        work.found.clear();
        search_.nearest({x, y}, query_, work.found);
        ids.resize(work.found.size());
        std::transform(work.found.begin(), work.found.end(), ids.begin(), [](const auto& c) { return c.second; });
        std::sort(ids.begin(), ids.end());
        if constexpr (!std::is_same_v<Search, DefaultSearch>) {
            require(ids.size() == query_.count && !ids.empty() && ids.back() < count &&
                    std::adjacent_find(ids.begin(), ids.end()) == ids.end(),
                    "GRFS: Внешний поиск вернул неверный набор соседей");
        }
        return ids != work.prepared;
    }

    template<class Visit>
    void traverse(const Grid& grid, const Spectral& spectral, const Observations& points, Visit visit) const {
        Neighborhood work(query_.count);
        for (std::size_t j = 0; j < grid.ny; ++j) {
            const double y = std::fma(double(j), grid.dy, grid.y0);
            for (std::size_t i = 0; i < grid.nx; ++i) {
                const double x = std::fma(double(i), grid.dx, grid.x0);
                const bool changed = select(x, y, points.size(), work);
                if (changed) work.factor(points, spectral, kriging_);
                visit(i, j, work, changed);
            }
        }
    }

    void cache_weights(const Grid& grid, const Spectral& spectral, const Observations& points) {
        const auto count = grid.nx * grid.ny, n = query_.count;
        if (count > (std::min)(cached_ids_.max_size(), cached_weights_.max_size()) / n)
            throw std::length_error("GRFS: Переполнение при расчёте размера кэша кригинга");
        cached_ids_.reserve(count * n);
        cached_weights_.reserve(count * n);
        Values weights(n);
        traverse(grid, spectral, points, [&](auto x, auto y, const Neighborhood& work, bool) {
            for (std::size_t k = 0; k < n; ++k)
                weights[k] = node_covariance(x, y, points[work.prepared[k]], spectral);
            work.system.solve(weights, 1.);
            cached_ids_.insert(cached_ids_.end(), work.prepared.begin(), work.prepared.end());
            cached_weights_.insert(cached_weights_.end(), weights.begin(), weights.end());
        });
    }

public:
    LocalKriging(const Grid& grid, const Spectral& spectral, const Observations& points, const Options& opt)
        : query_{opt.max_neighbors, std::numeric_limits<double>::infinity(), opt.approximate_search},
          kriging_(opt.kriging) {
        Cholesky::check_size(query_.count);
        for (std::size_t i = 0; i < points.size(); ++i) search_.add({points[i].x, points[i].y}, i, true);
        search_.build();
        if (opt.cache_local_weights) cache_weights(grid, spectral, points);
    }

    void correct(const Grid& grid, const Spectral& spectral, const Observations& points,
                 const Values& residuals, Values& field) const {
        const auto n = query_.count;
        if (!cached_ids_.empty()) {
            std::size_t i = 0;
            for (auto& value : field) {
                double correction = 0.;
                for (std::size_t k = 0; k < n; ++k, ++i)
                    correction += cached_weights_[i] * residuals[cached_ids_[i]];
                value += correction;
            }
            return;
        }
        Values coefficients(n);
        double offset = 0.;
        traverse(grid, spectral, points, [&](auto x, auto y, const Neighborhood& work, bool changed) {
            if (changed) {
                for (std::size_t k = 0; k < n; ++k) coefficients[k] = residuals[work.prepared[k]];
                offset = work.system.solve(coefficients);
            }
            double correction = offset;
            for (std::size_t k = 0; k < n; ++k)
                correction += coefficients[k] * node_covariance(x, y, points[work.prepared[k]], spectral);
            field[y * grid.nx + x] += correction;
        });
    }
};

// ────────────────────────────────────────────────────────────────────────
// 9. Точная привязка. Исправление значений в узлах с учётом границ
// ────────────────────────────────────────────────────────────────────────

// Если точки используют общие узлы, поправка одной может сдвинуть другую.
// Поэтому объединяем связанные точки и решаем их уравнения вместе.
class Projection {
    struct Block {
        std::vector<std::size_t> ids;
        Cholesky matrix;
        std::map<std::size_t, double> fixed;
        std::vector<Constraint> rows;
        std::optional<Eigen::LDLT<Eigen::MatrixXd>> reduced;
    };
    std::vector<Block> blocks_;

public:
    void prepare(const std::vector<Constraint>& points, const std::vector<double>& targets,
                 const std::optional<ScoreTransform>& bounds) {
        auto groups = group_points(points);
        for (auto& item : groups) {
            auto& block = item.second;
            if (block.ids.size() == 1 && points[block.ids.front()].count == 1) continue;
            block.matrix.factor(block.ids.size(), [&](std::size_t i, std::size_t j) {
                return shared_weight(points[block.ids[i]], points[block.ids[j]]);
            });
            if (bounds && block.ids.size() > 1) prepare_bounds(block, points, targets, *bounds);
            blocks_.push_back(std::move(block));
        }
    }

    void apply(const std::vector<Constraint>& points, const std::vector<double>& targets,
               std::vector<double>& field, const ScoreTransform* bounds = nullptr) const {
        std::vector<double> errors;
        for (const auto& block : blocks_) {
            if (bounds) {
                const auto id = block.ids.front();
                if (block.ids.size() == 1) bind_one(points[id], targets[id], *bounds, field);
                else bind_shared(block, *bounds, field);
                continue;
            }
            errors.clear();
            for (auto id : block.ids) errors.push_back(targets[id] - points[id].evaluate(field));
            block.matrix.solve(errors);
            for (std::size_t i = 0; i < block.ids.size(); ++i)
                for (const auto& node : points[block.ids[i]])
                    field[node.index] += node.weight * errors[i];
        }
    }

private:
    // 9.1. Объединение точек по индексам общих узлов.
    static std::size_t root(std::vector<std::size_t>& parent, std::size_t i) {
        while (parent[i] != i) {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        return i;
    }

    static std::map<std::size_t, Block> group_points(const std::vector<Constraint>& points) {
        std::vector<std::size_t> parent(points.size());
        std::iota(parent.begin(), parent.end(), std::size_t{0});
        std::map<std::size_t, std::size_t> owner;
        for (std::size_t i = 0; i < points.size(); ++i) {
            for (const auto& node : points[i]) {
                const auto [it, inserted] = owner.emplace(node.index, i);
                if (!inserted) parent[root(parent, i)] = root(parent, it->second);
            }
        }
        std::map<std::size_t, Block> groups;
        for (std::size_t i = 0; i < points.size(); ++i)
            groups[root(parent, i)].ids.push_back(i);
        return groups;
    }

    static double shared_weight(const Constraint& a, const Constraint& b) {
        double dot = 0.;
        for (const auto& u : a)
            for (const auto& v : b)
                if (u.index == v.index) dot += u.weight * v.weight;
        return dot;
    }

    // 9.2. Для одной точки перераспределяем остаток между узлами, не достигшими границы.
    static double free_weight_square_sum(const Constraint& point, const std::vector<double>& field,
                                  double limit) {
        double norm = 0.;
        for (const auto& node : point)
            if (field[node.index] != limit) norm += node.weight * node.weight;
        return norm;
    }

    static void bind_one(const Constraint& point, double target, const ScoreTransform& bounds,
                         std::vector<double>& field) {
        for (std::size_t pass = 0; pass < point.count; ++pass) {
            const double error = target - point.evaluate(field);
            if (error == 0.) return;
            const double limit = error > 0. ? bounds.upper : bounds.lower;
            const double norm = free_weight_square_sum(point, field, limit);
            if (norm == 0.) return;
            for (const auto& node : point) {
                auto& value = field[node.index];
                if (value != limit)
                    value = std::clamp(value + error * node.weight / norm, bounds.lower, bounds.upper);
            }
        }
    }

    // Точка на границе диапазона фиксирует каждую свою опору.
    // После исключения этих узлов вес оставшегося узла может быть очень мал.
    static void prepare_bounds(Block& block, const std::vector<Constraint>& points,
                               const std::vector<double>& targets, const ScoreTransform& bounds) {
        constexpr auto conflict = "GRFS: Границы несовместимы с контрольными точками";
        auto& fixed = block.fixed;
        for (auto id : block.ids) {
            const double z = targets[id];
            if (points[id].count > 1 && z != bounds.lower && z != bounds.upper) continue;
            for (const auto& node : points[id]) {
                const auto [it, added] = fixed.emplace(node.index, z);
                require(added || it->second == z, conflict);
            }
        }

        // Для каждой точки оставляем только свободные узлы.
        auto& rows = block.rows;
        for (auto id : block.ids) {
            Constraint row{targets[id], 0., 0.};
            for (const auto& node : points[id]) {
                const auto it = fixed.find(node.index);
                if (it == fixed.end()) row.nodes[row.count++] = node;
                else row.target -= node.weight * it->second;
            }
            const double tolerance = 1.e-12 * (1. + std::abs(targets[id]));
            if (!row.count) {
                require(std::abs(row.target) <= tolerance, conflict);
                continue;
            }
            double sum = 0.;
            for (const auto& node : row) sum += node.weight;
            require(row.target >= bounds.lower * sum - tolerance &&
                    row.target <= bounds.upper * sum + tolerance, conflict);
            rows.push_back(row);
        }
        if (rows.empty() || fixed.empty()) return;

        // После исключения узлов отдельные уравнения могут стать зависимыми.
        Eigen::MatrixXd gram = Eigen::MatrixXd::Zero(rows.size(), rows.size());
        for (std::size_t i = 0; i < rows.size(); ++i)
            for (std::size_t j = 0; j <= i; ++j)
                gram(i, j) = shared_weight(rows[i], rows[j]);
        block.reduced.emplace(gram);
        require(block.reduced->info() == Eigen::Success, "GRFS: Не удалось разложить матрицу свободных узлов");
    }

    static void bind_shared(const Block& block, const ScoreTransform& bounds, std::vector<double>& field) {
        for (const auto& [index, value] : block.fixed) field[index] = value;
        const auto& rows = block.rows;
        std::vector<double> errors(rows.size());
        for (int pass = 0; ; ++pass) {
            bool done = true;
            for (std::size_t i = 0; i < rows.size(); ++i) {
                errors[i] = rows[i].target - rows[i].evaluate(field);
                if (std::abs(errors[i]) > 1.e-12 * (1. + std::abs(rows[i].target))) done = false;
            }
            if (done) return;
            if (pass == 10000) throw std::runtime_error("GRFS: Расчёт привязки свободных узлов не сошёлся");
            if (!block.reduced) block.matrix.solve(errors);
            else {
                Eigen::Map<Eigen::VectorXd> x(errors.data(), errors.size());
                x = block.reduced->solve(x).eval();
            }
            for (std::size_t i = 0; i < rows.size(); ++i)
                for (const auto& node : rows[i]) field[node.index] += node.weight * errors[i];
            for (const auto& row : rows)
                for (const auto& node : row)
                    field[node.index] = std::clamp(field[node.index], bounds.lower, bounds.upper);
        }
    }
};

// ────────────────────────────────────────────────────────────────────────
// 10. Глобальный кригинг. Выбор между прямой поправкой и свёрткой
// ────────────────────────────────────────────────────────────────────────

// При небольшом радиусе сферической модели выгоднее обойти только узлы рядом с точкой.
class CompactCorrection {
    std::size_t rx_ = 0, ry_ = 0, width_ = 0;
    std::vector<double> stencil_;

public:
    bool available() const { return !stencil_.empty(); }

    void prepare(const Grid& grid, const Model& model, const Spectral& spectral,
                 const std::vector<Constraint>& points) {
        if (!model.compact() || spectral.clipped()) return;
        rx_ = (std::min)(model.radius_x(), grid.nx - 1);
        ry_ = (std::min)(model.radius_y(), grid.ny - 1);
        if (spectral.nx() - grid.nx < rx_ || spectral.ny() - grid.ny < ry_) return;

        width_ = 2 * rx_ + 1;
        const auto height = 2 * ry_ + 1;
        if (worth_building(height, spectral, points)) fill_stencil(height, spectral);
    }

    void apply(const Grid& grid, const std::vector<Constraint>& points,
               const std::vector<double>& coefficients, std::vector<double>& field) const {
        for (std::size_t i = 0; i < points.size(); ++i)
            for (const auto& node : points[i])
                add_node(grid, node, coefficients[i], field);
    }

private:
    // Сравниваем число обновлений узлов с оценкой работы БПФ на расширенной сетке.
    bool worth_building(std::size_t height, const Spectral& spectral,
                        const std::vector<Constraint>& points) const {
        std::size_t sources = 0;
        for (const auto& point : points)
            sources += point.count;
        const double nodes = static_cast<double>(spectral.nx() * spectral.ny());
        const double area = static_cast<double>(width_) * static_cast<double>(height);
        return area <= nodes && static_cast<double>(sources) * area <= nodes * (1. + std::log2(nodes))
               && width_ <= stencil_.max_size() / height;
    }

    void fill_stencil(std::size_t height, const Spectral& spectral) {
        stencil_.resize(width_ * height);
        for (std::size_t y = 0; y < height; ++y) {
            const auto hy = static_cast<std::ptrdiff_t>(y) - static_cast<std::ptrdiff_t>(ry_);
            for (std::size_t x = 0; x < width_; ++x) {
                const auto hx = static_cast<std::ptrdiff_t>(x) - static_cast<std::ptrdiff_t>(rx_);
                stencil_[y * width_ + x] = spectral.correlation(hx, hy);
            }
        }
    }

    void add_node(const Grid& grid, const SupportNode& node, double coefficient,
                  std::vector<double>& field) const {
        const double weight = coefficient * node.weight;
        const auto x0 = node.x > rx_ ? node.x - rx_ : 0;
        const auto y0 = node.y > ry_ ? node.y - ry_ : 0;
        const auto x1 = (std::min)(node.x + rx_, grid.nx - 1);
        const auto y1 = (std::min)(node.y + ry_, grid.ny - 1);
        for (std::size_t y = y0; y <= y1; ++y) {
            const auto offset = (y + ry_ - node.y) * width_ + (x0 + rx_ - node.x);
            for (std::size_t x = x0; x <= x1; ++x)
                field[y * grid.nx + x] += weight * stencil_[offset + (x - x0)];
        }
    }
};

} // namespace detail

// ────────────────────────────────────────────────────────────────────────
// 11. Оценка статистики наблюдений без запуска моделирования
// ────────────────────────────────────────────────────────────────────────

inline Statistics estimate_statistics(const Grid& grid, const std::vector<Point>& points,
                                      const std::vector<double>& trend = {}, const Options& options = {}) {
    detail::validate_grid(grid, options, trend);
    const auto observations = detail::prepare_points(grid, points, options.max_control_points);
    return detail::statistics(detail::quantities(observations, trend));
}

// ────────────────────────────────────────────────────────────────────────
// 12. Simulator. Подготовка модели и построение одной поверхности
// ────────────────────────────────────────────────────────────────────────

template<class Search = DefaultSearch>
class BasicSimulator {
public:
    // Сетка, спектр и система кригинга сохраняются для следующих вызовов generate.
    BasicSimulator(Grid grid, const Covariance& covariance, const std::vector<Point>& points = {},
                   std::vector<double> trend = {}, Options options = {})
        : grid_(detail::validate_grid(grid, options, trend)), trend_(std::move(trend)),
          points_(detail::prepare_points(grid_, points, options.max_control_points)),
          quantities_(observation_values(options)),
          transform_(make_transform(options)),
          model_(grid_, covariance),
          spectral_(grid_, model_, options),
          scale_(std::sqrt(model_.sill())),
          mean_(choose_mean(options)) {
        prepare_targets();
        if (!points_.empty()) prepare_kriging(options);
        if (!local_ || options.cache_local_weights) spectral_.release_kernel();
    }

    PreparationInfo info() const {
        return {spectral_.nx(), spectral_.ny(), points_.size(), compact_.available()};
    }

    // Основной ход расчёта. Результат идёт по строкам слева направо, снизу вверх.
    std::vector<double> generate(std::uint64_t seed) const {
        auto field = spectral_.sample(seed);
        if (!points_.empty()) condition(field);
        restore_values(field);
        check_result(field);
        return field;
    }

private:
    Grid grid_;
    std::vector<double> trend_;
    std::vector<detail::Constraint> points_;
    std::vector<double> quantities_;  // Наблюдения после вычитания тренда.
    std::optional<detail::ScoreTransform> transform_;
    detail::Model model_;
    detail::Spectral spectral_;
    double scale_, mean_;
    std::vector<double> targets_;     // Те же наблюдения в шкале моделирования.

    detail::KrigingSystem global_;
    std::optional<detail::LocalKriging<Search>> local_;
    detail::CompactCorrection compact_;
    detail::Projection projection_;

    // 12.1. Переводим наблюдения в ту же шкалу, в которой генерируется поле.
    std::vector<double> observation_values(const Options& options) const {
        if (options.distribution == Distribution::gaussian) return {};
        return detail::quantities(points_, trend_);
    }

    std::optional<detail::ScoreTransform> make_transform(const Options& options) const {
        if (options.distribution == Distribution::gaussian) return std::nullopt;
        return std::make_optional<detail::ScoreTransform>(options, quantities_);
    }

    double choose_mean(const Options& options) const {
        const bool estimate = !options.mean || options.kriging == Kriging::ordinary;
        if (!estimate || transform_ || !trend_.empty() || points_.empty())
            return options.mean.value_or(0.);
        return observation_mean();
    }

    // Масштабируем слагаемые, чтобы сумма не переполнилась при больших отметках.
    double observation_mean() const {
        double largest = 0.;
        for (const auto& point : points_)
            largest = (std::max)(largest, std::abs(point.target));
        if (largest == 0.) return 0.;
        double sum = 0.;
        for (const auto& point : points_)
            sum += point.target / largest;
        return (sum / static_cast<double>(points_.size())) * largest;
    }

    double standardized_target(std::size_t i) const {
        if (transform_) return transform_->forward(quantities_[i]);
        const auto& point = points_[i];
        const double base = trend_.empty() ? mean_ : point.evaluate(trend_);
        return (point.target - base) / scale_;
    }

    void prepare_targets() {
        targets_.reserve(points_.size());
        for (std::size_t i = 0; i < points_.size(); ++i) {
            const double value = standardized_target(i);
            if (!std::isfinite(value))
                throw std::overflow_error("GRFS: Переполнение при стандартизации отметки поверхности");
            targets_.push_back(value);
        }
    }

    // 12.2. Привязка случайного поля к контрольным точкам.
    void prepare_kriging(const Options& options) {
        const bool local = options.search_mode == SearchMode::local && options.max_neighbors < points_.size();
        if (local || transform_) projection_.prepare(points_, quantities_, transform_);
        if (local) {
            local_.emplace(grid_, spectral_, points_, options);
            return;
        }
        global_.prepare(points_.size(), [&](std::size_t i, std::size_t j) {
            return detail::point_covariance(points_[i], points_[j], spectral_);
        }, options.kriging);
        compact_.prepare(grid_, model_, spectral_, points_);
    }

    void condition(std::vector<double>& field) const {
        auto residuals = targets_;
        for (std::size_t i = 0; i < points_.size(); ++i)
            residuals[i] -= points_[i].evaluate(field);

        if (local_) {
            local_->correct(grid_, spectral_, points_, residuals, field);
            projection_.apply(points_, targets_, field);
        } else {
            correct_global(field, residuals);
        }
    }

    void correct_global(std::vector<double>& field, std::vector<double>& coefficients) const {
        const double offset = global_.solve(coefficients);
        if (compact_.available()) compact_.apply(grid_, points_, coefficients, field);
        else spectral_.add_correction(field, points_, coefficients);
        if (offset != 0.) {
            for (double& value : field) value += offset;
        }
    }

    // 12.3. Возвращаем значения в исходные единицы и восстанавливаем тренд.
    void restore_values(std::vector<double>& field) const {
        if (!transform_) {
            for (std::size_t i = 0; i < field.size(); ++i)
                field[i] = field[i] * scale_ + (trend_.empty() ? mean_ : trend_[i]);
            return;
        }
        inverse_transform(field);
        restore_observations(field);
        if (!trend_.empty()) {
            for (std::size_t i = 0; i < field.size(); ++i)
                field[i] += trend_[i];
        }
    }

    void inverse_transform(std::vector<double>& field) const {
        for (double& value : field) {
            if (!std::isfinite(value))
                throw std::overflow_error("GRFS: Переполнение при расчёте нормализованного значения");
            value = transform_->inverse(value);
        }
    }

    // После нелинейного преобразования интерполяция между узлами может дать другую отметку.
    void restore_observations(std::vector<double>& field) const {
        for (std::size_t i = 0; i < points_.size(); ++i) {
            if (points_[i].count == 1)
                field[points_[i].nodes[0].index] = quantities_[i];
        }
        projection_.apply(points_, quantities_, field, &*transform_);
    }

    // 12.4. Проверяем каждую отметку и совпадение поверхности с исходными данными.
    void check_result(const std::vector<double>& field) const {
        for (double value : field)
            if (!std::isfinite(value))
                throw std::overflow_error("GRFS: Переполнение при расчёте отметки поверхности");

        const double reference = transform_ ? 1. : (std::max)(1., scale_);
        for (const auto& point : points_)
            check_observation(point, field, reference);
    }

    static void check_observation(const detail::Constraint& point, const std::vector<double>& field,
                                  double reference) {
        double magnitude = (std::max)(std::abs(point.target), reference);
        for (const auto& node : point)
            magnitude = (std::max)(magnitude, std::abs(field[node.index]));
        if (!(std::abs(point.evaluate(field) - point.target) <= 1e-9 * magnitude))
            throw std::runtime_error(
                "GRFS: Отклонение от заданного значения в контрольной точке превышает допустимую погрешность");
    }
};

// Прежний вызов Simulator(...) использует встроенный поиск.
using Simulator = BasicSimulator<>;

} // namespace surface_grfs
#endif // GAUSSIAN_SURFACE_SURFACE_GRFS_H
