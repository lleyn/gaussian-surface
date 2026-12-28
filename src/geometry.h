#pragma once

#include <gaussian_surface/surface_statistics.h>

#include <string>
#include <utility>

// Общая геометрия SGS и GRFS. При большом смещении шаг и координаты
// центров должны быть различимы даже в конце оси с наибольшим модулем.
namespace gaussian_surface::detail {

inline void validate_axis(std::size_t count, double first, double step, const char* algorithm) {
    if (!count || !std::isfinite(first) || !(std::isfinite(step) && step > 0.)) {
        throw std::invalid_argument(std::string(algorithm) + ": Неверны размер, начало или шаг оси");
    }
    const double extent = static_cast<double>(count - 1) * step;
    const double last = std::fma(static_cast<double>(count - 1), step, first);
    if (!std::isfinite(extent) || !std::isfinite(last)) {
        throw std::invalid_argument(std::string(algorithm) + ": Переполнение при расчёте границ сетки");
    }
    if (count == 1) {
        return;
    }
    const double magnitude = (std::max)(std::abs(first), std::abs(last));
    const double resolution = magnitude - std::nextafter(magnitude, 0.);
    if (!(last > first) || step < resolution ||
        static_cast<double>(count - 1) >= precision::half_step_limit) {
        throw std::invalid_argument(std::string(algorithm) + ": При заданном шаге неразличимы соседние узлы");
    }
    if (step == resolution && count >= 3) {
        // При смене двоичного порядка округление к чётному может склеить каждую вторую пару узлов.
        const double previous = std::fma(static_cast<double>(count - 2), step, first);
        const double before = std::fma(static_cast<double>(count - 3), step, first);
        if (!(before < previous && previous < last)) {
            throw std::invalid_argument(std::string(algorithm) + ": При округлении совпадают соседние узлы");
        }
    }
}

// Сначала выделяем четверти оборота в градусах. Так на осях нет
// остатка cos(π/2), который усиливается отношением полуосей.
inline std::pair<double, double> sincos_degrees(double degrees) noexcept {
    int quadrant = 0;
    const double radians = std::remquo(degrees, 90., &quadrant) * constants::radians_per_degree;
    const double s = std::sin(radians);
    const double c = std::cos(radians);
    switch (static_cast<unsigned>(quadrant) % 4) {
        case 1:
            return {c, -s};
        case 2:
            return {-s, -c};
        case 3:
            return {-c, s};
        default:
            return {s, c};
    }
}

// Только для экстремальных лагов. Масштабируем отдельную проекцию,
// чтобы на другой оси сохранить субнормальные смещения и дальности.
inline double normalized_sum(double range, double x, double y, double z = 0.) noexcept {
    if ((std::max)({std::abs(x), std::abs(y), std::abs(z)}) > (std::numeric_limits<double>::max)() / 4.) {
        return ((x * .25 + y * .25 + z * .25) / range) * 4.;
    }
    return (x + y + z) / range;
}

// Обе модели задают дальность и ориентацию при нормировании лага.
// Разные типы перечислений остаются частью существующего API.
template <class Kernel> inline double structured_correlation(Kernel kernel, double r2) {
    if (kernel == Kernel::exponential) {
        return std::exp(-constants::range_factor * std::sqrt(r2));
    }
    if (kernel == Kernel::gaussian) {
        return std::exp(-constants::range_factor * r2);
    }
    if (kernel != Kernel::spherical) {
        throw std::logic_error("Ковариация: неизвестное ядро");
    }
    if (r2 >= 1.) {
        return 0.;
    }
    const double r = std::sqrt(r2);
    return (1. - r) * (1. - r) * (1. + 0.5 * r);
}

} // namespace gaussian_surface::detail
