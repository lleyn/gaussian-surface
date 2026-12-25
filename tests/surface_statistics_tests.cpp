#include "gaussian_surface/surface_statistics.h"

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {

using gaussian_surface::marginal::StandardNormal;
constexpr double infinity = std::numeric_limits<double>::infinity();

void close(double actual, double expected, double tolerance, const char* message) {
    if (actual == expected || std::abs(actual - expected) <= tolerance) return;
    std::cerr.precision(17);
    std::cerr << "Ожидалось " << expected << ", получено " << actual << '\n';
    throw std::runtime_error(message);
}

void check_quantiles() {
    close(StandardNormal::cdf(0.), 0.5, 0., "Вероятность слева от центра");
    close(StandardNormal::quantile(0.5), 0., 0., "Медиана");
    close(StandardNormal::quantile(0.), -infinity, 0., "Нулевая вероятность");
    close(StandardNormal::quantile(1.), infinity, 0., "Единичная вероятность");
    close(StandardNormal::quantile(0.975), 1.959963984540054, 2.e-15, "Верхний квантиль");

    // Проверяем обе стороны переходов между тремя приближениями Cephes.
    for (double boundary : {-2., -32.}) {
        for (double shift : {-1.e-8, 0., 1.e-8}) {
            const double p = std::exp(boundary + shift);
            const double z = StandardNormal::quantile(p);
            close(StandardNormal::cdf(z) / p, 1., 5.e-14, "Обратимость квантили");
        }
    }
}

void check_logarithms() {
    // Эталонные значения получены из erfc с точностью 70 десятичных знаков.
    close(StandardNormal::logCdf(-35.), -616.9751012619225, 5.e-13, "Граница ряда");
    close(StandardNormal::logCdf(-40.), -804.6084420137538, 5.e-13, "Дальний левый хвост");
    close(StandardNormal::logCdf(9.), -1.1285884059538406e-19, 5.e-33, "Дальний правый хвост");
    close(StandardNormal::logQuantile(-1.e-20), 9.262340089798408, 2.e-14, "Вероятность почти 1");
    close(StandardNormal::logQuantile(-680.), -36.75530003085640, 2.e-14, "Граница итераций");
    close(StandardNormal::logQuantile(-1000.), -44.61574773196940, 2.e-14, "Вероятность почти 0");
    close(StandardNormal::logQuantile(-infinity), -infinity, 0., "Логарифм нулевой вероятности");
    close(StandardNormal::logQuantile(0.), infinity, 0., "Логарифм единичной вероятности");

    for (double log_p : {-10000., -681., -679., -32., -2., -1., -0.1}) {
        const double z = StandardNormal::logQuantile(log_p);
        close(StandardNormal::logCdf(z) / log_p, 1., 1.e-14, "Обратимость в логарифмах");
    }
}

void check_intervals() {
    close(StandardNormal::logProbability(0., 0.), -infinity, 0., "Интервал нулевой длины");
    close(StandardNormal::probability(-infinity, infinity), 1., 0., "Вся числовая ось");
    close(StandardNormal::probability(-1., 1.), 0.6826894921370859, 3.e-16, "Центральный интервал");
    const double right = StandardNormal::logProbability(40., 41.);
    close(right, -804.6084420137538, 5.e-13, "Интервал за пределами точности обычной вероятности");
    close(StandardNormal::logProbability(-41., -40.), right, 0., "Симметрия интервалов");
}

} // namespace

int main() {
    try {
        check_quantiles();
        check_logarithms();
        check_intervals();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
