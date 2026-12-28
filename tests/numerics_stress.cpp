#include "stress.h"

#include <gaussian_surface/surface_statistics.h>
#include <neighbor_search.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace marginal = gaussian_surface::marginal;
using Normal = marginal::StandardNormal;
using Transform = marginal::ScoreTransform;
using stress::check;
using stress::close;

constexpr double maximum = (std::numeric_limits<double>::max)();
constexpr double smallest = std::numeric_limits<double>::denorm_min();
constexpr double infinity = std::numeric_limits<double>::infinity();
constexpr double not_a_number = std::numeric_limits<double>::quiet_NaN();

struct Options {
    marginal::Distribution distribution = marginal::Distribution::normal;
    double mean = 0.;
    double standard_deviation = 1.;
    bool estimate_normal = false;
    std::optional<double> minimum;
    std::optional<double> maximum;
    bool minimum_relative = false;
    bool maximum_relative = false;
};

// Эталон на целых числах. Даже N² max|x_i y_i| здесь меньше 2³¹.
// Масштабы осей различны. Сдвиг на 2⁵⁰ сохраняет все целые отклонения.
void sample_moments(unsigned seed, int exponent, double origin) {
    std::mt19937 rng(seed);
    constexpr std::int64_t n = 257;
    std::int64_t sx = 0, sy = 0, xx = 0, yy = 0, xy = 0;
    std::vector<double> x, y;
    for (std::int64_t i = 0; i < n; ++i) {
        const auto a = static_cast<std::int64_t>(rng() % 255) - 127;
        const auto b = static_cast<std::int64_t>(rng() % 255) - 127;
        sx += a;
        sy += b;
        xx += a * a;
        yy += b * b;
        xy += a * b;
        x.push_back(std::ldexp(origin + static_cast<double>(a), exponent));
        y.push_back(std::ldexp(static_cast<double>(b) - origin, -exponent / 2));
    }
    const double vx = static_cast<double>(n * xx - sx * sx);
    const double vy = static_cast<double>(n * yy - sy * sy);
    const double mean = static_cast<double>(sx) / n;
    const double sigma = std::sqrt(vx) / n;
    const double rho = static_cast<double>(n * xy - sx * sy) / std::sqrt(vx * vy);
    const auto stats = marginal::statistics(x);
    // Вблизи 2⁵⁰ шаг double равен 1/4. На субнормальных числах допускаем один квант.
    const double mean_step = origin == 0. ? smallest : std::ldexp(0.25, exponent);
    close(stats.mean, std::ldexp(origin + mean, exponent), mean_step, origin == 0. ? 2.e-15 : 0., "Среднее");
    close(stats.standard_deviation, std::ldexp(sigma, exponent), smallest, 3.e-15, "Разброс");
    close(marginal::correlation(x, y), rho, 2.e-14, 0., "Корреляция");
    std::reverse(x.begin(), x.end());
    std::reverse(y.begin(), y.end());
    close(marginal::correlation(x, y), rho, 2.e-14, 0., "Корреляция после перестановки");
}

// Интегрируем ограниченную плотность на [0,1] по Симпсону. Нормирующий
// множитель вынесен из интеграла, поэтому плотность не исчезает в хвосте.
template <class Function> double integral(Function density) {
    constexpr int steps = 256;
    double sum = density(0.) + density(1.);
    for (int i = 1; i < steps; ++i) {
        sum += (i % 2 == 0 ? 2. : 4.) * density(static_cast<double>(i) / steps);
    }
    return sum / (3. * steps);
}

void interval_mass(double a, double b) {
    const double width = b - a;
    const double area = integral([&](double u) {
        const double t = u * width;
        return std::exp(-t * (a + t / 2.));
    });
    const double expected =
        std::log(width) + std::log(area) - a * a / 2. - std::log(2. * std::acos(-1.)) / 2.;
    // Для |a|·width ≤ 1 ошибка квадратуры логарифма меньше 1e-10.
    close(Normal::log_probability(a, b), expected, 2.e-9, 3.e-13, "Логарифм массы");
    close(Normal::log_probability(-b, -a), expected, 2.e-9, 3.e-13, "Симметрия массы");
}

void tail_quantile(double log_p) {
    const double x = -Normal::log_quantile(log_p);
    check(std::isfinite(x) && x > 0., "Ожидался конечный левый квантиль");
    // Независимая дробь Лапласа для отношения Миллса Φ(−x)/φ(x).
    // При x ≥ 8 достаточно 32 звеньев, формула не требует exp(log_p).
    double term = 0.;
    for (int i = 32; i >= 1; --i) {
        term = i / (x + term);
    }
    const double reference = -0.5 * x * x - std::log(2. * std::acos(-1.)) / 2. - std::log(x + term);
    close(reference, log_p, 2.e-12, 3.e-14, "Квантиль в хвосте");
}

// N(m, m), где m — дисперсия и среднее. На [−1, 1] после исключения
// общей константы плотность равна exp(x − x²/(2m)), даже при m = 10¹⁶.
void truncated_median(double m) {
    Options opt;
    opt.mean = m;
    opt.standard_deviation = std::sqrt(m);
    opt.minimum = -1.;
    opt.maximum = 1.;
    const Transform t(opt, {});
    const auto mass = [m](double hi) {
        return (hi + 1.) * integral([=](double u) {
                   const double x = (hi + 1.) * u - 1.;
                   return std::exp(x - x * x / (2. * m));
               });
    };
    const double median = t.inverse(0.);
    check(median >= -1. && median <= 1., "Медиана вне заданных границ");
    close(mass(median) / mass(1.), 0.5, 5.e-8, 0., "Доля массы слева от медианы");
}

// Эталон полного перебора использует целые координаты до двоичного
// масштабирования. Сравнение расстояний точно и при переполнении их квадратов.
template <std::size_t D> void nearest(unsigned seed, int exponent, bool approximate, bool refined) {
    std::mt19937 rng(seed);
    neighbor_search::KdTree<D> tree;
    using Point = neighbor_search::Position<D>;
    constexpr std::size_t size = 257;
    constexpr double radius = 15000.;
    constexpr std::size_t count = 13;
    std::vector<double> squared(size);
    neighbor_search::Candidates reference;
    std::vector<Point> positions(size);
    for (std::size_t i = 0; i < size; ++i) {
        Point& point = positions[i];
        for (auto& coordinate : point) {
            const double value = static_cast<double>(rng() % 65535) - 32767.;
            squared[i] += value * value;
            coordinate = std::ldexp(value, exponent);
        }
        if (refined) {
            point[0] += 0.25;
        }
        tree.add(point, i, i % 5 != 0);
        if ((i % 5 != 0 || i % 15 == 0) && squared[i] <= radius * radius) {
            reference.emplace_back(squared[i], i);
        }
    }
    tree.build();
    for (std::size_t i = 0; i < size; i += 15) {
        tree.activate(positions[i], i);
    }
    std::sort(reference.begin(), reference.end());
    reference.resize((std::min)(count, reference.size()));
    neighbor_search::Candidates scratch;
    std::vector<std::size_t> ids;
    if (refined) {
        tree.nearest_refined(
            Point{}, count, radius, 0.25, [&](std::size_t i) { return squared.at(i); }, scratch);
        for (const auto& candidate : scratch) {
            ids.push_back(candidate.second);
        }
    } else {
        tree.nearest_indices(Point{}, {count, std::ldexp(radius, exponent), approximate}, scratch, ids);
    }
    check(ids.size() == reference.size(), "Неверное число соседей");
    std::sort(ids.begin(), ids.end());
    check(std::adjacent_find(ids.begin(), ids.end()) == ids.end(), "Повтор индекса соседа");
    for (const auto id : ids) {
        check((id % 5 != 0 || id % 15 == 0) && squared.at(id) <= radius * radius,
              "Сосед неактивен или вышел за радиус");
        if (approximate) {
            check(squared[id] <= 1.21 * reference.back().first, "Превышен допуск приближённого поиска");
        } else {
            check(std::binary_search(reference.begin(), reference.end(),
                                     neighbor_search::Candidate{squared[id], id}),
                  "Состав соседей");
        }
    }
}

void extreme_cases(stress::Suite& suite) {
    suite.run("empirical/roundtrip/scale=1e20", [] {
        Options opt;
        opt.distribution = marginal::Distribution::empirical;
        const Transform t(opt, {-1.e20, 1., 2., 3., 4., 5., 6., 7., 8., 9.});
        // В точке таблицы ошибка интерполяции должна оставаться малой
        // относительно шага между соседними наблюдениями 1 и 2.
        close(t.inverse(t.forward(1.)), 1., 1.e-8, 0., "Обратное преобразование ранга");
    });
    suite.run("empirical/relative-bound/percent=denorm_min", [] {
        Options opt;
        opt.distribution = marginal::Distribution::empirical;
        opt.minimum = smallest;
        opt.minimum_relative = true;
        const Transform t(opt, {0., maximum});
        close(t.lower, -(maximum * smallest) / 100., 0., 1.e-14, "Нижняя граница");
    });
    suite.run("kd/2d/overflow-distance", [] {
        neighbor_search::KdTree<2> tree;
        tree.add({maximum, maximum}, 0);
        tree.add({0.875 * maximum, 0.875 * maximum}, 1);
        tree.build();
        neighbor_search::Candidates scratch;
        std::vector<std::size_t> ids;
        tree.nearest_indices({0., 0.}, {1}, scratch, ids);
        // Обе длины больше DBL_MAX, но после сокращения на общий масштаб
        // вторая точка заведомо ближе. Нужен только индекс, не сама длина.
        check(ids == std::vector<std::size_t>{1}, "Ожидался ближайший индекс 1");
    });
    for (int exponent : {12, 14, 16}) {
        suite.run("normal/truncated/mean=1e" + std::to_string(exponent),
                  [&] { truncated_median(std::pow(10., exponent)); });
    }
}

} // namespace

void test_numerics(stress::Suite& suite) {
    const unsigned repetitions = suite.extended() ? 128U : 4U;
    for (unsigned seed = 0; seed < repetitions; ++seed) {
        const auto suffix = "/seed=" + std::to_string(seed);
        for (int exponent : {-1060, -900, -450, 0, 450, 900, 970}) {
            const auto label = "/exp=" + std::to_string(exponent) + suffix;
            suite.run("stats/raw" + label, [&] { sample_moments(seed, exponent, 0.); });
            suite.run("stats/shift" + label, [&] { sample_moments(seed, exponent, 0x1p50); });
        }
        for (int exponent : {-900, 0, 900}) {
            const auto label = "/exp=" + std::to_string(exponent) + suffix;
            suite.run("kd/2d" + label, [&] { nearest<2>(seed, exponent, false, false); });
            suite.run("kd/3d" + label, [&] { nearest<3>(seed, exponent, false, false); });
            suite.run("kd/approximate" + label, [&] { nearest<3>(seed, exponent, true, false); });
        }
        suite.run("kd/refined" + suffix, [&] { nearest<3>(seed, 0, false, true); });
    }
    for (int a : {0, 1, 8, 35, 40, 100, 10000}) {
        for (int power : {0, -8, -20, -32, -40}) {
            const double b = a + std::ldexp(1. / (a + 1.), power);
            if (b > a) {
                suite.run("normal/interval/a=" + std::to_string(a) + "/exp=" + std::to_string(power),
                          [&] { interval_mass(a, b); });
            }
        }
    }
    for (int power : {6, 8, 10, 12, 16, 24, 32, 64, 128, 512, 1023}) {
        suite.run("normal/quantile/log_p=-2^" + std::to_string(power),
                  [&] { tail_quantile(-std::ldexp(1., power)); });
    }
    for (int power : {0, 2, 4, 6, 8}) {
        suite.run("normal/truncated/mean=1e" + std::to_string(power),
                  [&] { truncated_median(std::pow(10., power)); });
    }
    suite.run("empirical/tied-ranks", [] {
        Options opt;
        opt.distribution = marginal::Distribution::empirical;
        const Transform t(opt, {9., -2., 9., 4., -2., 3., 9.});
        // Ранг группы равен середине интервала занятых ею вероятностей.
        const std::pair<double, double> ranks[] = {
            {-2., 1. / 7.}, {3., 2.5 / 7.}, {4., 3.5 / 7.}, {9., 5.5 / 7.}};
        for (const auto& [value, rank] : ranks) {
            const double score = t.forward(value);
            close(std::erfc(-score / std::sqrt(2.)) / 2., rank, 1.e-14, 0., "Взвешенный ранг");
            close(t.inverse(score), value, 2.e-14, 0., "Обратное преобразование ранга");
        }
    });
    suite.run("stats/nonfinite", [] {
        stress::rejects<std::invalid_argument>([] { (void)marginal::statistics({0., infinity}); });
    });
    suite.run("normal/nan-score", [] {
        stress::rejects<std::invalid_argument>([] { (void)Transform(Options{}, {}).inverse(not_a_number); });
    });
    suite.run("normal/empty-interval", [] {
        Options opt;
        opt.minimum = 1.;
        opt.maximum = 1.;
        stress::rejects<std::invalid_argument>([&] { (void)Transform(opt, {}); });
    });
    if (suite.extended()) {
        extreme_cases(suite);
    }
}
