#include "stress.h"

#include <gaussian_surface/sgs_compact.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using std::to_string;
using stress::check;
using stress::close;

// Независимый эталон окрестности. Вращаем пары координат по очереди,
// вместо матрицы алгоритма. Для каждого шага перебираем все известные узлы.
struct Metric {
    long double sin_az, cos_az, sin_dip, cos_dip, sin_roll, cos_roll;
    const sgs::Ellipsoid& frame;

    explicit Metric(const sgs::Ellipsoid& ellipsoid) : frame(ellipsoid) {
        const long double rad = std::acos(-1.L) / 180.L;
        sin_az = std::sin(frame.azimuth_deg * rad);
        cos_az = std::cos(frame.azimuth_deg * rad);
        sin_dip = std::sin(frame.dip_deg * rad);
        cos_dip = std::cos(frame.dip_deg * rad);
        sin_roll = std::sin(frame.roll_deg * rad);
        cos_roll = std::cos(frame.roll_deg * rad);
    }

    long double distance2(const sgs::Grid& grid, std::size_t a, std::size_t b) const {
        const auto delta = [](std::size_t i, std::size_t j, double spacing) {
            return (static_cast<long double>(i) - static_cast<long double>(j)) * spacing;
        };
        const auto x = delta(a % grid.nx, b % grid.nx, grid.spacing.x);
        const auto y = delta(a / grid.nx % grid.ny, b / grid.nx % grid.ny, grid.spacing.y);
        const auto z = delta(a / (grid.nx * grid.ny), b / (grid.nx * grid.ny), grid.spacing.z);
        const auto along = sin_az * x + cos_az * y;
        const auto across = -cos_az * x + sin_az * y;
        const auto inclined = sin_dip * along + cos_dip * z;
        const auto u = (cos_dip * along - sin_dip * z) / frame.ranges.x;
        const auto v = (cos_roll * across + sin_roll * inclined) / frame.ranges.y;
        const auto w = (-sin_roll * across + cos_roll * inclined) / frame.ranges.z;
        return u * u + v * v + w * w;
    }
};

// Обычный кригинг белого шума. При k > 0 веса равны 1/k, дисперсия равна
// 1 + 1/k. Эталон не вызывает штатные поиск, ковариацию и решатель.
// Совпадение маршрута и нормальных отклонений требуется только в этой сборке.
void check_path(bool volume, bool rotated, int domains, std::size_t cap, std::uint64_t seed) {
    sgs::SimulationInput input;
    input.grid = {13, 11, volume ? 3u : 1u, {1.e9, -1.e9, 0.}, {1., .5, .5}};
    input.options.seed = seed;
    input.options.mean = .25;
    input.options.kriging = sgs::Kriging::ordinary;
    input.options.max_neighbors = cap;
    input.options.search =
        rotated ? sgs::Ellipsoid{{3.75, 2.1, 1.3}, 37., 11., -23.} : sgs::Ellipsoid{{2., 4., 1.}};
    input.covariance = {1., {}};
    const auto n = input.grid.size();
    std::vector<double> reference(n, std::numeric_limits<double>::quiet_NaN());
    std::vector<std::size_t> path;
    for (std::size_t i = 0; i < n; ++i) {
        const int id = i % 17 == 0 ? -1 : static_cast<int>(i % static_cast<std::size_t>(domains));
        input.regions.push_back(id);
        if (id < 0) {
            continue;
        }
        if (i % 19 == 1) {
            reference[i] = static_cast<double>(i % 23) - 10.;
            input.hard.push_back({i, reference[i]});
        } else {
            path.push_back(i);
        }
    }
    std::vector<double> field;
    sgs::simulate(input, field);
    check(field.size() == n, "Размер поля");
    for (const auto& datum : input.hard) {
        check(field[datum.cell] == datum.value, "Невязка на известных ячейках");
    }

    std::mt19937_64 random(seed);
    std::normal_distribution<double> normal;
    std::shuffle(path.begin(), path.end(), random);
    const Metric metric(input.options.search);
    std::vector<std::pair<long double, std::size_t>> candidates;
    for (auto cell : path) {
        candidates.clear();
        for (std::size_t other = 0; other < n; ++other) {
            if (input.regions[other] != input.regions[cell] || !std::isfinite(reference[other])) {
                continue;
            }
            const auto key = metric.distance2(input.grid, cell, other);
            if (key <= 1.) {
                candidates.emplace_back(key, other);
            }
        }
        std::sort(candidates.begin(), candidates.end());
        const auto k = (std::min)(cap, candidates.size());
        long double mean = input.options.mean;
        double variance = 1.;
        if (k > 0) {
            mean = 0.;
            for (std::size_t i = 0; i < k; ++i) {
                mean += reference[candidates[i].second];
            }
            mean /= static_cast<long double>(k);
            variance += 1. / static_cast<double>(k);
        }
        reference[cell] = static_cast<double>(mean) + std::sqrt(variance) * normal(random);
    }
    for (std::size_t i = 0; i < n; ++i) {
        if (input.regions[i] < 0) {
            check(std::isnan(field[i]), "Заполнена неактивная ячейка");
        } else {
            close(field[i], reference[i], 2.e-12, 2.e-13, "Полный перебор, ячейка " + to_string(i));
        }
    }
}

// Узлы 0 и 2 заданы, единственный неизвестный посередине. Для гауссовского
// ядра c=C(1)/C(0), C(2)/C(0)=c⁴. Выражаем дисперсию через expm1, чтобы
// при c≈1 не вычитать практически равные числа даже в эталонном решении.
sgs::SimulationInput bridge(double range, double scale, bool ordinary, std::uint64_t seed) {
    const double sill = scale * scale;
    sgs::SimulationInput input;
    input.grid = {3, 1, 1};
    input.covariance = {0., {{sgs::Kernel::gaussian, sill, {{range, range, 1.}}}}};
    input.options.kriging = ordinary ? sgs::Kriging::ordinary : sgs::Kriging::simple;
    input.options.seed = seed;
    input.hard = {{0, scale}, {2, 3. * scale}};
    return input;
}

void check_bridge(double range, int exponent, bool ordinary, std::uint64_t seed) {
    const double scale = std::ldexp(1., exponent);
    auto input = bridge(range, scale, ordinary, seed);
    std::vector<double> field;
    const auto draw = [&] {
        sgs::simulate(input, field);
        check(field.at(0) == scale && field.at(2) == 3. * scale, "Нарушены жёсткие данные");
        return field.at(1) / scale;
    };
    const auto noise = [&] {
        std::mt19937_64 random(input.options.seed);
        std::array<int, 1> path{1};
        std::shuffle(path.begin(), path.end(), random);
        return std::normal_distribution<double>{}(random);
    };
    // Есть только одна свободная ячейка. Из двух реализаций y = m + σz восстанавливаем
    // m и σ. Разноимённые z на расстоянии ≥ 1 исключают деление на малую разность
    // и позволяют получить m интерполяцией между двумя наблюдениями.
    const double y1 = draw();
    const double z1 = noise();
    double z2 = z1;
    for (int attempt = 0; attempt < 128; ++attempt) {
        ++input.options.seed;
        z2 = noise();
        if (z1 * z2 <= 0. && std::abs(z2 - z1) >= 1.) {
            break;
        }
    }
    check(z1 * z2 <= 0. && std::abs(z2 - z1) >= 1., "Не удалось подобрать два отклонения");
    const double y2 = draw();
    const double sigma = (y2 - y1) / (z2 - z1);
    check(sigma >= 0., "Отрицательный коэффициент при шуме");
    const double measured = std::fma(-sigma, z1, y1);
    const double alpha = -std::log(20.) / range / range;
    const double c = std::exp(alpha);
    const double c4 = std::exp(4. * alpha);
    const double mean = ordinary ? 2. : 4. * c / (1. + c4);
    const double d = std::expm1(alpha);
    const double variance =
        ordinary ? d * d * (3. + 2. * d + .5 * d * d) : std::pow(std::expm1(2. * alpha), 2) / (1. + c4);
    const double observed = sigma * sigma;
    close(observed, variance, 64. * std::numeric_limits<double>::epsilon(), 2.e-13,
          "Относительная дисперсия");
    // Критерий точности результата един для всех дальностей. При плохой
    // обусловленности это проверка потери точности, а не предел ошибки факторизации.
    close(measured, mean, 2.e-13, 2.e-13, "Условное среднее");
}

// Вторая карта полностью определяет активные ячейки при |rho| = 1.
// Шаг между значениями может быть всего один ULP на фоне огромного сдвига.
void check_secondary(int exponent, double rho, bool estimate) {
    const auto start = std::ldexp(1., exponent);
    const auto step = std::ldexp(1., exponent - 52);
    sgs::SimulationInput input;
    input.grid = {6, 1, 1};
    input.options.mean = -3.;
    input.options.colocated_cokriging = true;
    input.options.correlation_coefficient = rho;
    input.options.estimate_correlation = estimate;
    input.covariance = {4., {}};
    input.regions = {0, 0, -1, 1, 1, 1};
    input.secondary = {start,
                       start + step,
                       std::numeric_limits<double>::quiet_NaN(),
                       start + 2. * step,
                       start + 3. * step,
                       start + 4. * step};
    if (estimate) {
        input.hard = {{0, -rho}, {5, rho}};
    }
    std::vector<double> field, repeat;
    sgs::simulate(input, field);
    ++input.options.seed;
    sgs::simulate(input, repeat);
    check(std::isnan(field[2]), "Маска дополнительной карты");
    const std::array<std::size_t, 5> cells{0, 1, 3, 4, 5};
    for (std::size_t i = 0; i < cells.size(); ++i) {
        check(repeat.at(cells[i]) == field.at(cells[i]), "Детерминированная карта зависит от seed");
        if (estimate && (i == 0 || i == 4)) {
            continue;
        }
        const double expected = -3. + 2. * rho * (static_cast<double>(i) - 2.) / std::sqrt(2.);
        close(field[cells[i]], expected, 2.e-13, 2.e-13, "Совместный кригинг");
    }
}

// Контрольные точки переставляем и умножаем веса на общую степень двойки.
// Проверяем граничные ячейки, нулевой вес и сохранение малой суммы после компенсации.
void check_surface(int exponent, std::uint64_t seed) {
    sgs::SurfaceCellsInput input;
    input.grid = {4, 3, -2., 2., -3., 3.};
    input.base.assign(12, 0.);
    input.options.seed = seed;
    const auto w = std::ldexp(1., exponent);
    input.points = {{-2., -3., -1.e27, w},   {-1.6, -2.5, 3., w}, {-1.25, -2., 1.e27, w}, {-1., -1., -7., w},
                    {-.25, .25, 5., 3. * w}, {2., 3., 4., w},     {2., 3., -999., 0.}};
    std::vector<double> field, permuted;
    sgs::simulate_surface_cells(input, field);
    close(field.at(0), 1., 1.e-14, 1.e-14, "Взвешенное среднее после компенсации");
    close(field.at(5), 2., 1.e-14, 1.e-14, "Граница двух ячеек");
    check(field.at(11) == 4., "Потерян внешний максимум");
    std::mt19937_64 random(seed);
    std::shuffle(input.points.begin(), input.points.end(), random);
    sgs::simulate_surface_cells(input, permuted);
    check(field == permuted, "Перестановка наблюдений изменила поле");
}

// Изотропная модель сохраняет ковариацию при повороте. Нормируем лаг до
// поворота, чтобы эталон оставался конечным на границах диапазона double.
void check_rotation(double scale) {
    const sgs::Covariance model{0., {{sgs::Kernel::gaussian, 1., {{scale, scale, scale}, 45.}}}};
    const double x = scale * .875;
    const double normalized = x / scale;
    const double expected = std::exp(-std::log(20.) * 2. * normalized * normalized);
    close(model.value({x, x, 0.}), expected, 1.e-15, 2.e-13, "Изотропия при повороте на 45 градусов");
}
// Азимут 90° точно совмещает большую полуось с X. Даже у сильно вытянутого
// эллипсоида на практической дальности должно сохраняться 5 % корреляции.
void check_axis(int exponent) {
    const double range = std::ldexp(1., exponent);
    const sgs::Covariance model{0., {{sgs::Kernel::gaussian, 1., {{range, 1., 1.}, 90.}}}};
    close(model.value({range, 0., 0.}), .05, 2.e-15, 2.e-13, "Большая полуось вдоль X");
}

// Замена единиц координат и свойства на точные степени двойки сохраняет
// относительный радиус, путь, набор соседей и нормированную реализацию.
void check_units(int exponent, std::uint64_t seed) {
    const auto run = [seed](int power) {
        const double axis = std::ldexp(1., power);
        const double property = std::ldexp(1., power / 2);
        const double variance = property * property;
        sgs::SimulationInput input;
        input.grid = {9, 7, 3, {}, {axis, .5 * axis, .25 * axis}};
        input.options.seed = seed;
        input.options.search = {{5. * axis, 2. * axis, .8 * axis}, 32., -8., 12.};
        input.covariance = {
            .2 * variance,
            {{sgs::Kernel::spherical, .3 * variance, {{6. * axis, 2. * axis, axis}, 67.}},
             {sgs::Kernel::exponential, .5 * variance, {{3. * axis, axis, axis}, -17., 14., 31.}}}};
        input.hard = {{0, -property}, {17, property}, {88, 2. * property}};
        std::vector<double> values;
        sgs::simulate(input, values);
        for (auto& value : values) {
            value /= property;
        }
        return values;
    };
    const auto original = run(0);
    const auto scaled = run(exponent);
    check(original.size() == scaled.size(), "Размер реализации после смены единиц");
    for (std::size_t i = 0; i < original.size(); ++i) {
        close(scaled[i], original[i], 2.e-13, 2.e-13, "Смена единиц, ячейка " + to_string(i));
    }
}

} // namespace

void test_sgs(stress::Suite& suite) {
    for (bool volume : {false, true}) {
        for (bool rotated : {false, true}) {
            for (int domains : {1, 3, 11}) {
                for (std::size_t k : {1u, 7u, 16u}) {
                    for (std::uint64_t seed = 0; seed < (suite.extended() ? 16u : 2u); ++seed) {
                        suite.run(std::string("sgs/search/") + (volume ? "3d" : "2d") +
                                      (rotated ? "/rotated" : "/axis") + "/domains=" + to_string(domains) +
                                      "/k=" + to_string(k) + "/seed=" + to_string(seed),
                                  [&] { check_path(volume, rotated, domains, k, seed); });
                    }
                }
            }
        }
    }
    for (bool ordinary : {false, true}) {
        for (int exponent : {-450, -40, 0, 40, 450}) {
            for (int power : {-3, 0, 1, 2}) {
                for (std::uint64_t seed = 0; seed < (suite.extended() ? 32u : 2u); ++seed) {
                    suite.run(std::string("sgs/bridge/") + (ordinary ? "OK" : "SK") + "/scale=2^" +
                                  to_string(exponent) + "/range=1e" + to_string(power) +
                                  "/seed=" + to_string(seed),
                              [&] { check_bridge(std::pow(10., power), exponent, ordinary, seed); });
                }
            }
        }
    }
    for (int exponent : {-900, -40, 0, 40, 900}) {
        for (double rho : {-1., 1.}) {
            for (bool estimate : {false, true}) {
                suite.run("sgs/secondary/scale=2^" + to_string(exponent) + "/rho=" + to_string(rho) +
                              (estimate ? "/fit" : "/manual"),
                          [&] { check_secondary(exponent, rho, estimate); });
            }
        }
        for (std::uint64_t seed = 0; seed < (suite.extended() ? 32u : 2u); ++seed) {
            suite.run("sgs/surface/weight=2^" + to_string(exponent) + "/seed=" + to_string(seed),
                      [&] { check_surface(exponent, seed); });
        }
        suite.run("sgs/rotation/scale=2^" + to_string(exponent),
                  [&] { check_rotation(std::ldexp(1., exponent)); });
    }
    for (int exponent : {-900, -300, 300, 900}) {
        for (std::uint64_t seed = 0; seed < (suite.extended() ? 64u : 2u); ++seed) {
            suite.run("sgs/units/scale=2^" + to_string(exponent) + "/seed=" + to_string(seed),
                      [&] { check_units(exponent, seed); });
        }
    }
    for (bool ordinary : {false, true}) {
        const std::string kind = ordinary ? "OK" : "SK";
        suite.run("sgs/singular/" + kind, [&] {
            const auto singular = bridge(1.e20, 1., ordinary, 0);
            std::vector<double> field;
            stress::rejects<std::runtime_error>([&] { sgs::simulate(singular, field); });
        });
        if (suite.extended()) {
            // Для одного неизвестного узла матрица от seed не зависит.
            for (int power : {3, 4, 5, 6, 7, 8}) {
                suite.run("sgs/ill_conditioned/" + kind + "/range=1e" + to_string(power) + "/seed=0",
                          [&] { check_bridge(std::pow(10., power), 0, ordinary, 0); });
            }
        }
    }
    if (suite.extended()) {
        for (int exponent : {10, 25, 40, 52}) {
            suite.run("sgs/axis/ratio=2^" + to_string(exponent), [&] { check_axis(exponent); });
        }
        suite.run("sgs/rotation/scale=max", [] { check_rotation((std::numeric_limits<double>::max)()); });
    }
}
