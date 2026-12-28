#include "stress.h"

#include <gaussian_surface/grfs_compact.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace grfs = surface_grfs;
using stress::check;
using stress::close;
using Field = std::vector<double>;
constexpr double eps = std::numeric_limits<double>::epsilon();

std::string distribution_name(grfs::Distribution distribution) {
    switch (distribution) {
        case grfs::Distribution::gaussian:
            return "gaussian";
        case grfs::Distribution::normal:
            return "normal";
        case grfs::Distribution::empirical:
            return "empirical";
    }
    throw std::logic_error("Неизвестный тип распределения GRFS");
}

// Для сетки с единичным шагом и началом (0,0). Проверяем в независимом
// порядке операций, без доступа к опорам или коэффициентам симулятора.
double interpolate(const Field& field, std::size_t nx, double x, double y) {
    const auto i = static_cast<std::size_t>(x);
    const auto j = static_cast<std::size_t>(y);
    const double dx = x - static_cast<double>(i);
    const double dy = y - static_cast<double>(j);
    const auto row = [&](std::size_t index) {
        const double left = field.at(index);
        return dx == 0. ? left : std::fma(dx, field.at(index + 1) - left, left);
    };
    const double lower = row(j * nx + i);
    return dy == 0. ? lower : std::fma(dy, row((j + 1) * nx + i) - lower, lower);
}

// Нормировка задаёт [lo, lo+2]. Первая точка ровно на минимуме и
// расположена между узлами, поэтому оба значения обязаны быть lo.
// Вторая задаёт (1-t) lo + t (lo+2), откуда третий узел обязан быть lo+2.
// Данные и тренд двоично точны. Решение единственно при любом seed.
void bounded_projection(grfs::Distribution distribution, double t, double lo, int exponent, bool with_trend,
                        std::uint64_t seed) {
    const double scale = std::ldexp(1., exponent);
    grfs::Options options;
    options.distribution = distribution;
    options.minimum = scale * lo;
    options.maximum = scale * (lo + 2.);
    if (distribution == grfs::Distribution::normal) {
        options.mean = scale * (lo + 1.);
        options.standard_deviation = scale;
    }
    const auto base = [&](double x) { return with_trend ? scale * (1024. + x) : 0.; };
    Field trend;
    if (with_trend) {
        trend = {base(0.), base(1.), base(2.)};
    }
    const std::vector<grfs::Point> points{{t, 0., base(t) + scale * lo},
                                          {1. + t, 0., base(1. + t) + scale * (lo + 2. * t)}};
    // Различаем отказ начальной проверки допустимости и срыв проекции
    // конкретной реализации. Оба исхода ошибочны на этих входных данных.
    const char* stage = "Подготовка";
    Field field;
    try {
        const grfs::Simulator simulator({3, 1}, {}, points, trend, options);
        stage = "Генерация";
        field = simulator.generate(seed);
    } catch (const std::exception& e) {
        throw std::runtime_error(std::string(stage) + ". " + e.what());
    }
    check(field.size() == 3, "Размер связанного блока");
    for (std::size_t i = 0; i < field.size(); ++i) {
        const double residual = (field[i] - base(static_cast<double>(i))) / scale;
        close(residual, i == 2 ? lo + 2. : lo, 4096. * eps, 0., "Опорный узел " + std::to_string(i));
    }
    for (const auto& p : points) {
        close(interpolate(field, 3, p.x, p.y), p.value, 4096. * eps * scale, 0., "Контрольная точка");
    }
}

void check_bounds(stress::Suite& suite) {
    for (auto distribution : {grfs::Distribution::normal, grfs::Distribution::empirical}) {
        for (bool trend : {false, true}) {
            const auto group =
                "grfs/bounds/" + distribution_name(distribution) + (trend ? "/trend" : "/flat");
            for (double t : {.125, .5, .875}) {
                const auto label = group + "/t=" + std::to_string(t);
                for (int exponent : {0, 60, -60, 400, -400}) {
                    if (exponent != 0 && !suite.extended()) {
                        continue;
                    }
                    suite.run(label + "/lo=1/exp=" + std::to_string(exponent) + "/seed=1",
                              [&] { bounded_projection(distribution, t, 1., exponent, trend, 1); });
                }
                if (!suite.extended()) {
                    continue;
                }
                // При нулевой цели проверяем зависимость исхода от случайного поля.
                const std::uint64_t draws = t == .5 ? 32 : 1;
                for (std::uint64_t seed = 1; seed <= draws; ++seed) {
                    suite.run(label + "/lo=0/exp=0/seed=" + std::to_string(seed),
                              [&] { bounded_projection(distribution, t, 0., 0, trend, seed); });
                }
            }
        }
    }

    // Два средних значения 0 и 1 на соседних отрезках требуют от общего узла
    // одновременно минимума и максимума. Такой набор действительно несовместим.
    suite.run("grfs/bounds/incompatible", [] {
        grfs::Options options;
        options.distribution = grfs::Distribution::normal;
        options.minimum = 0.;
        options.maximum = 1.;
        stress::rejects<std::invalid_argument>(
            [&] { (void)grfs::Simulator({3, 1}, {}, {{.5, 0., 0.}, {1.5, 0., 1.}}, {}, options); });
    });
}

void check_conditioning(stress::Suite& suite) {
    // Значения функции f(x) = x в двух близких точках восстанавливают [0,1].
    // Порядок обусловленности H равен 1/h, у H Hᵀ он возрастает до 1/h².
    for (int bits : {2, 8, 12, 16, 18, 19, 20, 21, 22, 23, 27, 40}) {
        if (!suite.extended() && bits > 12 && bits != 27) {
            continue;
        }
        const double h = std::ldexp(1., -bits);
        const std::vector<grfs::Point> points{{.25, 0., .25}, {.25 + h, 0., .25 + h}};
        const auto label = "grfs/conditioning/h=2^-" + std::to_string(bits);
        if (bits >= 27) {
            // h² меньше машинного epsilon. Не принимаем с виду правдоподобный
            // результат там, где разложение не может разрешить второй столбец.
            suite.run(label + "/singular", [&] {
                stress::rejects<std::runtime_error>([&] { (void)grfs::Simulator({2, 1}, {}, points); });
            });
            continue;
        }
        const std::uint64_t draws = suite.extended() ? 32 : 3;
        for (std::uint64_t seed = 1; seed <= draws; ++seed) {
            suite.run(label + "/seed=" + std::to_string(seed), [&] {
                const grfs::Simulator simulator({2, 1}, {}, points);
                const auto result = simulator.generate(seed);
                close(result.at(0), 0., 128. * eps / h, 0., "Левый узел");
                close(result.at(1), 1., 128. * eps / h, 0., "Правый узел");
                for (const auto& p : points) {
                    close(interpolate(result, 2, p.x, p.y), p.value, 128. * eps, 0., "Невязка Hx − z");
                }
            });
        }
    }
}

// Одна известная вершина и средние на всех рёбрах задают цепочку однозначно.
// Размеры по обе стороны порога 64 проверяют плотную и разреженную проекции.
void check_chain(stress::Suite& suite) {
    for (std::size_t n : {8u, 63u, 64u, 65u, 128u, 257u, 512u, 1024u}) {
        if (!suite.extended() && n > 65) {
            continue;
        }
        for (bool cached : {false, true}) {
            const auto label = "grfs/chain/n=" + std::to_string(n) + (cached ? "/cached" : "/local");
            suite.run(label + "/seed=17", [&] {
                Field solution(n);
                for (std::size_t i = 0; i < n; ++i) {
                    solution[i] = 1. + static_cast<double>(i % 7) / 8.;
                }
                std::vector<grfs::Point> observations{{0., 0., solution[0]}};
                for (std::size_t i = 1; i < n; ++i) {
                    observations.push_back(
                        {static_cast<double>(i) - .5, 0., .5 * (solution[i - 1] + solution[i])});
                }
                grfs::Options options;
                options.search_mode = grfs::SearchMode::local;
                options.max_neighbors = 4;
                options.cache_local_weights = cached;
                const grfs::Simulator simulator({n, 1}, {}, observations, {}, options);
                check(simulator.diagnostics().largest_group == n, "Цепочка распалась на группы");
                const auto field = simulator.generate(17);
                for (std::size_t i = 0; i < n; ++i) {
                    // При восстановлении слева направо погрешность складывается линейно.
                    close(field.at(i), solution[i], 256. * eps * static_cast<double>(n), 0.,
                          "Цепочка, узел " + std::to_string(i));
                    const auto& p = observations[i];
                    close(interpolate(field, n, p.x, p.y), p.value, 128. * eps, 0., "Цепочка, среднее");
                }
            });
        }
    }
}

void compare_cache(grfs::Workspace& work, grfs::Options options, grfs::Kernel kernel, bool shifted,
                   std::uint64_t seed) {
    const grfs::Grid grid{13, 10};
    const grfs::Covariance model{.1, {{kernel, .9, 5., 2., 32.}}};
    const auto base = [&](double x, double y) { return shifted ? 0x1p28 + .125 * x - .25 * y : 0.; };
    Field trend;
    if (shifted) {
        for (std::size_t y = 0; y < grid.ny; ++y) {
            for (std::size_t x = 0; x < grid.nx; ++x) {
                trend.push_back(base(static_cast<double>(x), static_cast<double>(y)));
            }
        }
    }
    std::vector<grfs::Point> points{{0., 0., 1.},    {1.5, 2.25, 2.},     {2.5, 2.5, 1.5},
                                    {4., 1., 2.25},  {6., 4.75, 1.25},    {7.125, 7., 1.75},
                                    {9., 1.5, 2.75}, {10.25, 6.875, 2.5}, {12., 9., 3.}};
    for (auto& p : points) {
        p.value += base(p.x, p.y);
    }
    if (options.distribution != grfs::Distribution::gaussian) {
        options.minimum = .5;
        options.maximum = 3.5;
    }
    if (options.distribution == grfs::Distribution::normal) {
        options.mean = 2.;
    }
    options.search_mode = grfs::SearchMode::local;
    options.search_structure = 0;
    const grfs::Simulator local(grid, model, points, trend, options);
    options.cache_local_weights = true;
    const grfs::Simulator cached(grid, model, points, trend, options);
    check(local.diagnostics().correction == grfs::Correction::local &&
              cached.diagnostics().correction == grfs::Correction::cached,
          "Режим локального кригинга");
    grfs::GenerationDiagnostics diagnostics;
    const auto a = local.generate(seed, work, diagnostics);
    const auto b = cached.generate(seed, work);
    check(a == local.generate(seed) && b == cached.generate(seed), "Поле зависит от состояния Workspace");
    check(a.size() == grid.nx * grid.ny && b.size() == a.size(), "Размер поля");
    // Учитываем округление при прибавлении большого тренда. Сам остаток
    // порядка единицы, перестановка умножений в кэше даёт ошибку округления.
    const double tolerance = shifted ? 4. * eps * 0x1p28 : 4096. * eps;
    const double relative = shifted ? 0. : 4096. * eps;
    for (std::size_t i = 0; i < a.size(); ++i) {
        close(a[i], b[i], tolerance, relative, "local/cached, узел " + std::to_string(i));
        if (options.minimum) {
            const double offset = shifted ? trend[i] : 0.;
            for (double value : {a[i], b[i]}) {
                check(value >= offset + *options.minimum && value <= offset + *options.maximum,
                      "Границы остатка");
            }
        }
    }
    for (const auto& p : points) {
        for (const auto* field : {&a, &b}) {
            close(interpolate(*field, grid.nx, p.x, p.y), p.value, tolerance, 0., "Наблюдение");
        }
    }
    close(diagnostics.max_binding_error, 0., tolerance, 0., "Диагностика невязки");
}

void check_cache_cases(stress::Suite& suite, grfs::Workspace& work, grfs::Kernel kernel,
                       const std::string& name, grfs::Kriging kind, grfs::Distribution distribution) {
    const auto group = "grfs/cache/" + name + (kind == grfs::Kriging::simple ? "/simple/" : "/ordinary/") +
                       distribution_name(distribution);
    for (bool shifted : {false, true}) {
        for (std::size_t k : {1u, 3u, 8u}) {
            grfs::Options options;
            options.distribution = distribution;
            options.kriging = kind;
            options.max_neighbors = k;
            const auto label = group + (shifted ? "/trend" : "/flat") + "/k=" + std::to_string(k);
            const std::uint64_t draws = suite.extended() ? 12 : 1;
            for (std::uint64_t seed = 1; seed <= draws; ++seed) {
                suite.run(label + "/seed=" + std::to_string(seed),
                          [&] { compare_cache(work, options, kernel, shifted, seed); });
            }
        }
    }
}

void check_cache(stress::Suite& suite) {
    // Одни буферы используются при смене числа соседей, шкалы и ковариации.
    grfs::Workspace work;
    struct Model {
        grfs::Kernel kernel;
        const char* name;
    };
    constexpr Model models[]{{grfs::Kernel::spherical, "spherical"},
                             {grfs::Kernel::gaussian, "gaussian"},
                             {grfs::Kernel::exponential, "exponential"},
                             {grfs::Kernel::matern32, "matern32"}};
    for (const auto& model : models) {
        if (!suite.extended() && model.kernel != grfs::Kernel::spherical) {
            continue;
        }
        for (auto kind : {grfs::Kriging::simple, grfs::Kriging::ordinary}) {
            for (auto distribution :
                 {grfs::Distribution::gaussian, grfs::Distribution::normal, grfs::Distribution::empirical}) {
                check_cache_cases(suite, work, model.kernel, model.name, kind, distribution);
            }
        }
    }
}
} // namespace

void test_grfs(stress::Suite& suite) {
    check_bounds(suite);
    check_conditioning(suite);
    check_chain(suite);
    check_cache(suite);
}
