// Эталон глобальной коррекции строится по значениям до обусловливания.
// Не используем ядра, интерполятор, решатели и свёртку из заголовков проекта.
#include "stress.h"
#include <gaussian_surface/grfs_compact.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace {
namespace grfs = surface_grfs;
constexpr grfs::Grid reference_grid{7, 6, -8., 12., .5, 1.25};
constexpr std::size_t reference_nodes = reference_grid.nx * reference_grid.ny;
constexpr std::size_t reference_points = 4;
constexpr std::size_t unknowns = reference_points + 1;
using Weights = std::array<long double, unknowns>;
using System = std::array<Weights, unknowns>;
using Row = std::array<long double, reference_nodes>;

// Метод Гаусса с выбором главного элемента вместо формул через множитель Холецкого.
// Размер до 5×5. Используем только заведомо хорошо обусловленные эталоны.
Weights solve(System matrix, Weights rhs, std::size_t n) {
    for (std::size_t j = 0; j < n; ++j) {
        auto pivot = j;
        for (auto k = j + 1; k < n; ++k) {
            if (std::abs(matrix[k][j]) > std::abs(matrix[pivot][j])) {
                pivot = k;
            }
        }
        stress::check(std::abs(matrix[pivot][j]) > 1.e-6L, "Некорректный эталон кригинга");
        std::swap(matrix[j], matrix[pivot]);
        std::swap(rhs[j], rhs[pivot]);
        for (std::size_t i = 0; i < n; ++i) {
            if (i == j) {
                continue;
            }
            const auto ratio = matrix[i][j] / matrix[j][j];
            for (std::size_t k = j; k < n; ++k) {
                matrix[i][k] -= ratio * matrix[j][k];
            }
            rhs[i] -= ratio * rhs[j];
        }
    }
    for (std::size_t i = 0; i < n; ++i) {
        rhs[i] /= matrix[i][i];
    }
    return rhs;
}

long double kernel(grfs::Kernel kind, long double r) {
    switch (kind) {
        case grfs::Kernel::spherical:
            return r >= 1 ? 0.L : 1.L - r * (1.5L - .5L * r * r);
        case grfs::Kernel::exponential:
            return std::pow(.05L, r);
        case grfs::Kernel::gaussian:
            return std::pow(.05L, r * r);
        case grfs::Kernel::matern32: {
            // Корень уравнения (1+a) exp(-a) = 0.05.
            const long double a = 4.743864518390578375L * r;
            return (1.L + a) * std::exp(-a);
        }
    }
    throw std::logic_error("Неизвестное ядро эталона");
}

long double covariance(std::size_t i, std::size_t j, const grfs::Covariance& model) {
    const auto dx =
        (static_cast<long double>(i % reference_grid.nx) - j % reference_grid.nx) * reference_grid.dx;
    const auto dy =
        (static_cast<long double>(i / reference_grid.nx) - j / reference_grid.nx) * reference_grid.dy;
    long double result = i == j ? model.nugget : 0.;
    for (const auto& structure : model.structures) {
        const auto angle = structure.azimuth_deg * std::acos(-1.L) / 180.L;
        const auto major = dx * std::sin(angle) + dy * std::cos(angle);
        const auto minor = dx * std::cos(angle) - dy * std::sin(angle);
        const auto r = std::hypot(major / structure.major_range, minor / structure.minor_range);
        result += structure.partial_sill * kernel(structure.kernel, r);
    }
    return result;
}

// H задаём как произведение линейных базисных функций. Лаги и веса
// интерполяции известны точно и не зависят от округления границ в симуляторе.
Row interpolation(const grfs::Point& point) {
    const auto x = (point.x - reference_grid.x0) / reference_grid.dx;
    const auto y = (point.y - reference_grid.y0) / reference_grid.dy;
    Row row{};
    for (std::size_t i = 0; i < reference_nodes; ++i) {
        const auto wx = 1.L - std::abs(static_cast<long double>(i % reference_grid.nx) - x);
        const auto wy = 1.L - std::abs(static_cast<long double>(i / reference_grid.nx) - y);
        row[i] = (std::max)(wx, 0.L) * (std::max)(wy, 0.L);
    }
    return row;
}

void check_field(const grfs::Covariance& model, bool ordinary, bool optimized, bool trend, int exponent,
                 std::uint64_t seed) {
    // Нормируем размерные значения до решения, чтобы сам эталон не зависел от масштаба.
    const double scale = std::ldexp(1., exponent);
    grfs::Covariance scaled = model;
    scaled.nugget *= scale * scale;
    for (auto& s : scaled.structures) {
        s.partial_sill *= scale * scale;
    }
    std::vector<grfs::Point> observations{
        {-8., 12., 1.5}, {-7.375, 13.875, -.125}, {-6.875, 14.1875, .75}, {-5., 18.25, -2.}};
    for (auto& p : observations) {
        p.value *= scale;
    }

    grfs::Options opt;
    opt.kriging = ordinary ? grfs::Kriging::ordinary : grfs::Kriging::simple;
    opt.optimize_fft_size = optimized;
    opt.mean = .25 * scale;
    std::vector<double> base;
    if (trend) {
        for (std::size_t i = 0; i < reference_nodes; ++i) {
            base.push_back(scale * (.5 - static_cast<double>(i) / 16.));
        }
    }
    const grfs::Simulator free_plan(reference_grid, scaled, {}, base, opt);
    const grfs::Simulator bound_plan(reference_grid, scaled, observations, base, opt);
    const auto info = bound_plan.diagnostics();
    stress::check(!info.periodic_aliasing_possible && info.clipped_fraction < 1.e-13,
                  "Эталон требует полной непериодической ковариации");
    stress::check(free_plan.info().embedding_nx == bound_plan.info().embedding_nx &&
                      free_plan.info().embedding_ny == bound_plan.info().embedding_ny,
                  "При обусловливании изменилась сетка FFT");
    const auto prior = free_plan.generate(seed);
    const auto actual = bound_plan.generate(seed);
    stress::check(prior.size() == reference_nodes && actual.size() == reference_nodes, "Размер поля");

    // B = C Hᵀ. Решаем [H B, 1; 1ᵀ, 0] [α, β]ᵀ = [z−H u, 0]ᵀ.
    // Последняя строка и столбец нужны только для обычного кригинга.
    std::array<Row, reference_points> h{}, cross{};
    Weights rhs{};
    System matrix{};
    for (std::size_t p = 0; p < reference_points; ++p) {
        h[p] = interpolation(observations[p]);
        rhs[p] = observations[p].value / scale;
        for (std::size_t j = 0; j < reference_nodes; ++j) {
            if (h[p][j] == 0) {
                continue;
            }
            rhs[p] -= h[p][j] * (prior[j] / scale);
            for (std::size_t i = 0; i < reference_nodes; ++i) {
                cross[p][i] += covariance(i, j, model) * h[p][j];
            }
        }
        matrix[p][reference_points] = matrix[reference_points][p] = 1.;
    }
    for (std::size_t p = 0; p < reference_points; ++p) {
        for (std::size_t q = 0; q < reference_points; ++q) {
            for (std::size_t i = 0; i < reference_nodes; ++i) {
                matrix[p][q] += h[p][i] * cross[q][i];
            }
        }
    }
    const auto weights = solve(matrix, rhs, ordinary ? unknowns : reference_points);
    for (std::size_t i = 0; i < reference_nodes; ++i) {
        long double expected = prior[i] / scale + weights[reference_points];
        for (std::size_t p = 0; p < reference_points; ++p) {
            expected += cross[p][i] * weights[p];
        }
        // Допуск в единицах стандартного отклонения покрывает погрешность FFT
        // и двух разных способов решения системы с положительным самородком.
        stress::close(actual[i] / scale, static_cast<double>(expected), 2.e-11, 2.e-12,
                      "узел " + std::to_string(i));
    }
}

// При одном наблюдении и фиксированном среднем линейность даёт
// u(z=1) − u(z=0) = C(h)/C(0). Проверяется весь отклик, включая края FFT.
void check_response(std::size_t nx, std::size_t ny, grfs::Kernel kind, bool optimize, int exponent,
                    std::uint64_t seed) {
    const double unit = std::ldexp(1., exponent);
    const grfs::Grid shape{nx, ny, 0., 0., unit, unit};
    const grfs::Covariance model{.25, {{kind, .75, 2. * unit, 2. * unit, 0.}}};
    grfs::Options settings;
    settings.mean = 0.;
    settings.optimize_fft_size = optimize;
    const auto x = nx / 2;
    const auto y = ny / 2;
    const auto compute = [&](double value) {
        const grfs::Point obs{static_cast<double>(x) * unit, static_cast<double>(y) * unit, value};
        const grfs::Simulator plan(shape, model, {obs}, {}, settings);
        const auto info = plan.diagnostics();
        stress::check(!info.periodic_aliasing_possible && info.clipped_fraction < 1.e-13,
                      "Искажена ковариация");
        return plan.generate(seed);
    };
    const auto zeros = compute(0.);
    const auto ones = compute(1.);
    for (std::size_t i = 0; i < nx * ny; ++i) {
        const auto dx = static_cast<long double>(i % nx) - x;
        const auto dy = static_cast<long double>(i / nx) - y;
        const auto expected = i == y * nx + x ? 1.L : .75L * kernel(kind, std::hypot(dx, dy) / 2.L);
        stress::close(ones.at(i) - zeros.at(i), static_cast<double>(expected), 2.e-12, 2.e-12,
                      "Отклик в узле " + std::to_string(i));
    }
}

// При азимуте 90° X совпадает с главной осью. Значение на её конце должно
// быть 5 % для любого соотношения полуосей. Размер сетки всегда 2×1.
void check_axis(int exponent) {
    const auto major = std::ldexp(1., exponent);
    const grfs::Grid shape{2, 1, 0., 0., major, 1.};
    const grfs::Covariance model{0., {{grfs::Kernel::gaussian, 1., major, 1., 90.}}};
    grfs::Options options;
    options.mean = 0.;
    const auto left = grfs::Simulator(shape, model, {{0., 0., 0.}}, {}, options).generate(17);
    const auto right = grfs::Simulator(shape, model, {{0., 0., 1.}}, {}, options).generate(17);
    stress::close(right.at(1) - left.at(1), .05, 2.e-12, 0., "Отклик вдоль X");
}

void check_inputs(stress::Suite& suite) {
    const double infinity = std::numeric_limits<double>::infinity();
    for (double value : {infinity, -infinity, std::numeric_limits<double>::quiet_NaN()}) {
        const auto suffix = "/" + std::to_string(value);
        suite.run("grfs/input/trend" + suffix, [&] {
            stress::rejects<std::invalid_argument>([&] {
                (void)grfs::Simulator(reference_grid, {}, {}, std::vector<double>(reference_nodes, value));
            });
        });
        suite.run("grfs/input/control" + suffix, [&] {
            stress::rejects<std::invalid_argument>([&] {
                (void)grfs::Simulator(reference_grid, {}, {{reference_grid.x0, reference_grid.y0, value}});
            });
        });
        suite.run("grfs/input/model" + suffix, [&] {
            stress::rejects<std::invalid_argument>(
                [&] { (void)grfs::Simulator(reference_grid, {value, {}}); });
        });
    }
    suite.run("grfs/input/control-limit", [] {
        grfs::Options opt;
        opt.max_control_points = 1;
        stress::rejects<std::length_error>(
            [&] { (void)grfs::Simulator({2, 1}, {}, {{0., 0., 0.}, {1., 0., 1.}}, {}, opt); });
    });
    suite.run("grfs/input/axis-overflow", [] {
        stress::rejects<std::length_error>(
            [] { (void)grfs::estimate_memory({(std::numeric_limits<std::size_t>::max)(), 2}, {}, 0); });
    });
}
} // namespace

void test_kriging(stress::Suite& suite) {
    const std::array<grfs::Kernel, 4> kinds{grfs::Kernel::spherical, grfs::Kernel::exponential,
                                            grfs::Kernel::gaussian, grfs::Kernel::matern32};
    check_inputs(suite);
    for (int exponent : {0, 20, 40, 52}) {
        if (suite.extended() || exponent <= 20) {
            suite.run("kriging/axis/ratio=2^" + std::to_string(exponent), [&] { check_axis(exponent); });
        }
    }
    for (std::size_t nx : {1u, 2u, 7u, 16u}) {
        for (std::size_t ny : {1u, 3u, 10u}) {
            for (std::size_t k = 0; k < kinds.size(); ++k) {
                for (int exponent : {0, -900, 900}) {
                    if (!suite.extended() && (exponent || k > 0)) {
                        continue;
                    }
                    for (bool optimize : {false, true}) {
                        const auto label = "kriging/response/" + std::to_string(nx) + "x" +
                                           std::to_string(ny) + "/kernel=" + std::to_string(k) +
                                           "/exp=" + std::to_string(exponent) +
                                           (optimize ? "/optimized" : "/regular");
                        suite.run(label, [&] { check_response(nx, ny, kinds[k], optimize, exponent, 17); });
                    }
                }
            }
        }
    }
    const std::array<double, 4> angles{33., 0., 90., -17.5};
    const std::array<std::uint64_t, 3> seeds{0, 79, (std::numeric_limits<std::uint64_t>::max)()};
    for (std::size_t j = 0; j <= kinds.size(); ++j) {
        for (double angle : angles) {
            if (!suite.extended() && angle != angles.front()) {
                continue;
            }
            const grfs::Covariance model = j == kinds.size()
                                               ? grfs::Covariance{.25,
                                                                  {{kinds[0], .25, 2., 1., angle},
                                                                   {kinds[3], .5, 1.5, .75, angle + 45.}}}
                                               : grfs::Covariance{.25, {{kinds[j], .75, 2., 1., angle}}};
            for (int exponent : {0, -400, 400}) {
                if (!suite.extended() && exponent) {
                    continue;
                }
                for (std::uint64_t seed : seeds) {
                    if (!suite.extended() && seed != seeds.front()) {
                        continue;
                    }
                    for (int mask = 0; mask < 8; ++mask) {
                        const std::string label =
                            "kriging/model=" + std::to_string(j) + "/az=" + std::to_string(angle) +
                            "/exp=" + std::to_string(exponent) + "/seed=" + std::to_string(seed) +
                            ((mask & 1) ? "/ordinary" : "/simple") +
                            ((mask & 2) ? "/optimized" : "/regular") + ((mask & 4) ? "/trend" : "/mean");
                        suite.run(label,
                                  [&] { check_field(model, mask & 1, mask & 2, mask & 4, exponent, seed); });
                    }
                }
            }
        }
    }
}
