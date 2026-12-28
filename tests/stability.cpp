#include "stress.h"
#include <gaussian_surface/sgs_compact.h>

#include <cmath>
#include <cstddef>
#include <exception>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void check_grid(int exponent, int direction, double ratio) {
    // Расстояние между узлами составляет от одного до нескольких ULP начала оси.
    // Явно проверяем, что эталонная последовательность центров строго возрастает.
    const double first = direction * std::ldexp(1., exponent);
    const double step = ratio * std::ldexp(1., exponent - 52);
    const sgs::Grid grid{33, 3, 2, {first, first, first}, {step, step, step}};
    grid.validate();
    const auto position = [&](std::size_t n) { return std::fma(static_cast<double>(n), step, first); };
    for (std::size_t x = 0; x < grid.nx; ++x) {
        if (x) {
            stress::check(position(x) > position(x - 1), "Не различаются центры узлов");
        }
        for (std::size_t y = 0; y < grid.ny; ++y) {
            for (std::size_t z = 0; z < grid.nz; ++z) {
                const auto cell = grid.cell_at({position(x), position(y), position(z)});
                const auto expected = x + grid.nx * (y + grid.ny * z);
                stress::check(cell == expected && grid.index(x, y, z) == expected,
                              "Несовпадение индекса " + std::to_string(expected) + " и " +
                                  std::to_string(cell));
            }
        }
    }
}

void test_geometry(stress::Suite& suite) {
    for (int exponent : {-1022, -500, -1, 0, 53, 500, 1023}) {
        if (!suite.extended() && exponent != 53) {
            continue;
        }
        for (int direction : {-1, 1}) {
            for (double ratio : {1., 1.125, 1.5, 2., 3.25, 8.}) {
                suite.run("grid/centers/e=" + std::to_string(exponent) +
                              "/sign=" + std::to_string(direction) + "/step=" + std::to_string(ratio),
                          [&] { check_grid(exponent, direction, ratio); });
            }
        }
    }
    for (int exponent : {-1000, -100, 0, 100, 1000}) {
        suite.run("grid/edges/e=" + std::to_string(exponent), [&] {
            const double step = std::ldexp(1., exponent);
            const sgs::Grid grid{8, 1, 1, {-4. * step, 0., 0.}, {step, 1., 1.}};
            // Отступ от границы заведомо больше допуска на округление координат.
            for (std::size_t i = 1; i < 8; ++i) {
                const auto edge = (static_cast<double>(i) - 4.5) * step;
                const auto delta = step * 0x1p-16;
                stress::check(grid.cell_at({edge - delta, 0., 0.}) == i - 1 &&
                                  grid.cell_at({edge, 0., 0.}) == i &&
                                  grid.cell_at({edge + delta, 0., 0.}) == i,
                              "Неверная сторона границы " + std::to_string(i));
            }
            stress::check(grid.cell_at({-4.5 * step, 0., 0.}) == 0, "Левая граница");
            stress::rejects<std::out_of_range>([&] { (void)grid.cell_at({3.5 * step, 0., 0.}); });
        });
    }
    std::vector<double> out;
    const double inf = std::numeric_limits<double>::infinity();
    for (double value : {inf, -inf, std::numeric_limits<double>::quiet_NaN()}) {
        const auto label = "grid/invalid/" + std::to_string(value);
        suite.run(label + "/origin", [&] {
            stress::rejects<std::invalid_argument>([&] { sgs::Grid{2, 1, 1, {value, 0., 0.}}.validate(); });
        });
        suite.run(label + "/coordinate", [&] {
            stress::rejects<std::out_of_range>([&] { (void)sgs::Grid{}.cell_at({value, 0., 0.}); });
        });
        suite.run(label + "/data", [&] {
            stress::rejects<std::invalid_argument>(
                [&] { sgs::simulate({2, 1, 1}, {}, out, {}, {{0, value}}); });
        });
    }
    suite.run("grid/conflicting-values", [&] {
        stress::rejects<std::invalid_argument>(
            [&] { sgs::simulate({2, 1, 1}, {}, out, {}, {{1, 1.}, {1, -1.}}); });
    });
    suite.run("grid/control-in-mask", [&] {
        stress::rejects<std::invalid_argument>(
            [&] { sgs::simulate({2, 1, 1}, {}, out, {}, {{1, 1.}}, {0, -1}); });
    });
    suite.run("grid/overflow", [] {
        stress::rejects<std::length_error>(
            [] { (void)sgs::Grid{(std::numeric_limits<std::size_t>::max)(), 2, 1}.size(); });
    });
}

void run_group(stress::Suite& suite, const char* name, void (*test)(stress::Suite&)) {
    const auto before = suite.cases();
    const auto failed = suite.failures();
    test(suite);
    if (suite.cases() != before) {
        std::cout << name << " cases=" << suite.cases() - before << " failed=" << suite.failures() - failed
                  << '\n';
    }
}
} // namespace

int main(int argc, char** argv) {
    bool extended = true;
    std::string filter;
    for (int i = 1; i < argc; ++i) {
        const std::string option(argv[i]);
        if (option == "--quick") {
            extended = false;
        } else if (option == "--filter" && i + 1 < argc) {
            filter = argv[++i];
        } else {
            std::cerr << "stability [--quick] [--filter substring]\n";
            return 2;
        }
    }
    try {
        stress::Suite suite(extended, filter);
        std::cout << (extended ? "extended" : "quick")
                  << " double_digits=" << std::numeric_limits<double>::digits
                  << " long_double_digits=" << std::numeric_limits<long double>::digits << '\n';
        run_group(suite, "geometry", test_geometry);
        run_group(suite, "kriging", test_kriging);
        run_group(suite, "SGS", test_sgs);
        run_group(suite, "GRFS", test_grfs);
        run_group(suite, "numerics", test_numerics);
        return suite.finish();
    } catch (const std::exception& e) {
        std::cerr << "Ошибка вне тестового сценария: " << e.what() << '\n';
        return 2;
    }
}
