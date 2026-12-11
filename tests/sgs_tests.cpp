#include "gaussian_surface/sgs.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check(bool pass, const std::string& message) {
    if (!pass) throw std::runtime_error(message);
}

void close(double actual, double expected, double tolerance, const char* name) {
    check(std::abs(actual - expected) <= tolerance,
          std::string(name) + " expected " + std::to_string(expected)
          + ", observed " + std::to_string(actual));
}

template<class F> void expect_error(F action, const char* message) {
    try { action(); }
    catch (const std::exception&) { return; }
    throw std::runtime_error(message);
}

struct Moments {
    double a = 0, b = 0, aa = 0, bb = 0, ab = 0;
    std::size_t n = 0;
    void add(double x, double y) {
        a += x;
        b += y;
        aa += x * x;
        bb += y * y;
        ab += x * y;
        ++n;
    }
    double mean_a() const { return a / static_cast<double>(n); }
    double mean_b() const { return b / static_cast<double>(n); }
    double var_a() const { return aa / static_cast<double>(n) - mean_a() * mean_a(); }
    double var_b() const { return bb / static_cast<double>(n) - mean_b() * mean_b(); }
    double cov() const { return ab / static_cast<double>(n) - mean_a() * mean_b(); }
};

void check_conditional_law() {
    // Joint law on three collinear cells, all neighbours visible. Hard Y(0)=2.
    const sgs::Grid grid{3, 1, 1, {0, 0, 0}, {1, 1, 1}};
    const sgs::Covariance model{0.1, {{sgs::Kernel::spherical, 0.9, {{4, 4, 4}}}}};
    sgs::Options sk;
    sk.search = sgs::Ellipsoid{{8, 8, 8}};
    sk.mean = 0.5;
    sgs::Options ok = sk;
    ok.kriging = sgs::Kriging::ordinary;
    const std::vector<sgs::CellData> hard_sk{{0, 2}};
    const std::vector<sgs::CellData> hard_ok{{0, 2}, {2, 4}};
    Moments joint, ordinary;
    for (std::uint64_t seed = 0; seed < 10000; ++seed) {
        sk.seed = ok.seed = seed;
        const auto y = sgs::simulate(grid, model, sk, hard_sk);
        check(y[0] == 2, "SK changed a hard value");
        joint.add(y[1], y[2]);
        const auto z = sgs::simulate(grid, model, ok, hard_ok);
        ordinary.add(z[1], 0.);
    }
    // Spherical correlation at 1/4 and 1/2 of its finite range.
    const double c1 = 0.9 * 0.6328125, c2 = 0.9 * 0.3125;
    close(joint.mean_a(), 0.5 + c1 * 1.5, 0.05, "E[Y1|Y0]");
    close(joint.mean_b(), 0.5 + c2 * 1.5, 0.05, "E[Y2|Y0]");
    close(joint.var_a(), 1 - c1 * c1, 0.05, "Var[Y1|Y0]");
    close(joint.var_b(), 1 - c2 * c2, 0.06, "Var[Y2|Y0]");
    close(joint.cov(), c1 * (1 - c2), 0.05, "Cov[Y1,Y2|Y0]");
    close(ordinary.mean_a(), 3, 0.05, "ordinary kriging mean");
    close(ordinary.var_a(), 1 + 0.5 * (1 + c2) - 2 * c1, 0.05, "ordinary kriging variance");
    std::cout << "10000 seeds: SK means " << joint.mean_a() << ", " << joint.mean_b()
              << "; variances " << joint.var_a() << ", " << joint.var_b()
              << "; covariance " << joint.cov() << "; OK mean " << ordinary.mean_a()
              << ", variance " << ordinary.var_a() << '\n';
}

void check_grid_and_domains() {
    const sgs::Grid grid{4, 3, 2, {100, 200, 300}, {10, 5, 2}};
    check(grid.index(3, 2, 1) == 23, "linear order");
    check(grid.cell_at({110, 210, 302}) == grid.index(1, 2, 1), "grid mapping");
    check(grid.cell_at({109, 210, 302.5}) == grid.index(1, 2, 1), "off-centre mapping");
    expect_error([&]{ grid.cell_at({300, 210, 302}); }, "point outside grid accepted");
    const sgs::Covariance model{0.05, {
        {sgs::Kernel::exponential, 0.60, {{22, 11, 4}, 60, 5, 0}},
        {sgs::Kernel::gaussian, 0.35, {{9, 5, 2}, 120, 10, 5}}
    }};
    sgs::Options o;
    o.search = sgs::Ellipsoid{{35, 20, 7}, 30, 0, 0};
    std::vector<int> regions(24, 0);
    for (std::size_t id = 0; id < regions.size(); ++id)
        if (id % 4 >= 2) regions[id] = 1;
    regions[7] = -1;
    const auto first = sgs::simulate(grid, model, o, {{0, -3}, {0, -3}}, regions);
    const auto repeated = sgs::simulate(grid, model, o, {{0, -3}}, regions);
    const auto changed = sgs::simulate(grid, model, o, {{0, 3}}, regions);
    bool responds = false;
    for (std::size_t i = 0; i < first.size(); ++i) {
        if (regions[i] < 0) {
            check(std::isnan(first[i]), "mask did not produce NaN");
            continue;
        }
        check(std::isfinite(first[i]) && first[i] == repeated[i], "repeatability / duplicates");
        if (regions[i] == 1) check(first[i] == changed[i], "cross-domain influence");
        if (regions[i] == 0 && i != 0 && first[i] != changed[i]) responds = true;
    }
    check(responds, "conditioning did not affect neighbours in same domain");
    expect_error([&]{ sgs::simulate(grid, model, o, {{7, 1}}, regions); }, "inactive data accepted");
    expect_error([&]{ sgs::simulate(grid, model, o, {{0, 2}, {0, 3}}); }, "conflict accepted");
    expect_error([&]{ sgs::simulate(grid, model, o, {{24, 2}}); }, "out-of-grid index accepted");
    expect_error([&]{ sgs::simulate(grid, model, o, {}, {1}); }, "short domain array accepted");
}

void check_surface_grid() {
    const sgs::SurfaceGrid grid{3, 2, 500000, 6100000, 25, 10};
    const sgs::Grid layer{3, 2, 1, {500000, 6100000, 0}, {25, 10, 1}};
    const std::vector<double> base{100, 103, 105, 121, 127, 131}; // bottom row, then top
    const sgs::Covariance cov{0.25, {{sgs::Kernel::exponential, 3.75, {{100, 45, 1}, 30}}}};
    sgs::Options options;
    options.seed = 51;
    options.mean = 0.75;
    options.search = {{150, 100, 1}, 30};
    const auto free_surface = sgs::simulate_surface(grid, base, cov, options);
    const auto free_residuals = sgs::simulate(layer, cov, options);
    for (std::size_t i = 0; i < base.size(); ++i)
        check(free_surface.at(i) == base[i] + free_residuals[i], "unconditional surface mismatch");
    const std::vector<sgs::CellData> hard{{2, 109}, {3, 120}};
    const auto surface = sgs::simulate_surface(grid, base, cov, options, hard);
    const auto residuals = sgs::simulate(layer, cov, options, {{2, 4}, {3, -1}});
    check(surface.size() == base.size(), "wrong surface shape");
    for (std::size_t i = 0; i < base.size(); ++i)
        check(surface[i] == base[i] + residuals[i], "surface index or residual mismatch");

    const sgs::SurfaceGrid single{1, 1, 10, 20, 2, 3};
    check(sgs::simulate_surface(single, {1e20}, cov, {}, {{0, 1}})[0] == 1,
          "surface lost absolute hard elevation to cancellation");
    expect_error([&]{ sgs::simulate_surface(single, {1e20}, cov, {}, {{0, 1}, {0, 2}}); },
                 "conflicting absolute elevations rounded to the same residual");
    expect_error([&]{ sgs::simulate_surface(grid, {3}, cov); }, "short surface accepted");
    const double nan = std::numeric_limits<double>::quiet_NaN();
    expect_error([&]{ sgs::simulate_surface(single, {nan}, cov); }, "missing active trend accepted");
    check(std::isnan(sgs::simulate_surface(single, {nan}, cov, {}, {}, {-1})[0]), "surface mask lost");
    const double limit = std::numeric_limits<double>::max();
    expect_error([&]{ sgs::simulate_surface(single, {-limit}, cov, {}, {{0, limit}}); },
                 "overflow in hard residual accepted");
    options.mean = limit;
    expect_error([&]{ sgs::simulate_surface(single, {limit}, cov, options); },
                 "overflow in absolute elevation accepted");
}

void check_surface_cells() {
    const sgs::SurfaceCellGrid grid{3, 2, 100, 160, 200, 220};
    const sgs::SurfaceGrid centers{3, 2, 110, 205, 20, 10};
    const std::vector<double> base{10, 11, 12, 13, 14, 15};
    const sgs::Covariance cov{0, {{sgs::Kernel::exponential, 1, {{50, 90, 1}}}}};
    sgs::Options options;
    options.seed = 51;
    options.search = {{60, 100, 1}};
    const std::vector<sgs::SurfacePoint> points{
        {100, 200, 10, 1}, {119, 209, 14, 3}, {120, 205, 20},
        {105, 210, 25, 0}, {125, 210, 30}, {160, 220, 36}
    };
    const auto surface = sgs::simulate_surface_cells(grid, base, points, cov, options);
    const auto expected = sgs::simulate_surface(centers, base, cov, options,
                                                 {{0, 13}, {1, 20}, {4, 30}, {5, 36}});
    check(surface == expected, "surface cells lost row order, boundaries or weighted elevations");
    check(sgs::simulate_surface_cells(grid, base, {}, cov, options) ==
              sgs::simulate_surface(centers, base, cov, options),
          "surface cells require observations");
    const auto masked = sgs::simulate_surface_cells(grid, base, points, cov, options,
                                                     {0, 0, 0, -1, 0, 0});
    check(std::isnan(masked[3]), "zero-weight point constrained an inactive surface cell");

    const sgs::SurfaceCellGrid decimal_grid{10, 1, 100, 101, 0, 1};
    const auto at_edge = sgs::simulate_surface_cells(
        decimal_grid, std::vector<double>(10),
        {{std::nextafter(100.1, 100.0), 0.5, 1}, {100.1, 0.5, 2}}, cov);
    check(at_edge[0] == 1 && at_edge[1] == 2, "rounded shared edge mapped to the wrong cell");

    const sgs::SurfaceCellGrid single{1, 1, 0, 1, 0, 1};
    const double limit = std::numeric_limits<double>::max();
    check(sgs::simulate_surface_cells(single, {0}, {{0, 0, -limit, limit}, {1, 1, limit, limit}},
                                      cov)[0] == 0,
          "finite surface weights and elevations overflowed during averaging");
    expect_error([&]{ sgs::simulate_surface_cells(grid, base, {{161, 220, 1}}, cov); },
                 "out-of-bounds surface point accepted");
    expect_error([&]{ sgs::simulate_surface_cells(grid, base, {{100, 200, 1, -1}}, cov); },
                 "negative surface weight accepted");
    expect_error([&]{ sgs::simulate_surface_cells(grid, {0}, {}, cov); },
                 "wrong surface cell count accepted");
    expect_error([&]{ sgs::simulate_surface_cells({1, 1, 0, 0, 0, 1}, {0}, {}, cov); },
                 "zero-width surface accepted");
}

void check_covariance_and_search() {
    const sgs::Covariance nested{0.1, {
        {sgs::Kernel::exponential, 0.4, {{4, 2, 1}, 90, 0, 0}},
        {sgs::Kernel::gaussian, 0.5, {{4, 2, 1}, 90, 0, 0}}
    }};
    close(nested.sill(), 1, 1e-15, "total sill");
    close(nested.value({0, 0, 0}), 1, 1e-15, "covariance at zero");
    close(nested.value({4, 0, 0}), 0.9 * 0.05, 1e-12, "practical major range");
    close(nested.value({0, 2, 0}), 0.9 * 0.05, 1e-12, "practical minor range");
    close(nested.value({0, 0, 1}), 0.9 * 0.05, 1e-12, "practical vertical range");
    close(nested.value({2, 0, 0}), 0.4 * std::pow(0.05, 0.5) + 0.5 * std::pow(0.05, 0.25),
          1e-12, "nested structures at half range");
    const sgs::Covariance rotated{0, {{sgs::Kernel::spherical, 1, {{4, 2, 1}, 0, 30, 90}}}};
    close(rotated.value({0, std::sqrt(3.), -1}), 0.3125, 1e-12, "positive dip faces down");
    close(rotated.value({0, 0.5, std::sqrt(0.75)}), 0.3125, 1e-12, "roll rotates minor axis");

    // One unknown, all others hard. Along +Y on the search boundary the two
    // equidistant cells compete for one slot. Only the lower index may affect it.
    const sgs::Grid grid{3, 3, 1, {}, {1, 1, 1}};
    const sgs::Covariance model{0, {{sgs::Kernel::spherical, 1, {{4, 4, 4}}}}};
    sgs::Options o;
    o.search = sgs::Ellipsoid{{1, 0.5, 1}, 0, 0, 0};
    o.max_neighbors = 1;
    std::vector<sgs::CellData> known;
    for (std::size_t i = 0; i < grid.size(); ++i) if (i != 4) known.push_back({i, 0});
    const double baseline = sgs::simulate(grid, model, o, known)[4];
    for (auto& datum : known) {
        datum.value = 1;
        const double difference = sgs::simulate(grid, model, o, known)[4] - baseline;
        close(difference, datum.cell == 1 ? 0.6328125 : 0., 1e-12, "nearest informed cell");
        datum.value = 0;
    }
    // All constraints outside the narrow search. Only the prior draw remains.
    o.search = sgs::Ellipsoid{{0.1, 0.1, 0.1}};
    const auto prior = sgs::simulate(grid, model, o, known)[4];
    o.kriging = sgs::Kriging::ordinary;
    o.mean = 5;
    close(sgs::simulate(grid, model, o, known)[4] - prior, 5., 1e-12, "empty search fallback");
}

void check_transform() {
    const auto table = sgs::NormalScores::fit({10, 20, 20, 80, 900}, {1, 1, 1, 1, 0});
    close(table.forward(10), -1.150349380376008, 1e-12, "lower weighted midpoint");
    close(table.forward(20), 0., 1e-12, "tied midpoint");
    close(table.inverse(table.forward(33)), 33., 1e-12, "interpolated round trip");
    check(table.inverse(-50) == 10 && table.inverse(50) == 80, "clamped tails");
    const sgs::Grid g{5, 1, 1, {}, {1, 1, 1}};
    const sgs::Covariance model{1., {}};
    const std::vector<sgs::CellData> hard{{0, 33.}};
    const auto raw = sgs::simulate(g, model, {}, {{0, table.forward(33.)}});
    const auto native = sgs::simulate(g, model, {}, hard, {}, &table);
    check(native[0] == 33, "exact hard result after inverse transform");
    for (std::size_t cell = 1; cell < g.size(); ++cell)
        close(native[cell], table.inverse(raw[cell]), 1e-12, "inverse applied after simulation");
    expect_error([&]{ sgs::simulate(g, model, {}, {{0, 8}}, {}, &table); }, "out-of-support datum accepted");
    expect_error([]{ sgs::NormalScores::fit({2, 2}); }, "constant training set accepted");
    expect_error([]{ sgs::NormalScores::fit({1, 2}, {1, -1}); }, "negative weight accepted");
    expect_error([&]{ sgs::simulate(g, {-1, {}}, {}); }, "negative sill accepted");
    expect_error([&]{ sgs::simulate(g, model, {}, {{2, std::numeric_limits<double>::infinity()}}); },
                 "nonfinite hard datum accepted");
}

void check_directional_variograms() {
    // Finite neighbourhood on a 2D slice. The target is unconditional and
    // stationary; the spatial average of squared increments estimates 2*gamma.
    const sgs::Grid g{24, 16, 1, {}, {1, 1, 1}};
    const sgs::Covariance model{0.05, {{sgs::Kernel::spherical, 0.95, {{8, 3, 1}, 90}}}};
    sgs::Options options;
    options.search = sgs::Ellipsoid{{12, 6, 1}, 90};
    options.max_neighbors = 16;
    const std::array<std::size_t, 3> lags{1, 4, 8};
    std::array<double, 3> xx{}, yy{};
    constexpr std::uint64_t runs = 128;
    for (std::uint64_t seed = 0; seed < runs; ++seed) {
        options.seed = seed;
        const auto field = sgs::simulate(g, model, options);
        for (std::size_t q = 0; q < lags.size(); ++q) {
            const auto lag = lags[q];
            for (std::size_t j = 0; j < g.ny; ++j) {
                for (std::size_t i = 0; i < g.nx; ++i) {
                    const auto center = i + g.nx * j;
                    if (i + lag < g.nx) {
                        const double d = field[center] - field[center + lag];
                        xx[q] += d * d;
                    }
                    if (j + lag < g.ny) {
                        const double d = field[center] - field[center + g.nx * lag];
                        yy[q] += d * d;
                    }
                }
            }
        }
    }
    for (std::size_t q = 0; q < lags.size(); ++q) {
        const auto lag = lags[q];
        const double h = static_cast<double>(lag);
        const double x = xx[q] / static_cast<double>(2 * runs * (g.nx - lag) * g.ny);
        const double y = yy[q] / static_cast<double>(2 * runs * g.nx * (g.ny - lag));
        const double target_x = 1 - model.value({h, 0, 0});
        const double target_y = 1 - model.value({0, h, 0});
        close(x, target_x, 0.10, "ensemble semivariogram on X");
        close(y, target_y, 0.10, "ensemble semivariogram on Y");
        std::cout << "lag " << lag << ", gamma X " << x << " (target " << target_x
                  << "), gamma Y " << y << " (target " << target_y << ")\n";
    }
}

} // namespace

int main() {
    try {
        check_conditional_law();
        check_grid_and_domains();
        check_surface_grid();
        check_surface_cells();
        check_covariance_and_search();
        check_transform();
        check_directional_variograms();
        std::cout << "SGS checks passed\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}
