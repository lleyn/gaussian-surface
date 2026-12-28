// Один набор проверок для обеих реализаций независимо от выбора в приложении.
#ifdef SGS_TEST_COMPACT
#include "gaussian_surface/sgs_compact.h"
#else
#include "gaussian_surface/sgs_clean_struct.h"
#endif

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

#ifdef SGS_TEST_COMPACT
// Проверяем среднее и дисперсию до случайного шага. Для двух соседей веса известны явно.
void check_local_kriging() {
    using namespace sgs;
    const Grid grid{5, 1, 1};
    const Covariance covariance{1., {{Kernel::spherical, 3., {{6., 6., 1.}}}}};
    const detail::Model model(covariance);
    const double S = covariance.sill(), m = 7.;
    const std::vector<double> known{0., 10., 3., 5., -4.};
    const double a = covariance.value({2., 0., 0.}) / S;  // Между соседями 1 и 3.
    const double b = covariance.value({1., 0., 0.}) / S;  // Между целью 0 и соседом 1.
    const double c = covariance.value({3., 0., 0.}) / S;
    for (auto kind : {Kriging::simple, Kriging::ordinary}) {
        const bool sk = kind == Kriging::simple;
        detail::LocalKriging solver(grid, model, {m, S}, kind);
        // Уменьшаем число соседей, чтобы проверить повторное использование буфера.
        solver.condition(0, {1, 2, 3, 4}, known);
        const double w1 = sk ? (b - a*c) / (1 - a*a) : .5 + (b - c) / (2 * (1 - a));
        const double w3 = sk ? (c - a*b) / (1 - a*a) : 1 - w1;
        const double mean = m + w1 * (known[1] - m) + w3 * (known[3] - m);
        const double variance = S * (1 - 2*(w1*b + w3*c) + w1*w1 + w3*w3 + 2*a*w1*w3);
        for (const auto& pair : {std::vector<std::size_t>{1, 3}, std::vector<std::size_t>{3, 1}}) {
            const auto two = solver.condition(0, pair, known);
            close(two.mean, mean, 1.e-12, "two-neighbor mean");
            close(two.variance, variance, 1.e-12, "two-neighbor variance");
        }

        const auto one = solver.condition(0, {1}, known);
        close(one.mean, sk ? m + b*(known[1] - m) : known[1], 1.e-12, "one-neighbor mean");
        close(one.variance, S * (sk ? 1 - b*b : 2*(1 - b)), 1.e-12, "one-neighbor variance");
        const auto empty = solver.condition(0, {}, known);
        check(empty.mean == m && empty.variance == S, "SGS prior without neighbors");
    }
}
#endif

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

void check_output_and_progress() {
    using namespace sgs;
    const Grid volume{16, 8, 2};
    const SurfaceCellGrid cells{16, 16, 0., 16., 0., 16.};
    const std::vector<SurfacePoint> points{{.25, .5, 10., 1.}, {.75, .5, 14., 3.}};
    std::vector<CellData> hard{{1, -1.}};
    const auto centers = prepare_surface_cells(cells, points, hard);
    check(centers.nx == cells.nx && centers.ny == cells.ny && centers.x0 == .5 && centers.y0 == .5 &&
          centers.dx == 1. && centers.dy == 1., "Сетка центров SGS");
    check(hard.size() == 1 && hard[0].cell == 0 && hard[0].value == 13., "Подготовка точек SGS");
    const Covariance model{.1, {{Kernel::spherical, .9, {{4., 4., 1.}}}}};
    std::vector<double> base(volume.size(), 10.), out(1);
    out.reserve(base.size());
    const auto* storage = out.data();
    Options options;
    for (std::uint64_t seed : {17u, 42u}) {
        options.seed = seed;
        simulate(volume, model, out, options, hard);
        check(out.data() == storage && out == simulate(volume, model, options, hard), "Буфер объёма SGS");
        simulate_surface(centers, base, model, out, options, hard);
        check(out.data() == storage && out == simulate_surface(centers, base, model, options, hard),
              "Буфер поверхности SGS");
        out.clear();
        simulate_surface_cells(cells, base, points, model, out, options);
        check(out.data() == storage && out == simulate_surface_cells(cells, base, points, model, options),
              "Буфер ячеек SGS");
    }

    // Прерываем незавершённый путь и повторяем расчёт в том же буфере.
    options.seed = 73;
    const auto expected = simulate_surface_cells(cells, base, points, model, options);
    struct Cancelled {};
    options.progress = [](std::size_t done, std::size_t total) {
        if (done && done < total) throw Cancelled{};
    };
    try {
        simulate_surface_cells(cells, base, points, model, out, options);
        throw std::runtime_error("SGS не прервался на промежуточном шаге");
    } catch (const Cancelled&) {}
    std::size_t last = 0;
    options.progress = [&](std::size_t done, std::size_t total) {
        check(total == base.size() - hard.size() && last <= done && done <= total, "Неверный прогресс SGS");
        last = done;
    };
    simulate_surface_cells(cells, base, points, model, out, options);
    check(last == base.size() - hard.size() && out.data() == storage && out == expected,
          "Повтор SGS после остановки");

    expect_error([&]{ simulate_surface(centers, base, model, base); }, "SGS принял base как out");
    options.progress = {};
    options.colocated_cokriging = true;
    std::vector<double> secondary(volume.size(), 0.);
    secondary.front() = 1.;
    expect_error([&]{ simulate(volume, model, secondary, options, {}, {}, nullptr, secondary); },
                 "SGS принял secondary как out");
    check(base == std::vector<double>(volume.size(), 10.) && secondary.at(0) == 1.,
          "SGS изменил входные данные до проверки буферов");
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

void check_search_equivalence() {
    // An extra inactive layer forces tree search, without changing the path,
    // the linear indices of active cells or the available neighbors.
    const sgs::Grid grid{13, 9, 4, {1.e6, 2.e6, -7}, {0.35, 1.25, 0.6}};
    auto padded = grid;
    ++padded.nz;
    std::vector<int> regions(grid.size(), 7);
    regions.resize(padded.size(), -1);
    const sgs::Covariance model{0.12, {{sgs::Kernel::exponential, 0.88, {{5, 2, 1}, 27, -15, 5}}}};
    const std::vector<sgs::CellData> hard{{0, 3}, {grid.size() - 1, -2}};
    sgs::Options o;
    o.seed = 123;
    o.max_neighbors = 5;
    for (const auto search : {sgs::Ellipsoid{{2.5, 2.5, 2.5}}, sgs::Ellipsoid{{3, 1.5, 1}, 65, 20, -8}}) {
        o.search = search;
        const auto field = sgs::simulate(grid, model, o, hard);
        const auto reference = sgs::simulate(padded, model, o, hard, regions);
        for (std::size_t i = 0; i < field.size(); ++i)
            close(field[i], reference[i], 1e-12, "offset and tree searches disagree");
    }
}

void check_long_offsets() {
    // Both wells are 64 cells away. Subtracting normalized positions at this
    // decimal spacing makes the right well very slightly closer than the left.
    const sgs::Grid grid{257, 257, 1, {}, {0.1, 2.5, 1}};
    const auto left = grid.index(128, 128, 0), target = grid.index(192, 128, 0);
    const auto right = grid.index(256, 128, 0);
    std::vector<int> regions(grid.size(), -1);
    regions[left] = regions[target] = regions[right] = 0;
    const sgs::Covariance model{0, {{sgs::Kernel::spherical, 1, {{20, 20, 1}}}}};
    sgs::Options o;
    o.max_neighbors = 1;
    for (double range : {8., 0x1p50}) {
        o.search = {{range, range, 1}};
        const auto zero = sgs::simulate(grid, model, o, {{left, 0}, {right, 0}}, regions);
        const auto changed = sgs::simulate(grid, model, o, {{left, -1}, {right, 1}}, regions);
        close(changed[target] - zero[target], model.value({6.4, 0, 0}), 1e-12,
              "near tie in normalized coordinates");
    }
}

void check_tilted_kriging() {
    // The major search axis follows (3,4,-5). A has two wells along this axis,
    // B has one. B's well would displace A's second well without region filtering.
    const sgs::Grid grid{6, 6, 6, {}, {3, 4, 5}};
    const auto line = [&](std::size_t i) { return grid.index(i, i, 5 - i); };
    const auto a = line(2), b = line(0), off_axis = grid.index(3, 3, 4);
    std::vector<int> regions(grid.size(), -1);
    regions[a] = regions[line(3)] = regions[line(4)] = regions[off_axis] = 0;
    regions[b] = regions[line(1)] = 1;
    const std::vector<sgs::CellData> hard{{line(3), 2}, {line(4), -1}, {line(1), 7}, {off_axis, 50}};
    const sgs::Covariance model{0.1, {
        {sgs::Kernel::gaussian, 0.5, {{30, 12, 8}, 35, 40, 10}},
        {sgs::Kernel::exponential, 0.4, {{40, 20, 10}, 60, 25, -5}}
    }};
    const double c1 = model.value({3, 4, -5}), c2 = model.value({6, 8, -10});
    for (auto kind : {sgs::Kriging::simple, sgs::Kriging::ordinary}) {
        // Unit sill, with correlation c1 between A's two wells.
        const bool sk = kind == sgs::Kriging::simple;
        const double w2 = sk ? (c2 - c1 * c1) / (1 - c1 * c1) : 0.5 + (c2 - c1) / (2 * (1 - c1));
        const double w1 = sk ? c1 * (1 - w2) : 1 - w2;
        const double var_a = 1 + w1 * w1 + w2 * w2 + 2 * w1 * w2 * c1 - 2 * (w1 * c1 + w2 * c2);
        const double var_b = sk ? 1 - c1 * c1 : 2 * (1 - c1);
        for (std::uint64_t seed = 0; seed < 8; ++seed) {
            sgs::Options o;
            o.seed = seed;
            o.kriging = kind;
            o.max_neighbors = 2;
            o.search = {{1, 1, 1}};
            const auto prior = sgs::simulate(grid, model, o, hard, regions);
            o.search = {{16, 1.5, 1}, 36.86989765, 45, 20};
            const auto field = sgs::simulate(grid, model, o, hard, regions);
            close(field[a], 2 * w1 - w2 + std::sqrt(var_a) * prior[a], 1e-12, "tilted two-well estimate");
            close(field[b], 7 * (sk ? c1 : 1) + std::sqrt(var_b) * prior[b], 1e-12, "tilted one-well estimate");
        }
    }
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


void check_surface_distribution() {
    using namespace sgs;
    const SurfaceCellGrid g{6,1,0,6,0,1};
    const std::vector<double> base{10,11,20,13,14,15};
    const std::vector<SurfacePoint> points{{.1,.5,10,1},{.2,.5,14,3},{2.5,.5,27,1},{5.5,.5,-500,0}};
    const auto stats = estimate_statistics(g, base, points);
    check(stats.minimum == 3 && stats.maximum == 7 && stats.mean == 5 && stats.standard_deviation == 2,
          "Distribution must use one weighted residual per cell");
    const Covariance cov{1, {{Kernel::exponential, 3, {{5,5,1}}}}};
    Options o;
    o.distribution = Distribution::normal;
    o.estimate_normal = true;
    o.seed = 23;
    const auto automatic = simulate_surface_cells(g, base, points, cov, o);
    o.estimate_normal = false;
    o.mean = 5;
    o.standard_deviation = 2;
    check(automatic == simulate_surface_cells(g, base, points, cov, o), "Automatic normal estimate");
    const Grid grid{6,1,1,{.5,.5,0},{1,1,1}};
    Options raw;
    raw.seed = o.seed;
    const auto expected = simulate(grid, {.25, {{Kernel::exponential, .75, {{5,5,1}}}}}, raw, {{0,-1},{2,1}});
    for (std::size_t i = 0; i < base.size(); ++i)
        close(automatic[i], base[i]+5+2*expected[i], 1.e-12, "SGS must condition on scores along entire path");
    check(automatic[0] == 13 && automatic[2] == 27, "Hard elevations changed");

    o.minimum = 1.;
    o.maximum = 8.;
    const auto bounded = simulate_surface_cells(g, base, {}, cov, o);
    for (std::size_t i = 0; i < base.size(); ++i)
        check(bounded[i] >= base[i]+1 && bounded[i] <= base[i]+8, "Truncated normal without data");
    o.minimum = 25.;
    o.minimum_relative = true;
    o.distribution = Distribution::empirical;
    const auto empirical = simulate_surface_cells(g, base, points, cov, o, {0,0,0,0,0,-1});
    check(empirical[0] == 13 && empirical[2] == 27 && std::isnan(empirical[5]), "Empirical constraints or mask");
    for (std::size_t i = 0; i < 5; ++i)
        check(empirical[i] >= base[i]+2 && empirical[i] <= base[i]+8, "Relative or absolute residual bound");
    expect_error([&]{ simulate_surface_cells(g, base, {}, cov, o); }, "Empirical distribution without points");
    o.maximum = 6;
    expect_error([&]{ simulate_surface_cells(g, base, points, cov, o); }, "Excluded control accepted");
    o.maximum.reset();
    o.minimum.reset();
    const auto constant = simulate_surface_cells(g, base, {{.1,.5,13},{2.5,.5,23}}, cov, o);
    for (std::size_t i = 0; i < base.size(); ++i)
        check(constant[i] == base[i]+3, "Constant empirical residual");
    const auto table = NormalScores::fit({10,20});
    expect_error([&]{ simulate(grid, cov, o, {{0,10}}, {}, &table); }, "Two score transforms accepted");
    o.distribution = Distribution::normal;
    o.estimate_normal = true;
    expect_error([&]{ simulate(grid, cov, o); }, "Estimate without points");
    o.estimate_normal = false;
    o.standard_deviation = -1.;
    expect_error([&]{ simulate(grid, cov, o); }, "Invalid standard deviation");
}

void check_colocated() {
    using namespace sgs;
    const SurfaceCellGrid g{4,1,0,4,0,1};
    const std::vector<double> base(4,10), secondary{-1,1,-1,1};
    const Covariance white{4,{}};
    Options o;
    o.mean = 2.;
    const auto prior = simulate_surface_cells(g, base, {}, white, o);
    o.colocated_cokriging = true;
    o.correlation_coefficient = 0.;
    const auto draw = [&] { return simulate_surface_cells(g, base, {}, white, o, {}, secondary); };
    check(draw() == prior, "Zero correlation changed SGS draw");
    for (double rho : {-.6, .6, 1., -1.}) {
        o.correlation_coefficient = rho;
        const auto z = draw();
        for (std::size_t i = 0; i < z.size(); ++i)
            close(z[i], 12+rho*2*secondary[i]+std::sqrt(1-rho*rho)*(prior[i]-12), 1.e-12, "SGS secondary response");
    }
    // A single unknown cell and one correlated neighbor have a closed-form
    // posterior. Compare using the same random innovation in both draws.
    const Grid pair{2,1,1,{}, {1,1,1}};
    const Covariance correlated{0., {{Kernel::spherical, 1., {{2.,2.,1.}}}}};
    const double c = correlated.value({1.,0.,0.});
    const double r = .6;
    const double observed = .7;
    const double initial = simulate(pair, correlated, {}, {{0,observed}})[1];
    Options paired;
    paired.colocated_cokriging = true;
    paired.correlation_coefficient = r;
    const auto conditioned = simulate(pair, correlated, paired, {{0,observed}}, {}, nullptr, {-1.,1.});
    const double denom = 1.-r*r*c*c;
    const double posterior = (c*(1.-r*r)*observed + r*(1.-c*c)) / denom;
    close(conditioned[1], posterior + (initial-c*observed)*std::sqrt((1.-r*r)/denom), 1.e-12,
          "Colocated SGS must condition on the primary neighbor and secondary value together");

    o.correlation_coefficient = 1.1;
    expect_error(draw, "SGS invalid correlation");
    o.correlation_coefficient = .5;
    expect_error([&]{ simulate_surface_cells(g, base, {}, white, o); }, "Missing secondary grid");
    expect_error([&]{ simulate_surface_cells(g, base, {}, white, o, {}, base); }, "Constant secondary grid");
    o.estimate_correlation = true;
    expect_error(draw, "Estimate correlation without paired data");
    o.distribution = Distribution::normal;
    o.standard_deviation = 3;
    const auto z = simulate_surface_cells(g, base, {{.2,.5,16},{1.2,.5,11}}, white, o, {}, secondary);
    check(z[0] == 16 && z[1] == 11, "Estimated correlation changed controls");
    close(z[2], 15, 1.e-12, "Negative correlation in score space");
    close(z[3], 9, 1.e-12, "Negative correlation in score space");
    expect_error([&]{ simulate_surface_cells(g, base, {{.2,.5,16},{2.2,.5,11}}, white, o, {}, secondary); },
                 "Zero paired variance accepted");
    const auto masked = simulate_surface_cells(g, base, {{.2,.5,16},{1.2,.5,11}}, white, o,
                                               {0,0,0,-1}, {-1,1,-1,std::nan("")});
    check(std::isfinite(masked[2]) && std::isnan(masked[3]), "Inactive secondary cell was used");
}

// Проверяем квантиль независимо через функцию распределения из стандартной библиотеки.
void check_normal_quantiles() {
    using gaussian_surface::marginal::ScoreTransform;
    sgs::Options o;
    o.distribution = sgs::Distribution::empirical;
    const ScoreTransform ranks(o, {10., 20., 30., 40., 50.});
    for (int i = 0; i < 5; ++i) {
        const double z = ranks.forward(10. * (i + 1));
        close(0.5 * std::erfc(-z / std::sqrt(2.)), (i + 0.5) / 5., 1.e-15, "Эмпирический ранг");
    }
    check(ranks.forward(30.) == 0., "Квантиль медианы");

    // У нормального распределения с нижней границей 0 вероятность правого хвоста удваивается.
    o.distribution = sgs::Distribution::normal;
    o.minimum = 0.;
    const ScoreTransform positive(o, {});
    for (double z : {0., 0.6, 0.62, 7.5, 7.6, 20., 35.}) {
        const double x = positive.inverse(z);
        const double ratio = std::erfc(x / std::sqrt(2.)) / std::erfc(z / std::sqrt(2.));
        close(ratio, 0.5, 1.e-12, "Вероятность в хвосте усечённого распределения");
    }
}

void check_normal_tails() {
    using gaussian_surface::marginal::ScoreTransform;
    sgs::Options o;
    o.distribution = sgs::Distribution::normal;
    o.minimum = 0.;
    const ScoreTransform positive(o,{});
    o.minimum.reset();
    o.maximum = 0.;
    const ScoreTransform negative(o,{});
    for (double z : {1., 7., 8.5, 9., 12., 30., 40.}) {
        const double value = positive.inverse(z);
        check(value > z && value < z + 1., "Искажение правого хвоста");
        close(negative.inverse(-z), -value, 1.e-11, "Симметрия хвостов");
        close(positive.forward(value), z, 1.e-10, "Обратимость хвоста");
    }
    double previous = positive.forward(0.);
    for (double z : {1.e-20, 1.e-16, 1.e-15, 1.e-12, 1.e-8}) {
        const double score = positive.forward(z);
        check(std::isfinite(score) && score >= previous, "Баллы около конечной границы");
        close(negative.forward(-z), -score, 1.e-12, "Симметрия около нуля");
        close(positive.inverse(score), z, 2.e-15, "Точность около нуля");
        previous = score;
    }
    check(positive.forward(9.) < positive.forward(12.), "Слияние дальних наблюдений");
    o.maximum.reset();
    o.minimum = 40.;
    const ScoreTransform far(o,{});
    close(far.forward(far.inverse(1.)), 1., 1.e-10, "Удалённый диапазон");
}

} // namespace

int main() {
    try {
        check_normal_quantiles();
        check_normal_tails();
#ifdef SGS_TEST_COMPACT
        check_local_kriging();
#endif
        check_conditional_law();
        check_grid_and_domains();
        check_surface_grid();
        check_surface_cells();
        check_output_and_progress();
        check_surface_distribution();
        check_colocated();
        check_covariance_and_search();
        check_search_equivalence();
        check_long_offsets();
        check_tilted_kriging();
        check_transform();
        check_directional_variograms();
        std::cout << "SGS checks passed\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}
