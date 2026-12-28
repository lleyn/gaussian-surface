// Один набор проверок для обеих реализаций независимо от выбора в приложении.
#ifdef GRFS_TEST_COMPACT
#include "gaussian_surface/compact.h"
#else
#include "gaussian_surface/grfs_clean_struct.h"
#endif

#include <algorithm>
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
using namespace surface_grfs;

void check(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}

void near(double actual, double wanted, double tolerance, const char* what) {
    check(std::isfinite(actual) && std::abs(actual - wanted) <= tolerance,
          std::string(what) + ": expected " + std::to_string(wanted) + ", got " +
          std::to_string(actual));
}

template<class F>
void must_throw(F fn, const char* what) {
    try { fn(); } catch (const std::exception&) { return; }
    throw std::runtime_error(std::string(what) + ": expected rejection");
}

Options zero_mean() {
    Options options;
    options.mean = 0.;
    return options;
}

struct PairMoments {
    double x = 0, y = 0, xx = 0, xy = 0, yy = 0;
    std::size_t count = 0;

    void add(double a, double b) {
        x += a; y += b; xx += a*a; yy += b*b; xy += a*b; ++count;
    }

    void compare(double mx, double my, double vx, double vy, double cov,
                 double tolerance) const {
        const double n = static_cast<double>(count);
        near(x/n, mx, tolerance, "ensemble mean X");
        near(y/n, my, tolerance, "ensemble mean Y");
        near(xx/n - (x/n)*(x/n), vx, tolerance, "ensemble variance X");
        near(yy/n - (y/n)*(y/n), vy, tolerance, "ensemble variance Y");
        near(xy/n - (x/n)*(y/n), cov, tolerance, "ensemble covariance XY");
    }
};

void white_noise_off_grid() {
    // Four independent N(0,1) nodes with Z00=6 and their arithmetic mean fixed to 2.
    // The other three nodes sum to 2. Their covariance is I - 11'/3.
    const Grid grid{2, 2, 0, 0, 1, 1};
    const Covariance white{1.0, {}};
    Simulator sim(grid, white, {{0,0,6},{0.5,0.5,2}}, {}, zero_mean());
    std::array<PairMoments,3> pairs;
    for (std::uint64_t seed = 1; seed <= 6000; ++seed) {
        const auto f = sim.generate(seed);
        near(f[0], 6., 1.e-10, "corner hard value");
        near((f[0]+f[1]+f[2]+f[3])*0.25, 2., 1.e-10, "off-grid hard value");
        pairs[0].add(f[1], f[2]);
        pairs[1].add(f[1], f[3]);
        pairs[2].add(f[2], f[3]);
    }
    for (const auto& p : pairs)
        p.compare(2./3., 2./3., 2./3., 2./3., -1./3., 0.055);
}

void rotated_exponential_joint_law() {
    // A mixes four nodes, B lies on-grid. Compute the reference by a 2x2 Schur
    // complement in physical units, independently of the library's FFT and solver.
    const Grid grid{7, 5, 0, 0, 1, 1};
    const Covariance model{0.4, {{Kernel::exponential, 1.6, 6., 2., 35.}}};
    const Simulator unconditional(grid, model, {}, {}, zero_mean());
    const Simulator conditioned(grid, model, {{1.25,1.5,1.5},{4,2,-0.7}}, {}, zero_mean());
    check(!conditioned.info().compact_correction, "noncompact correction should use FFT");
    struct Node { int x, y; };
    const std::array<Node, 4> nodes{{{1,1},{2,1},{1,2},{2,2}}};
    const std::array<double, 4> weights{{0.375,0.125,0.375,0.125}};
    const Node b{4,2}, u{2,1}, v{3,3};
    auto cov = [](Node p, Node q) {
        const double x = p.x-q.x, y = p.y-q.y;
        if (x==0 && y==0) return 2.;
        const double angle = 35. * std::acos(-1.) / 180.;
        const double major = (x*std::sin(angle) + y*std::cos(angle))/6.;
        const double minor = (x*std::cos(angle) - y*std::sin(angle))/2.;
        return 1.6 * std::pow(0.05, std::hypot(major, minor));
    };
    auto cov_a = [&](Node p) {
        double out = 0;
        for (std::size_t i = 0; i < nodes.size(); ++i) out += weights[i]*cov(p,nodes[i]);
        return out;
    };
    double aa = 0.;
    for (std::size_t i = 0; i < nodes.size(); ++i) aa += weights[i]*cov_a(nodes[i]);
    const double ab = cov_a(b), bb = cov(b,b), det = aa*bb-ab*ab;
    auto reduction = [&](Node p, double qa, double qb) {
        return (cov_a(p)*(bb*qa-ab*qb) + cov(p,b)*(aa*qb-ab*qa))/det;
    };
    auto index = [](Node p) { return static_cast<std::size_t>(p.y*7+p.x); };
    PairMoments raw, hard;
    for (std::uint64_t seed = 100; seed < 6100; ++seed) {
        const auto f = unconditional.generate(seed);
        const auto h = conditioned.generate(seed);
        raw.add(f[index(u)],f[index(v)]);
        hard.add(h[index(u)],h[index(v)]);
        near(h[index(b)], -0.7, 1.e-10, "exponential hard B");
        double value = 0;
        for (std::size_t i=0; i<nodes.size(); ++i) value += weights[i]*h[index(nodes[i])];
        near(value, 1.5, 1.e-10, "exponential hard A");
        if (seed==100) {
            double prior_a = 0.;
            for (std::size_t i=0; i<nodes.size(); ++i) prior_a += weights[i]*f[index(nodes[i])];
            for (int y=0; y<5; ++y) for (int x=0; x<7; ++x) {
                const Node p{x,y};
                const double correction = reduction(p,1.5-prior_a,-.7-f[index(b)]);
                near(h[index(p)] - f[index(p)], correction, 1.e-10, "FFT conditional correction");
            }
        }
    }
    raw.compare(0.,0.,2.,2.,cov(u,v),0.13);
    hard.compare(reduction(u,1.5,-.7), reduction(v,1.5,-.7),
                 2.-reduction(u,cov_a(u),cov(u,b)), 2.-reduction(v,cov_a(v),cov(v,b)),
                 cov(u,v)-reduction(u,cov_a(v),cov(v,b)), 0.12);
}

void compact_rotated_field() {
    const Grid grid{48, 24, 0, 0, 1, 1};
    const Covariance model{0.05, {{Kernel::spherical, 0.95, 6., 2., 45.}}};
    const auto o = zero_mean();
    const Simulator low(grid, model, {{0,0,0}}, {}, o);
    const Simulator high(grid, model, {{0,0,1}}, {}, o);
    const Simulator uncond(grid, model, {}, {}, o);
    check(low.info().compact_correction, "finite spherical support should use direct correction");
    const auto z = low.generate(41);
    const auto h = high.generate(41);
    auto spherical = [](double x, double y) {
        if (x==0 && y==0) return 1.;
        const double r = std::hypot((x+y)/(6.*std::sqrt(2.)),(x-y)/(2.*std::sqrt(2.)));
        return r < 1. ? .95*(1.-1.5*r+0.5*r*r*r) : 0.;
    };
    // Changing one hard observation by +1 adds C(x,0)/C(0), including across edges.
    for (int y=0; y<24; ++y)
        for (int x=0; x<48; ++x)
            near(h[y*48+x]-z[y*48+x], spherical(x,y), 2.e-10, "bounded covariance response");
    double rotated_plus = 0, rotated_minus = 0, left_right = 0;
    constexpr int runs = 320;
    for (int seed=1; seed<=runs; ++seed) {
        const auto f = uncond.generate(seed);
        for (int y=0; y<24; ++y) {
            left_right += f[y*48] * f[y*48+47];
            if (y < 23) for (int x=0; x<47; ++x) {
                rotated_plus += f[y*48+x]*f[(y+1)*48+x+1];
                rotated_minus += f[y*48+x+1]*f[(y+1)*48+x];
            }
        }
    }
    near(rotated_plus/(runs*23*47), spherical(1,1), 0.035, "diagonal covariance");
    near(rotated_minus/(runs*23*47), spherical(1,-1), 0.035, "antidiagonal covariance");
    near(left_right/(runs*24), 0., 0.075, "opposite domain edges");
}

void geometry_trend_and_seeds() {
    const Covariance model{.1, {{Kernel::spherical, .9, 3, 2, 30}}};
    const auto o = zero_mean();
    auto point_field = Simulator({1,1,100.,-40.,4.,7.},model,{{100.,-40.,-21.}}, {}, o).generate(8);
    near(point_field.at(0),-21.,1.e-11,"single node");
    const Simulator line({4,1,10.,-1.,2.,1.},model,{{13.,-1.,1.25}}, {}, o);
    const auto l = line.generate(15);
    near(0.5*(l[1]+l[2]),1.25,1.e-11,"one row");
    const Simulator column({1,4,-1.,10.,1.,2.},model,{{-1.,13.,1.25}}, {}, o);
    const auto c = column.generate(19);
    near(0.5*(c[1]+c[2]),1.25,1.e-11,"one column");

    const Grid grid{7,5,0,0,1,1};
    std::vector<double> trend;
    for (int y=0; y<5; ++y) for (int x=0; x<7; ++x) trend.push_back(100.+x-2*y);
    const Simulator a(grid,model,{{1.5,2,2.}}, {}, o);
    const Simulator b(grid,model,{{1.5,2,99.5}}, trend, o);
    const auto f = a.generate(13), g = b.generate(13);
    for (std::size_t i=0; i<f.size(); ++i) near(g[i]-f[i],trend[i],1.e-10,"external trend");
    check(a.generate(13)==f && a.generate(14)!=f,"seed reproducibility");
    Options parallel = o;
    parallel.fft_threads = 2;
    const Grid large{192,128,0,0,1,1};
    const Simulator multi(large,model,{{10.5,12.5,2}}, {}, parallel);
    const Simulator single(large,model,{{10.5,12.5,2}}, {}, o);
    check(multi.generate(12)==single.generate(12),"FFT thread count changed seeded draw");

    const Simulator repeated(grid,model,{{1.5,2,2.},{1.5,2,2.}}, {}, o);
    check(repeated.generate(13)==f,"duplicate identical controls changed output");

    Options offset = o;
    offset.mean = 8.;
    const Simulator shifted(grid,model,{{1.5,2,10.}}, {}, offset);
    const auto shifted_field = shifted.generate(13);
    for (std::size_t i=0; i<f.size(); ++i) near(shifted_field[i]-f[i],8.,1.e-10,"constant mean");
    const std::vector<Point> controls{{0,0,5},{0,0,5},{4,2,11}};
    check(Simulator(grid,model,controls,{},{}).generate(13) ==
          Simulator(grid,model,controls,{},offset).generate(13),"mean of distinct observations");
}

void kriging_and_neighborhoods() {
    const Grid grid{9,3,0,0,1,1};
    const Covariance white{1.,{}};
    const std::vector<Point> picks{{0,0,3},{8,0,10},{8,2,17}};
    auto o = zero_mean();
    const auto raw = Simulator(grid,white,{}, {},o).generate(73);
    const auto simple = Simulator(grid,white,picks,{},o).generate(73);
    near(simple[2],raw[2],1.e-12,"simple kriging beyond range");
    o.kriging = Kriging::ordinary;
    auto shifted = o;
    shifted.mean = 17.;
    const auto unconditional = Simulator(grid,white,{}, {},shifted).generate(73);
    near(unconditional[2],raw[2]+17.,1.e-12,"unconditional mean without observations");
    const auto ordinary = Simulator(grid,white,picks,{},o).generate(73);
    const double r0 = 3.-raw[0], r1 = 10.-raw[8], r2 = 17.-raw[26];
    near(ordinary[2],raw[2]+(r0+r1+r2)/3.,1.e-12,"global ordinary mean correction");
    o.search_mode = SearchMode::local;
    check(Simulator(grid,white,picks,{},o).generate(73)==ordinary,"all neighbors must match global");
    o.max_neighbors = 1;
    const auto one = Simulator(grid,white,picks,{},o).generate(73);
    near(one[2],raw[2]+r0,1.e-12,"nearest control");
    near(one[4],raw[4]+r0,1.e-12,"deterministic tie");
    near(one[25],raw[25]+r2,1.e-12,"other nearest control");
    o.max_neighbors = 2;
    const auto two = Simulator(grid,white,picks,{},o).generate(73);
    near(two[2],raw[2]+(r0+r1)/2.,1.e-12,"local ordinary mean correction");
    near(two[25],raw[25]+(r1+r2)/2.,1.e-12,"local limit");
    o.mean = 1.e100;
    near(Simulator(grid,white,picks,{},o).generate(73)[2], two[2],1.e-10,"ordinary shift invariance");

    // With nonzero covariance, compare local simple kriging on a non-square grid
    // with an independent one-point calculation for the closest XY location.
    const Grid rect{7,4,0,0,1,5};
    const Covariance model{0.25,{{Kernel::exponential,0.75,4,4}}};
    o = zero_mean();
    o.search_mode = SearchMode::local;
    o.max_neighbors = 1;
    const auto z = Simulator(rect,model,{}, {},o).generate(71);
    const auto a = Simulator(rect,model,{{0,0,7},{3,5,12}}, {},o).generate(71);
    near(a[3],z[3]+0.75*std::pow(0.05,3./4.)*(7.-z[0]),1.e-11,"physical XY neighbor selection");

    // Intersecting interpolation stencils with different nearest neighbors.
    const std::vector<Point> samples{{0,0,2},{0.5,0,6},{1.5,0,8},{4.5,1.5,1},{8,2,5}};
    for (auto type : {Kriging::simple,Kriging::ordinary}) {
        o.kriging = type;
        for (bool approximate : {false,true}) {
            o.approximate_search = approximate;
            const Simulator sim(grid,model,samples,{},o);
            const auto v = sim.generate(55);
            check(v == sim.generate(55),"local repeatability");
            near(v[0],2.,1.e-10,"hard corner");
            near((v[0]+v[1])/2.,6.,1.e-10,"shared edge");
            near((v[1]+v[2])/2.,8.,1.e-10,"second edge");
            near((v[13]+v[14]+v[22]+v[23])/4.,1.,1.e-10,"local bilinear control");
        }
    }
    must_throw([&]{ Simulator s(grid,white,{{0,0,1},{1,0,2},{0.5,0,1.5}}, {},o); },
               "dependent local observations");
}

void neighbor_search_accuracy() {
    const Grid g{91,77,0,0,1,1};
    std::vector<Point> samples;
    for (int i=0; i<80; ++i) samples.push_back({double(i*29%90),double(i*31%76),1.});
    const auto points = detail::prepare_points(g,samples,100);
    DefaultSearch tree;
    for (std::size_t i = 0; i < points.size(); ++i)
        tree.add({points[i].x, points[i].y}, i);
    tree.build();
    bool different = false;
    for (int y=0; y<77; y+=3) for (int x=0; x<91; x+=2) {
        neighbor_search::Candidates exact, approximate, reference;
        for (std::size_t i=0; i<points.size(); ++i)
            reference.emplace_back(std::hypot(x-points[i].x,y-points[i].y),i);
        std::sort(reference.begin(),reference.end());
        reference.resize(4);
        const neighbor_search::Position<2> target{double(x), double(y)};
        tree.nearest(target, {4}, exact);
        tree.nearest(target, {4, std::numeric_limits<double>::infinity(), true}, approximate);
        std::sort(exact.begin(), exact.end());
        std::sort(approximate.begin(), approximate.end());
        check(exact == reference, "exact k-d tree");
        neighbor_search::Candidates scratch;
        std::vector<std::size_t> ids, expected;
        tree.nearest_indices(target, {4}, scratch, ids);
        for (auto v : reference) expected.push_back(v.second);
        std::sort(expected.begin(), expected.end());
        std::sort(ids.begin(), ids.end());
        check(ids == expected, "Быстрый поиск расходится с полным перебором");
        check(approximate.size() == 4, "neighbor limit");
        check(approximate.back().first <= 1.1 * reference.back().first + 1.e-12,"approximation bound");
        different |= exact != approximate;
    }
    check(different,"approximate search never pruned a neighbor");
    for (double d : {1.e-200, 1., 1.e200}) {
        DefaultSearch special;
        special.add({3*d,4*d}, 0);
        special.add({0.,5*d}, 1);
        special.add({6*d,0.}, 2);
        special.build();
        neighbor_search::Candidates scratch, reference;
        std::vector<std::size_t> ids;
        special.nearest({}, {1}, reference);
        special.nearest_indices({}, {1}, scratch, ids);
        check(ids.size() == 1 && ids[0] == reference.front().second, "Поиск на границе точности");
    }
}

// Симметрия ядра действует при смене знаков обеих координат одновременно.
// Проверяем и нечётный период, и чётный с общей серединой противоположных смещений.
void rotated_periodic_kernel() {
    const Covariance model{.8, {{Kernel::exponential, .2, 2., 1., 45.}}};
    auto opt = zero_mean();
    opt.simulation_extent_factor = 0;
    for (const Grid grid : {Grid{7,5,0,0,1,1}, Grid{6,4,0,0,1,1}}) {
        const Simulator low(grid,model,{{0,0,0}}, {},opt), high(grid,model,{{0,0,1}}, {},opt);
        const auto a = low.generate(8), b = high.generate(8);
        const auto response = [&](std::size_t x, std::size_t y) {
            const auto i = y * grid.nx + x;
            return b[i] - a[i];
        };
        near(response(grid.nx-1,grid.ny-1), .2*std::pow(.05,std::sqrt(.5)), 1.e-11, "major diagonal");
        near(response(1,grid.ny-1), .2*std::pow(.05,std::sqrt(2.)), 1.e-11, "minor diagonal");
        if (grid.ny % 2 == 0)
            near(response(1,grid.ny/2), response(grid.nx-1,grid.ny/2), 1.e-11, "shared middle row");
    }
}

void simulation_extent() {
    const Grid grid{7,5,0,0,1,1};
    const Covariance model{0.1,{{Kernel::exponential,0.9,3,3}}};
    auto o = zero_mean();
    const auto standard = Simulator(grid,model,{}, {},o).info();
    o.simulation_extent_factor = 2.;
    const auto larger = Simulator(grid,model,{}, {},o).info();
    check(standard.embedding_nx == 16 && standard.embedding_ny == 16 &&
          larger.embedding_nx == 32 && larger.embedding_ny == 16,
          "extra FFT padding");
    o.simulation_extent_factor = 0;
    o.max_embedding_nodes = 35;
    for (const Grid shape : {grid,Grid{7,4,0,0,1,1},Grid{5,1,0,0,1,1},Grid{1,7,0,0,1,1}}) {
        const Simulator low(shape,model,{{0,0,0}}, {},o), high(shape,model,{{0,0,1}}, {},o);
        const auto info = low.info();
        check(info.embedding_nx==shape.nx && info.embedding_ny==shape.ny,"unextended grid size");
        const auto a = low.generate(44), b = high.generate(44);
        for (std::size_t j=0; j<shape.ny; ++j) for (std::size_t i=0; i<shape.nx; ++i) {
            double lag = std::hypot((std::min)(i,shape.nx-i),(std::min)(j,shape.ny-j));
            near(b[j*shape.nx+i]-a[j*shape.nx+i],lag ? .9*std::pow(.05,lag/3.) : 1.,
                 1.e-10,"periodic FFT correction");
        }
    }
    // Check an odd, rotated FFT against a known unwrapped lag, and exercise
    // both worker buffers on a larger non-power-of-two grid.
    const Grid odd{7,5,0,0,1,1};
    const Covariance rotated{.5,{{Kernel::spherical,.5,3.,1.,45.}}};
    const auto lo = Simulator(odd,rotated,{{0,0,0}}, {},o).generate(21);
    const auto hi = Simulator(odd,rotated,{{0,0,1}}, {},o).generate(21);
    const double r = std::sqrt(2.)/3.;
    near(hi[8]-lo[8],.5*(1.-r)*(1.-r)*(1.+.5*r),1.e-10,"odd rotated covariance");
    near(hi[13]-lo[13],0.,1.e-10,"opposite periodic diagonal");
    const Grid big{193,173,0,0,1,1};
    Options serial = o;
    serial.max_embedding_nodes = big.nx*big.ny;
    Options parallel = serial;
    parallel.fft_threads = 2;
    check(Simulator(big,model,{}, {},serial).generate(45) ==
          Simulator(big,model,{}, {},parallel).generate(45),"threaded Bluestein reproducibility");

    // A long range cannot force extension when the requested factor is zero.
    const Simulator periodic(grid,{0.,{{Kernel::gaussian,1.,100.,100.}}},{{1.5,0,4}}, {},o);
    const auto z = periodic.generate(43);
    near((z[1]+z[2])/2.,4.,1.e-10,"periodic long range hard data");
    for (double bad : {-1.,std::numeric_limits<double>::quiet_NaN(),1.e100}) {
        o.simulation_extent_factor = bad;
        must_throw([&]{ Simulator sim(grid,model,{}, {},o); },"invalid padding");
    }
    o = zero_mean();
    o.max_neighbors = 0;
    must_throw([&]{ Simulator sim(grid,model,{}, {},o); },"empty search");
    o = zero_mean();
    o.kriging = static_cast<Kriging>(-1);
    must_throw([&]{ Simulator sim(grid,model,{}, {},o); },"invalid kriging");
    o = zero_mean();
    o.search_mode = static_cast<SearchMode>(-1);
    must_throw([&]{ Simulator sim(grid,model,{}, {},o); },"invalid search mode");
}

void distribution_modes() {
    const Grid grid{9,3,0,0,1,1};
    const Covariance white{9.,{}};
    const std::vector<Point> picks{{0,0,10},{0,0,10},{2,0,10},{5,0,16}};
    const auto stats = estimate_statistics(grid,picks);
    near(stats.mean,12.,1.e-14,"mean of unique locations");
    near(stats.standard_deviation,std::sqrt(8.),1.e-14,"population standard deviation");
    check(stats.minimum == 10. && stats.maximum == 16., "observed extrema");
    const auto raw = Simulator(grid,{1.,{}}, {}, {}, zero_mean()).generate(77);
    Options o;
    o.distribution = Distribution::normal;
    o.mean = 17.;
    o.standard_deviation = 4.;
    const auto normal = Simulator(grid,white,{}, {},o).generate(77);
    for (std::size_t i=0; i<raw.size(); ++i)
        near(normal[i],17.+4.*raw[i],1.e-12,"normal SD independent of sill");
    o.estimate_normal = true;
    const auto fitted = Simulator(grid,white,picks,{},o).generate(77);
    near(fitted[1],12.+std::sqrt(8.)*raw[1],1.e-12,"automatic mean and SD");
    near(fitted[5],16.,1.e-12,"fitted hard data");
    for (double v : Simulator(grid,white,{{3,1,15}}, {},o).generate(77))
        near(v,15.,1.e-12,"constant normal");

    o.distribution = Distribution::empirical;
    const auto empirical = Simulator(grid,white,picks,{},o).generate(77);
    const auto cdf = [](double x) { return 0.5*std::erfc(-x/std::sqrt(2.)); };
    for (std::size_t i=0; i<raw.size(); ++i) {
        if (i==0 || i==2 || i==5) continue;
        // Tied ranks at 1/3, last sample at 5/6.
        near(empirical[i],10.+6.*std::clamp(2.*(cdf(raw[i])-1./3.),0.,1.),
             1.e-11,"empirical inverse ranks");
    }
    for (double v : Simulator(grid,white,{{3,1,15}}, {},o).generate(77))
        near(v,15.,1.e-12,"constant empirical");
    o.minimum = 50;
    o.maximum = 25;
    o.minimum_relative = o.maximum_relative = true;
    const auto expanded = Simulator(grid,white,picks,{},o).generate(77);
    for (std::size_t i=0; i<raw.size(); ++i) {
        if (i==0 || i==2 || i==5) continue;
        const double p = cdf(raw[i]);
        if (p < 1./3.) near(expanded[i],7.+9.*p,1.e-11,"lower expansion");
        if (p > 5./6.) near(expanded[i],16.+9.*(p-5./6.),1.e-11,"upper expansion");
    }

    o = zero_mean();
    o.distribution = Distribution::normal;
    o.minimum = -0.5;
    o.maximum = 1.;
    const auto bounded = Simulator(grid,white,{}, {},o).generate(77);
    for (std::size_t i=0; i<raw.size(); ++i) {
        near(cdf(bounded[i]),cdf(-.5)+cdf(raw[i])*(cdf(1.)-cdf(-.5)),1.e-12,"truncated CDF");
        check(bounded[i]>-.5 && bounded[i]<1., "truncation produced clipped values");
    }
    o.minimum = 9.;
    o.maximum.reset();
    for (double z : Simulator(grid,white,{}, {},o).generate(42))
        check(z >= 9. && std::isfinite(z), "one-sided normal tail");
}

void distribution_binding() {
    const Grid grid{8,4,0,0,1,1};
    const Covariance cov{.2,{{Kernel::exponential,.8,4,2,35}}};
    const std::vector<Point> points{{0,0,1},{.5,0,2},{1.5,0,3},{4.25,1.5,4},{7,3,6}};
    std::vector<double> trend;
    for (int j=0; j<4; ++j) for (int i=0; i<8; ++i) trend.push_back(100.+i+j);
    auto absolute = points;
    for (auto& p : absolute) p.value += 100.+p.x+p.y;
    near(estimate_statistics(grid,absolute,trend).mean,3.2,1.e-12,"trend statistics");
    for (auto mode : {Distribution::empirical,Distribution::normal}) {
        for (auto search : {SearchMode::global,SearchMode::local}) {
            Options o;
            o.distribution = mode;
            o.search_mode = search;
            o.kriging = Kriging::ordinary;
            o.max_neighbors = 2;
            o.estimate_normal = true;
            o.minimum = 1.;
            o.maximum = 6.;
            const Simulator sim(grid,cov,points,{},o), shifted(grid,cov,absolute,trend,o);
            for (std::uint64_t seed=0; seed<12; ++seed) {
                const auto f = sim.generate(seed), g = shifted.generate(seed);
                near(f[0],1.,1.e-10,"bounded lower endpoint");
                near((f[0]+f[1])/2.,2.,1.e-10,"bounded shared support");
                near((f[1]+f[2])/2.,3.,1.e-10,"bounded second edge");
                near((3.*f[12]+f[13]+3.*f[20]+f[21])/8.,4.,1.e-10,"bounded bilinear observation");
                for (std::size_t i=0; i<f.size(); ++i) {
                    check(f[i]>=1. && f[i]<=6., "physical bounds violated");
                    near(g[i]-trend[i],f[i],1.e-10,"back-transformed residuals");
                }
            }
        }
    }

    Options o;
    o.distribution = Distribution::empirical;
    must_throw([&]{ Simulator s(grid,cov,{}, {},o); },"missing empirical observations");
    must_throw([&]{ Simulator(grid,cov,{{.25,0,0},{.75,0,1}}, {},o).generate(0); },
               "incompatible off-grid bounds");
    o.distribution = Distribution::normal;
    o.estimate_normal = true;
    must_throw([&]{ Simulator s(grid,cov,{}, {},o); },"missing estimation observations");
    o.estimate_normal = false;
    o.standard_deviation = -1.;
    must_throw([&]{ Simulator s(grid,cov,{}, {},o); },"negative normal SD");
    o.standard_deviation = 0.;
    must_throw([&]{ Simulator s(grid,cov,points, {},o); },"constant normal conflict");
    o.standard_deviation = 1.;
    o.minimum = 2.;
    must_throw([&]{ Simulator s(grid,cov,points, {},o); },"excluded observation");
    o.maximum = 1.;
    must_throw([&]{ Simulator s(grid,cov,{}, {},o); },"inverted truncation");
    o.minimum_relative = true;
    must_throw([&]{ Simulator s(grid,cov,{}, {},o); },"relative bound requires observations");
}

void rounded_boundaries() {
    const Grid grid{8, 3, 1., -2., .1, .5};
    const double edge = std::fma(7., grid.dx, grid.x0);
    const double rounded = std::nextafter(edge, 2.);
    const std::vector<Point> points{{rounded, -2., 12.}, {edge, -2., 12.},
                                    {1., std::nextafter(-2., -3.), 14.}};
    Options o;
    o.max_control_points = 2;
    const Simulator sim(grid, {1., {}}, points, {}, o);
    check(sim.info().control_points == 2, "Дубли на границе не объединились");
    near(sim.generate(7)[7], 12., 1.e-12, "Округление правого края");
    near(estimate_statistics(grid, points, {}, o).mean, 13., 1.e-12, "Дубли в статистике");
    must_throw([&] { Simulator s(grid, {}, {{rounded, -2., 12.}, {edge, -2., 13.}}); },
               "Разные отметки в одном крайнем узле");
    must_throw([&] { Simulator s(grid, {}, {{edge + 1.e-8, -2., 10.}}); },
               "Точка за пределами сетки");
    const Grid big{3, 1, 1.e16, 0., 4., 1.};
    const auto v = Simulator(big, {1.,{}}, {{1.e16 + 2., 0., 5.}}).generate(7);
    near((v[0] + v[1]) / 2., 5., 1.e-12, "Привязка не должна поглощать половину шага");
}

void observation_adjoint() {
    // Один узел, ребро и центр ячейки. Общие узлы должны суммировать вклады.
    const Grid grid{3, 2, 10., 20., 2., 4.};
    const auto rows = detail::prepare_points(grid, {{10.,20.,0.}, {11.,20.,0.}, {11.,22.,0.}}, 3);
    const detail::ObservationOperator H{rows};
    const detail::Values x{1., 3., 9., 7., 13., 15.};
    const auto z = H.apply(x);
    near(z[0], 1., 0., "H в узле");
    near(z[1], 2., 0., "H на ребре");
    near(z[2], 6., 0., "H в центре ячейки");

    detail::Vector alpha(3);
    alpha << 2., -4., 8.;
    detail::Values result(x.size(), 1.);
    H.addTranspose(result, alpha);
    check(result == detail::Values{3., 1., 1., 3., 3., 1.}, "Накопление Hᵀ на общих узлах");
    near(z.dot(alpha), detail::as_vector(x).dot((detail::as_vector(result).array() - 1.).matrix()),
         1.e-13, "Сопряжённость H и Hᵀ");
}

void release_active_bound() {
    // x удовлетворяет H x = z. Сначала фиксируется третий узел, но при
    // восстановлении первого узла третий должен уйти с границы внутрь.
    const Grid grid{2, 2};
    Options o;
    o.minimum = 0.;
    o.maximum = 1.;
    o.distribution = Distribution::normal;
    for (bool mirror : {false, true}) {
        const auto value = [mirror](double v) { return mirror ? 1. - v : v; };
        const detail::Values z{value(.1875), value(.5625)};
        const auto rows = detail::prepare_points(grid, {{0., .25, z[0]}, {.5, .5, z[1]}}, 2);
        const detail::ScoreTransform transform(o, z);
        detail::Projection projection;
        projection.prepare(grid, rows, z, transform);
        detail::Values x{value(-.25), value(.5), value(1.5), value(.5)};
        projection.apply(rows, z, x, &transform);
        near(x[0], value(0.), 1.e-12, "Закреплённая граница");
        for (std::size_t i = 1; i < x.size(); ++i)
            near(x[i], value(.75), 1.e-12, "Освобождение активного узла");
    }
}

// Контрольные точки образуют один блок. На пороге смены решателя проверяем
// саму проекцию, включая составляющую поля, которую наблюдения не определяют.
void projection_across_threshold() {
    const Grid grid{12, 10};
    for (std::size_t n : {63, 64, 65, 81}) {
        std::vector<Point> samples;
        for (std::size_t i = 0; i < n; ++i)
            samples.push_back({double(i % 9) + 1.25, double(i / 9) + .35, 0.});
        const auto rows = detail::prepare_points(grid, samples, n);
        std::vector<double> expected(grid.nx * grid.ny);
        for (std::size_t i = 0; i < expected.size(); ++i) expected[i] = std::sin(i * .37);
        auto field = expected;
        std::vector<double> targets;
        // К допустимому полю прибавляем Hᵀ v. Проекция обязана убрать ровно эту поправку.
        for (const auto& row : rows) {
            targets.push_back(row.evaluate(expected));
            for (const auto& node : row)
                field[node.index] += node.weight * std::cos(row.x + 2. * row.y);
        }
        detail::Projection projection;
        projection.prepare(grid, rows, targets, std::nullopt);
        check(projection.largest_group() == n, "Размер связной группы");
        projection.apply(rows, targets, field);
        for (std::size_t i = 0; i < field.size(); ++i)
            near(field[i], expected[i], 1.e-12, "Ортогональная проекция поля");
    }
}

void sparse_constraints() {
    const Grid grid{9, 9};
    std::vector<Point> samples;
    // Заведомо допустимая поверхность. В двух углах по четыре узла на нижней границе.
    const auto value = [](int x, int y) {
        return ((x < 2 && y < 2) || (x >= 7 && y >= 7)) ? 0. : .45;
    };
    for (int y = 0; y < 8; ++y)
        for (int x = 0; x < 8; ++x) {
            const double z = (9.*value(x, y) + 3.*value(x+1, y) + 3.*value(x, y+1) + value(x+1, y+1)) / 16.;
            samples.push_back({x + .25, y + .25, z});
        }
    Options options;
    options.search_mode = SearchMode::local;
    options.max_neighbors = 6;
    options.kriging = Kriging::ordinary;
    options.distribution = Distribution::normal;
    options.mean = .5;
    options.minimum = 0.;
    options.maximum = 1.;
    const Simulator sim(grid, {1., {}}, samples, {}, options);
    check(sim.diagnostics().largest_group == 64, "Размер разреженной группы");
    const auto copy = sim;
    for (int seed = 0; seed < 4; ++seed) {
        const auto f = sim.generate(seed);
        check(f == copy.generate(seed), "Копия модели с разреженным разложением");
        for (double z : f) check(z >= 0. && z <= 1., "Выход за границы");
        for (const auto& p : samples) {
            const auto i = std::size_t(p.x) + grid.nx * std::size_t(p.y);
            near((9.*f[i] + 3.*f[i+1] + 3.*f[i+grid.nx] + f[i+grid.nx+1]) / 16.,
                 p.value, 1.e-9, "Интерполяция после ограничения значений");
        }
    }

    // Два почти совпадающих уравнения внутри большой группы.
    samples.push_back({.25 + 1.e-9, .25, 0.});
    must_throw([&] { Simulator bad(grid, {1., {}}, samples, {}, options); },
               "Почти зависимые строки разреженной матрицы");
}

void shared_boundary_nodes() {
    const Grid g{4, 3, 0., 0., 100., 100.};
    const Covariance cov{.2, {{Kernel::spherical, .8, 200., 200.}}};
    for (auto mode : {SearchMode::global, SearchMode::local})
    for (auto law : {Distribution::empirical, Distribution::normal})
    for (bool upper : {false, true}) {
        const double fixed = upper ? 200. : 100.;
        const std::vector<Point> points{{50., 100., fixed}, {101., 100., upper ? 199.5 : 100.5},
                                        {300., 100., 300. - fixed}};
        Options o;
        o.distribution = law;
        o.search_mode = mode;
        o.max_neighbors = 2;
        if (law == Distribution::normal) {
            o.minimum = 100.; o.maximum = 200.; o.mean = 150.; o.standard_deviation = 25.;
        }
        const Simulator sim(g, cov, points, {}, o);
        for (int seed = 0; seed < 20; ++seed) {
            const auto v = sim.generate(seed);
            near(v[4], fixed, 1.e-10, "Первая опора на границе");
            near(v[5], fixed, 1.e-10, "Общая опора на границе");
            near(v[6], 150., 1.e-9, "Малый вес свободного узла");
            near(v[7], 300. - fixed, 1.e-10, "Независимый крайний узел");
        }
    }
}

void optimized_embedding_and_cache() {
    Options o = zero_mean();
    o.optimize_fft_size = true;
    const Grid grid{23, 12, 0., 0., 1., 1.};
    const Covariance model{.2, {{Kernel::exponential, .8, 4., 2., 35.}}};
    o.max_embedding_nodes = 45 * 24;
    const auto size = Simulator(grid, model, {}, {}, o).info();
    check(size.embedding_nx == 45 && size.embedding_ny == 24, "Подбор размера БПФ");
    const Grid line{1024, 1, 0., 0., 1., 1.};
    const auto sphere = Simulator(line, {.2, {{Kernel::spherical, .8, 24., 24.}}}, {}, {}, o).info();
    check(sphere.embedding_nx == 1080 && sphere.embedding_ny == 1, "Запас для сферической модели");
    o.max_embedding_nodes--;
    must_throw([&]{ Simulator s(grid, model, {}, {}, o); }, "Превышение лимита при подборе БПФ");
    o.max_embedding_nodes = 10000;
    o.simulation_extent_factor = 0.;
    const auto periodic = Simulator(grid, model, {}, {}, o).info();
    check(periodic.embedding_nx == grid.nx && periodic.embedding_ny == grid.ny, "Периодическая сетка");
    o.simulation_extent_factor = 1.;
    const auto low = Simulator(grid, model, {{0,0,0}}, {}, o).generate(42);
    const auto high = Simulator(grid, model, {{0,0,1}}, {}, o).generate(42);
    const double angle = 35. * std::acos(-1.) / 180.;
    const double r = std::hypot((std::sin(angle) + std::cos(angle)) / 4.,
                                (std::cos(angle) - std::sin(angle)) / 2.);
    near(high[grid.nx+1] - low[grid.nx+1], .8 * std::pow(.05, r), 1.e-11, "Ковариация после подбора БПФ");
    const std::vector<Point> p{{0.,0.,1.},{.5,0.,2.},{4.25,2.5,4.},{5.,6.,3.},{21.,10.,5.}};
    o.search_mode = SearchMode::local;
    for (auto kriging : {Kriging::ordinary, Kriging::simple})
    for (bool approximate : {true, false})
    for (auto count : {1u, 3u, 5u}) {
        o.kriging = kriging;
        o.approximate_search = approximate;
        o.max_neighbors = count;
        o.cache_local_weights = false;
        const Simulator original(grid, model, p, {}, o);
        o.cache_local_weights = true;
        const Simulator cached(grid, model, p, {}, o);
        for (int seed : {1, 22, 345}) {
            const auto a = original.generate(seed), b = cached.generate(seed);
            check(b == cached.generate(seed), "Повторяемость реализации с кэшем");
            for (std::size_t i = 0; i < a.size(); ++i)
                near(a[i], b[i], 1.e-11, "Кэш изменил локальную поправку");
        }
    }
}

void check_invalid() {
    const Grid grid{5,4,0,0,1,1};
    const Covariance model{1.,{}};
    const auto o = zero_mean();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    must_throw([&]{ Simulator s({0,4,0,0,1,1},model,{}, {},o); },"empty axis");
    must_throw([&]{ Simulator s({5,4,0,0,0,1},model,{}, {},o); },"zero spacing");
    must_throw([&]{ Simulator s(grid,model,{{4.1,1,3}}, {},o); },"point outside grid");
    must_throw([&]{ Simulator s(grid,model,{{2,0,3},{2,0,4}}, {},o); },"conflicting points");
    must_throw([&]{ Simulator s(grid,model,{{2,0,nan}}, {},o); },"nonfinite height");
    must_throw([&]{ Simulator s(grid,model,{}, {3},o); },"short trend grid");
    std::vector<double> trend(grid.nx * grid.ny, 1.);
    trend.back() = nan;
    must_throw([&]{ Simulator s(grid,model,{{0,0,3}},trend,o); }, "invalid trend outside observations");
    must_throw([&]{ estimate_statistics(grid,{{0,0,3}},trend,o); }, "statistics accepted an invalid trend");
    must_throw([&]{ Simulator s(grid,{-1.,{}},{}, {},o); },"negative nugget");
    Options limited = o;
    limited.max_control_points = 1;
    must_throw([&]{ Simulator s(grid,model,{{0,0,2},{1,0,4}}, {},limited); },"control limit");
    limited = o;
    limited.max_embedding_nodes = 2;
    must_throw([&]{ Simulator s(grid,model,{}, {},limited); },"embedding limit");
    must_throw([&]{ Simulator s(grid,model,{{0,0,2},{1,0,4},{0.5,0,3}}, {},o); },
               "linearly dependent hard data");
}

// Самородок входит в дисперсию узла, но не в связь разных узлов.
void practical_range() {
    const Grid grid{5, 3, 0., 0., 1., 1.};
    for (auto kernel : {Kernel::exponential, Kernel::gaussian, Kernel::matern32, Kernel::spherical}) {
        const Covariance covariance{1., {{kernel, 3., 4., 2., 90.}}};
        const detail::Model model(grid, covariance);
        const double expected = kernel == Kernel::spherical ? 0. : 0.05 * 3. / 4.;
        near(model.correlation(4, 0), expected, 1.e-14, "Дальность по главной оси");
        near(model.correlation(0, 2), expected, 1.e-14, "Дальность по малой оси");
    }
}

void projected_coordinates_and_long_ranges() {
    const Grid projected{5,1,1.e16,0,3,1};
    const double node_x = std::fma(1., projected.dx, projected.x0);
    const Simulator one(projected, {1.,{}}, {{node_x,0,17}}, {}, zero_mean());
    near(one.generate(82)[1], 17., 1.e-10, "exact node at large map origin");

    const Grid square{4,4,0,0,1,1};
    Options bounded = zero_mean();
    bounded.max_embedding_nodes = 128;
    const Simulator narrow(square, {0., {{Kernel::gaussian,1.,3.,0.01,0}}}, {}, {}, bounded);
    check(narrow.info().embedding_nx == 8 && narrow.info().embedding_ny == 16,
          "anisotropic embedding must fit its memory budget");
    bounded.max_embedding_nodes = 64;
    must_throw([&]{ Simulator s(square, {0., {{Kernel::gaussian,1.,3.,0.01,0}}}, {}, {}, bounded); },
               "materially negative spectrum with insufficient padding");

    const Covariance nested{0.2, {{Kernel::gaussian, 0.3, 2, 1, 0},
                                   {Kernel::matern32, 0.5, 4, 2, 90}}};
    const Simulator low(square, nested, {{0,0,1}}, {}, zero_mean());
    const Simulator high(square, nested, {{0,0,2}}, {}, zero_mean());
    const auto a = low.generate(51), b = high.generate(51);
    constexpr double matern32_range_factor = 4.743864518390578;
    const double v = matern32_range_factor / 4.;
    near(b[1] - a[1], 0.3*0.05 + 0.5*(1.+v)*std::exp(-v), 1.e-12,
         "nested Gaussian and Matern kriging response");
}

void bounded_groups() {
    const Grid grid{3, 3, 0., 0., 100., 100.};
    const Covariance model{.2, {{Kernel::spherical, .8, 200., 200.}}};
    for (auto mode : {SearchMode::global, SearchMode::local})
    for (auto distribution : {Distribution::normal, Distribution::empirical}) {
        Options o;
        o.distribution = distribution;
        o.search_mode = mode;
        o.max_neighbors = 1;
        o.minimum = 100.; o.maximum = 200.; o.mean = 150.; o.standard_deviation = 25.;
        std::vector<Point> pts{{50., 100., 150.}, {101., 100., 100.1}};
        if (distribution == Distribution::empirical) {
            pts.push_back({0., 0., 100.});
            pts.push_back({200., 200., 200.});
        }
        const Simulator sim(grid, model, pts, {}, o);
        for (int seed = 0; seed < 100; ++seed) {
            const auto v = sim.generate(seed);
            for (double z : v) check(z >= 100. && z <= 200., "Нарушена граница группы");
            near(.5 * (v[3] + v[4]), 150., 1.e-9, "Общая опора");
            near(.99 * v[4] + .01 * v[5], 100.1, 1.e-9, "Опора с малым весом");
        }
        must_throw([&]{ Simulator bad(grid, model, {{20.,0.,105.},{80.,0.,195.}}, {}, o); },
                   "Несовместимая группа должна отклоняться при подготовке");
    }
}

void regression_tails() {
    Options o;
    o.mean = 0.; o.minimum = 0.; o.distribution = Distribution::normal;
    const Covariance cov{0., {{Kernel::gaussian, 1., 15., 15.}}};
    const Grid g{17,17,0.,0.,1.,1.};
    const Simulator sim(g, cov, {{0.,8.,.25}, {1.,8.,2.}}, {}, o);
    const auto v = sim.generate(42);
    // Воспроизводим баллы той же реализации независимо от обратного преобразования.
    const gaussian_surface::marginal::ScoreTransform score(o, {});
    const auto u = Simulator(g, cov, {{0.,8.,score.forward(.25)}, {1.,8.,score.forward(2.)}},
                             {}, zero_mean()).generate(42);
    for (std::size_t i = 0; i < u.size(); ++i) {
        if (u[i] > 4.)
            near(std::erfc(v[i] / std::sqrt(2.)) / std::erfc(u[i] / std::sqrt(2.)), .5, 1.e-10,
                 "Правый хвост усечённого распределения");
        else near(std::erf(v[i] / std::sqrt(2.)), .5 * std::erfc(-u[i] / std::sqrt(2.)), 1.e-12,
                  "Обратное преобразование");
    }
    const auto exact = Simulator({3,1,0.,0.,1.,1.}, {1.e34,{}}, {{0.,0.,1.}}, {}, zero_mean()).generate(42);
    check(exact[0] == 1., "Потеря точной отметки на большом масштабе");
}

void output_and_progress() {
    const Grid grid{16, 16};
    const Covariance model{.1, {{Kernel::spherical, .9, 4., 4.}}};
    const Simulator sim(grid, model, {{2.5, 3., 1.}}, {}, zero_mean());
    Workspace work;
    std::vector<double> out(1);
    out.reserve(grid.nx * grid.ny);
    const auto* storage = out.data();
    for (std::uint64_t seed : {17u, 42u}) {
        sim.generate(seed, out, work);
        check(out.data() == storage && out == sim.generate(seed), "Буфер GRFS с Workspace");
        out.clear();
        sim.generate(seed, out);
        check(out.data() == storage && out == sim.generate(seed, work), "Буфер GRFS без Workspace");
    }

    // После исключения повторно используем и поле, и рабочие буферы FFT.
    struct Cancelled {};
    work.progress = [](int percent) {
        if (percent > 0 && percent < 100) throw Cancelled{};
    };
    try {
        sim.generate(73, out, work);
        throw std::runtime_error("GRFS не прервался на промежуточном шаге");
    } catch (const Cancelled&) {}
    int last = -1;
    work.progress = [&](int percent) {
        check((last < 0 ? percent == 0 : percent >= last) && percent <= 100, "Неверный прогресс GRFS");
        last = percent;
    };
    sim.generate(73, out, work);
    check(last == 100 && out.data() == storage && out == sim.generate(73), "Повтор GRFS после остановки");
    work.progress = {};
    must_throw([&]{ sim.generate(73, work.rows, work); }, "GRFS принял Workspace::rows как out");
}

void fft_and_local_controls() {
    Options o = zero_mean();
    o.max_embedding_nodes = 65536;
    o.optimize_fft_size = true;
    const Simulator fft({96,96,0.,0.,1.,1.}, {0.,{{Kernel::gaussian,1.,38.4,38.4}}}, {}, {}, o);
    check(fft.info().embedding_nx * fft.info().embedding_ny <= o.max_embedding_nodes, "Лимит сетки");
    check(fft.diagnostics().fft_fallback, "Пропущена обычная сетка FFT");

    const Grid g{17,17,0.,0.,1.,1.};
    const Covariance c{0.,{{Kernel::spherical,1.,20.,1.,0.}}};
    std::vector<Point> pts;
    for (double x : {6.,7.,9.,10.})
        for (double y : {7.,8.,9.}) pts.push_back({x,y,0.});
    pts.push_back({8.,11.,0.});
    o.search_mode = SearchMode::local;
    o.search_structure = 0;
    const double center = Simulator(g,c,pts,{},o).generate(42)[144];
    pts.back().value = 10.;
    const auto local = Simulator(g,c,pts,{},o).generate(42);
    near(local[144] - center, 7.766875, 1.e-10, "Поиск по осям ковариации");
    o.cache_local_weights = true;
    o.max_cache_bytes = cache_size_bytes(g,pts.size(),o);
    check(o.max_cache_bytes == 289 * 12 * 10, "Размер кэша с короткими индексами");
    const Simulator cached(g,c,pts,{},o);
    check(cached.diagnostics().cache_bytes == o.max_cache_bytes, "Оценка кэша");
    check(cached.diagnostics().correction == Correction::cached, "Режим кэша");
    Workspace work;
    const auto cached_field = cached.generate(42,work);
    for (std::size_t i = 0; i < local.size(); ++i) near(cached_field[i],local[i],1.e-10,"Веса кэша");
    check(cached.generate(43,work) == cached.generate(43), "Повторное использование буферов");
    --o.max_cache_bytes;
    must_throw([&]{ Simulator bad(g,c,pts,{},o); }, "Лимит кэша");
    o.max_neighbors = pts.size();
    check(Simulator(g,c,pts,{},o).diagnostics().cache_bytes == 0, "Переход к глобальному кригингу");
    o.search_structure = 1;
    must_throw([&]{ Simulator bad(g,c,pts,{},o); }, "Неверная структура поиска");
    o = zero_mean();
    o.distribution = Distribution::normal;
    o.standard_deviation = 0.;
    const Simulator flat(g,c,{},std::vector<double>(289, 3.),o);
    check(flat.generate(3) == std::vector<double>(289,3.) && !flat.info().embedding_nx, "Постоянные остатки");
    const double limit = (std::numeric_limits<double>::max)();
    o.mean = limit;
    const Simulator with_trend({2, 1}, c, {}, {0., limit}, o);
    must_throw([&] { with_trend.generate(3); }, "Переполнение при добавлении непостоянного тренда");
}

} // namespace

int main() {
    try {
        bounded_groups();
        regression_tails();
        output_and_progress();
        fft_and_local_controls();
        white_noise_off_grid();
        rotated_exponential_joint_law();
        compact_rotated_field();
        geometry_trend_and_seeds();
        kriging_and_neighborhoods();
        neighbor_search_accuracy();
        rotated_periodic_kernel();
        simulation_extent();
        distribution_modes();
        distribution_binding();
        rounded_boundaries();
        shared_boundary_nodes();
        observation_adjoint();
        release_active_bound();
        projection_across_threshold();
        sparse_constraints();
        optimized_embedding_and_cache();
        check_invalid();
        practical_range();
        projected_coordinates_and_long_ranges();
        std::cout << "Surface GRFS checks passed\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
