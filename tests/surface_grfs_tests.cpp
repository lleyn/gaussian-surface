#include "gaussian_surface/surface_grfs.hpp"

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
        return 1.6 * std::exp(-std::log(20.) * std::hypot(major, minor));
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
    const double v = 4.743864518390578 / 4.;
    near(b[1] - a[1], 0.3/20. + 0.5*(1.+v)*std::exp(-v), 1.e-12,
         "nested Gaussian and Matern kriging response");
}
} // namespace

int main() {
    try {
        white_noise_off_grid();
        rotated_exponential_joint_law();
        compact_rotated_field();
        geometry_trend_and_seeds();
        check_invalid();
        projected_coordinates_and_long_ranges();
        std::cout << "Surface GRFS checks passed\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
