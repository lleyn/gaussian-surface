#include <gaussian_surface/simulator.h>

#include <Eigen/Cholesky>
#include <Eigen/Core>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <future>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace gaussian_surface;

void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

void near(double actual, double expected, double tolerance, const std::string& message) {
    require(std::isfinite(actual) && std::abs(actual - expected) <= tolerance,
            message + ": actual=" + std::to_string(actual) +
            ", expected=" + std::to_string(expected));
}

template<class Function>
void rejects(Function&& action, const std::string& message) {
    try { action(); }
    catch (const std::exception&) { return; }
    throw std::runtime_error(message + ": no exception");
}

Surface grid(std::size_t nx = 6, std::size_t ny = 5) {
    Surface s;
    s.nx = nx;
    s.ny = ny;
    s.minx = s.miny = 0;
    s.maxx = qreal(nx - 1);
    s.maxy = qreal(ny - 1);
    s.grid.assign(nx * ny, 0);
    return s;
}

// Independent interpolation of the actual returned grid, including its borders.
double at(const Surface& s, double x, double y) {
    const double u = (x - s.minx) * double(s.nx - 1) / (s.maxx - s.minx);
    const double v = (y - s.miny) * double(s.ny - 1) / (s.maxy - s.miny);
    const auto ix = std::min(std::size_t(u), s.nx - 2);
    const auto iy = std::min(std::size_t(v), s.ny - 2);
    const double a = u - double(ix), b = v - double(iy);
    const std::size_t i = iy * s.nx + ix;
    return (1 - b) * ((1 - a) * s.grid[i] + a * s.grid[i + 1]) +
           b * ((1 - a) * s.grid[i + s.nx] + a * s.grid[i + s.nx + 1]);
}

void honors(const Surface& result, const std::vector<Point>& points) {
    for (const auto& p : points)
        near(at(result, p.x, p.y), p.value, 2e-6, "physical bilinear hard value");
    for (const auto value : result.grid)
        require(std::isfinite(double(value)), "finite returned grid");
}

VariogramParameters variogram() {
    VariogramParameters v;
    v.majorRange = 2.5;
    v.minorRange = 1.8;
    v.azimuthDegrees = 27;
    v.nugget = 0.02;
    return v;
}

SimulationSettings normalSettings(SimulationMethod method) {
    SimulationSettings s;
    s.method = method;
    s.distribution.type = DistributionType::Normal;
    return s;
}

std::vector<Point> controls() {
    return {{0, 0, 10, 1}, {5, 0, 18, 1}, {0, 4, 16, 1},
            {5, 4, 29, 1}, {2.3, 1.4, 20, 1}};
}

void dataOnlyAndDatum() {
    for (const auto method : {SimulationMethod::SequentialGaussian, SimulationMethod::Spectral}) {
        for (const auto distribution : {DistributionType::Normal, DistributionType::Empirical}) {
            auto settings = normalSettings(method);
            settings.distribution.type = distribution;
            if (distribution == DistributionType::Empirical) {
                settings.distribution.minimum = 0;
                settings.distribution.maximum = 40;
            }
            auto base = grid();
            const auto points = controls();
            const auto original = Simulator(base, points, variogram(), settings).generate(41);
            std::fill(base.grid.begin(), base.grid.end(), qreal(9999));
            const auto ignoredBase = Simulator(base, points, variogram(), settings).generate(41);
            require(original.grid == ignoredBase.grid, "PointsOnly ignores base node values");
            auto shiftedPoints = points;
            for (auto& p : shiftedPoints) p.value += 2700;
            if (settings.distribution.minimum) *settings.distribution.minimum += 2700;
            if (settings.distribution.maximum) *settings.distribution.maximum += 2700;
            const auto shifted = Simulator(base, shiftedPoints, variogram(), settings).generate(41);
            for (std::size_t i = 0; i < original.grid.size(); ++i)
                near(shifted.grid[i] - original.grid[i], 2700, 2e-6, "datum shift invariance");
            honors(original, points);
            honors(shifted, shiftedPoints);
        }
    }
}

void hardControlsAndBounds() {
    for (const auto method : {SimulationMethod::SequentialGaussian, SimulationMethod::Spectral}) {
        for (const auto distribution : {DistributionType::Normal, DistributionType::Empirical}) {
            auto settings = normalSettings(method);
            settings.distribution.type = distribution;
            settings.distribution.minimum = 0;
            settings.distribution.maximum = 32;
            settings.distribution.estimateNormal = false;
            settings.distribution.mean = 16;
            settings.distribution.standardDeviation = 5;
            const auto points = controls();
            const Simulator simulator(grid(), points, variogram(), settings);
            for (std::uint64_t seed : {8, 41, 300}) {
                GenerationInfo info;
                const auto result = simulator.generate(seed, &info);
                honors(result, points);
                for (const auto value : result.grid)
                    require(value >= -1e-8 && value <= 32 + 1e-8, "output remains within bounds");
                require(std::isfinite(info.maximumBindingCorrection) &&
                            info.maximumBindingCorrection >= 0,
                        "finite nonnegative correction diagnostic");
                require(info.maximumPointError <= 2e-6, "hard-value error diagnostic");
            }
        }
    }
    // Both targets are in range, yet the first forces every node to zero.
    // The second would then have to be zero, so the joint system is infeasible.
    auto settings = normalSettings(SimulationMethod::SequentialGaussian);
    settings.distribution.minimum = 0;
    settings.distribution.maximum = 1;
    const std::vector<Point> incompatible{{0.5, 0.5, 0, 1}, {0.25, 0.25, 0.5, 1}};
    rejects([&] { Simulator(grid(2, 2), incompatible, variogram(), settings).generate(9); },
            "infeasible bounded bilinear constraints");
}

void baseResiduals() {
    auto base = grid();
    for (std::size_t y = 0; y < base.ny; ++y)
        for (std::size_t x = 0; x < base.nx; ++x)
            base.grid[y * base.nx + x] = qreal(2700 + 2 * double(x) - 3 * double(y));
    const std::vector<Point> points{{0, 0, 2698, 1}, {5, 4, 2700, 1},
                                    {2.3, 1.4, 2701.4, 1}};
    for (const auto method : {SimulationMethod::SequentialGaussian, SimulationMethod::Spectral}) {
        for (const auto distribution : {DistributionType::Normal, DistributionType::Empirical}) {
            auto settings = normalSettings(method);
            settings.input = InputMode::BaseResiduals;
            settings.distribution.type = distribution;
            settings.distribution.minimum = -4;
            settings.distribution.maximum = 4;
            const auto result = Simulator(base, points, variogram(), settings).generate(17);
            honors(result, points);
            for (std::size_t i = 0; i < result.grid.size(); ++i)
                require(result.grid[i] - base.grid[i] >= -4 - 1e-7 &&
                            result.grid[i] - base.grid[i] <= 4 + 1e-7,
                        "residual bounds refer to residuals, not elevations");
        }
    }
}

void seedsAndThreads() {
    for (const auto method : {SimulationMethod::SequentialGaussian, SimulationMethod::Spectral}) {
        auto settings = normalSettings(method);
        settings.seed = 734;
        const Simulator simulator(grid(), controls(), variogram(), settings);
        const auto first = simulator.generate();
        require(first.grid == simulator.generate(settings.seed).grid, "stored seed overload");
        require(first.grid == simulator.generate().grid, "repeat seed reproducibility");
        require(first.grid != simulator.generate(735).grid, "distinct seeds give distinct draws");
        std::vector<std::future<Surface>> tasks;
        for (std::uint64_t seed = 60; seed < 64; ++seed)
            tasks.emplace_back(std::async(std::launch::async,
                                          [&simulator, seed] { return simulator.generate(seed); }));
        for (std::size_t i = 0; i < tasks.size(); ++i)
            require(tasks[i].get().grid == simulator.generate(60 + i).grid,
                    "concurrent calls reproduce serial result");
    }
}

void relativeWeights() {
    for (const auto method : {SimulationMethod::SequentialGaussian, SimulationMethod::Spectral}) {
        auto points = controls();
        points[0].weight = 0.5;
        points[1].weight = 2;
        points[2].weight = 0;
        points[3].weight = 3;
        const auto settings = normalSettings(method);
        const auto weighted = Simulator(grid(), points, variogram(), settings).generate(53);
        honors(weighted, points); // Includes the zero-weight control.
        for (auto& point : points) point.weight *= 100;
        const auto scaled = Simulator(grid(), points, variogram(), settings).generate(53);
        for (std::size_t i = 0; i < weighted.grid.size(); ++i)
            near(scaled.grid[i], weighted.grid[i], 2e-7, "common weight scaling invariant");
        const auto equal = Simulator(grid(), controls(), variogram(), settings).generate(53);
        double difference = 0;
        for (std::size_t i = 0; i < weighted.grid.size(); ++i)
            difference = std::max(difference, std::abs(double(weighted.grid[i] - equal.grid[i])));
        require(difference > 1e-5, "relative weights affect the mean shape");
    }
}

void searchAndMultigrid() {
    auto settings = normalSettings(SimulationMethod::SequentialGaussian);
    settings.search.mode = SearchMode::Separate;
    settings.search.maxData = 4;
    settings.search.maxSimulated = 6;
    for (const bool multigrid : {false, true}) {
        settings.search.multigrid = multigrid;
        settings.search.refinements = 3;
        const auto result = Simulator(grid(), controls(), variogram(), settings).generate(43);
        honors(result, controls());
    }
    settings.search.radiusMultiplier = 0.001;
    settings.search.minData = 1;
    rejects([&] { Simulator(grid(), controls(), variogram(), settings).generate(43); },
            "separate search rejects insufficient original data");

    settings.search = SearchSettings{};
    settings.kriging = KrigingType::Ordinary;
    honors(Simulator(grid(), controls(), variogram(), settings).generate(2), controls());
}

void validation() {
    const auto base = grid();
    const auto points = controls();
    const auto good = variogram();
    const auto normal = normalSettings(SimulationMethod::SequentialGaussian);
    auto bad = good;
    bad.nugget = bad.totalSill + 1;
    rejects([&] { Simulator(base, points, bad, normal); }, "nugget exceeds sill");
    bad = good;
    bad.minorRange = 0;
    rejects([&] { Simulator(base, points, bad, normal); }, "nonpositive range");
    bad = good;
    bad.totalSill = std::numeric_limits<double>::quiet_NaN();
    rejects([&] { Simulator(base, points, bad, normal); }, "nonfinite sill");
    auto invalid = normal;
    invalid.distribution.estimateNormal = false;
    invalid.distribution.standardDeviation = -1;
    rejects([&] { Simulator(base, points, good, invalid); }, "negative physical SD");
    invalid = normal;
    invalid.distribution.minimum = 32;
    invalid.distribution.maximum = 0;
    rejects([&] { Simulator(base, points, good, invalid); }, "reversed output bounds");
    invalid = normal;
    invalid.distribution.maximum = 15;
    rejects([&] { Simulator(base, points, good, invalid).generate(2); }, "point outside output bounds");
    invalid = normal;
    invalid.search.maxCombined = 0;
    rejects([&] { Simulator(base, points, good, invalid); }, "empty neighbor cap");
    invalid = normal;
    invalid.search.radiusMultiplier = 0;
    rejects([&] { Simulator(base, points, good, invalid); }, "empty search radius");
    Limits limits;
    limits.maxGridNodes = 5;
    rejects([&] { Simulator(base, points, good, normal, limits); }, "grid node limit");
    invalid = normal;
    invalid.method = SimulationMethod::Spectral;
    invalid.kriging = KrigingType::Ordinary;
    rejects([&] { Simulator(base, points, good, invalid); }, "unsupported spectral ordinary kriging");
}

void degenerateDistributions() {
    for (const auto method : {SimulationMethod::SequentialGaussian, SimulationMethod::Spectral}) {
        auto settings = normalSettings(method);
        const auto checkConstant = [&](const SimulationSettings& options, const std::vector<Point>& points) {
            const Simulator simulator(grid(), points, variogram(), options);
            for (const auto seed : {1, 983}) {
                const auto result = simulator.generate(std::uint64_t(seed));
                honors(result, points);
                for (const auto value : result.grid)
                    near(value, 2700, 1e-8, "degenerate distribution remains constant");
            }
        };
        checkConstant(settings, {{2.3, 1.4, 2700, 1}}); // Estimated SD is zero.
        settings.distribution.type = DistributionType::Empirical;
        checkConstant(settings, {{0, 0, 2700, 1}, {2.3, 1.4, 2700, 1}, {5, 4, 2700, 1}});
        settings.distribution.type = DistributionType::Normal;
        settings.distribution.estimateNormal = false;
        settings.distribution.mean = 2700;
        settings.distribution.standardDeviation = 0;
        checkConstant(settings, {});
        checkConstant(settings, {{2.3, 1.4, 2700, 1}});
        rejects([&] { Simulator(grid(), {{2.3, 1.4, 2701, 1}}, variogram(), settings); },
                "constant Normal cannot honor a different target");
        settings.distribution.type = DistributionType::Empirical;
        rejects([&] { Simulator(grid(), {}, variogram(), settings); }, "empirical needs data");
        settings.distribution.type = DistributionType::Normal;
        settings.distribution.estimateNormal = true;
        rejects([&] { Simulator(grid(), {}, variogram(), settings); }, "estimated Normal needs data");
    }
}

void manualNormalPureNugget() {
    // sqrt(3)^2 rounds below 3 on IEEE double: valid pure nugget must still pass.
    VariogramParameters covariance;
    covariance.totalSill = covariance.nugget = 3;
    covariance.majorRange = covariance.minorRange = 2;
    constexpr std::size_t draws = 4000;
    for (const auto method : {SimulationMethod::SequentialGaussian, SimulationMethod::Spectral}) {
        auto settings = normalSettings(method);
        settings.distribution.estimateNormal = false;
        settings.distribution.mean = 2700;
        settings.distribution.standardDeviation = 2;
        settings.search.multigrid = false;
        const Simulator simulator(grid(3, 2), {}, covariance, settings);
        double sum = 0, squares = 0, cross = 0;
        for (std::size_t draw = 0; draw < draws; ++draw) {
            const auto result = simulator.generate(20000 + draw);
            for (const auto value : result.grid) {
                const double centered = value - 2700;
                sum += centered;
                squares += centered * centered;
            }
            cross += (result.grid[0] - 2700) * (result.grid[1] - 2700);
        }
        const double count = double(draws * 6);
        near(sum / count, 0, 0.11, "manual no-data Normal mean");
        near(squares / count, 12, 0.5, "pure nugget variance equals SD squared times sill");
        near(cross / double(draws), 0, 0.8, "pure nugget spatial independence");
    }
}

void largeOriginBoundary() {
    auto base = grid();
    base.minx = 1e12;
    base.maxx = base.minx + 0.625;
    base.miny = -1e12;
    base.maxy = base.miny + 0.5;
    const std::vector<Point> points{
        {std::nextafter(base.maxx, base.minx), base.miny + 0.19, 2710, 1},
        {base.minx + 0.17, base.miny + 0.16, 2690, 1},
        {base.minx + 0.32, base.maxy, 2700, 1}
    };
    auto covariance = variogram();
    covariance.majorRange = 0.5;
    covariance.minorRange = 0.3;
    for (const auto method : {SimulationMethod::SequentialGaussian, SimulationMethod::Spectral}) {
        for (const auto type : {DistributionType::Normal, DistributionType::Empirical}) {
            auto settings = normalSettings(method);
            settings.distribution.type = type;
            settings.distribution.minimum = 2600;
            settings.distribution.maximum = 2800;
            const auto result = Simulator(base, points, covariance, settings).generate(21);
            honors(result, points);
            require(result.minx == base.minx && result.maxx == base.maxx &&
                        result.miny == base.miny && result.maxy == base.maxy,
                    "large-origin geometry preserved");
        }
    }
}

void empiricalOffGridExtrema() {
    const auto base = grid(4, 3);
    const std::vector<Point> points{{0.01, 0.01, 10, 1}, {2.99, 1.99, 20, 1}};
    for (const auto method : {SimulationMethod::SequentialGaussian, SimulationMethod::Spectral}) {
        SimulationSettings settings;
        settings.method = method;
        const Simulator simulator(base, points, variogram(), settings);
        for (const std::uint64_t seed : {1, 21, 107}) {
            const auto result = simulator.generate(seed);
            honors(result, points);
            for (const auto value : result.grid)
                require(value >= 10 - 1e-8 && value <= 20 + 1e-8, "empirical observed bounds");
            // A positive convex combination can equal an extremum only if
            // every supporting value equals that extremum. Supports are disjoint.
            for (const std::size_t node : {0, 1, 4, 5})
                near(result.grid[node], 10, 1e-5, "all support nodes honor lower extremum");
            for (const std::size_t node : {6, 7, 10, 11})
                near(result.grid[node], 20, 1e-5, "all support nodes honor upper extremum");
        }
    }
}

void documentedExample() {
    Surface geometry;
    geometry.nx = geometry.ny = 64;
    geometry.minx = geometry.miny = 0;
    geometry.maxx = geometry.maxy = 10000;
    geometry.grid.assign(geometry.nx * geometry.ny, qreal(0));
    const std::vector<Point> points{{1000, 1000, 2690, 1},
                                    {8000, 2000, 2720, 1},
                                    {5000, 8000, 2700, 1}};
    VariogramParameters covariance;
    covariance.type = VariogramType::Spherical;
    covariance.totalSill = 1;
    covariance.nugget = 0.0001;
    covariance.majorRange = 5000;
    covariance.minorRange = 3000;
    covariance.azimuthDegrees = 30;
    SimulationSettings settings;
    settings.input = InputMode::PointsOnly;
    settings.distribution.type = DistributionType::Normal;
    settings.distribution.estimateNormal = true;
    settings.seed = 32543;
    const Simulator simulator(geometry, points, covariance, settings);
    GenerationInfo diagnostics;
    const auto result = simulator.generate(settings.seed, &diagnostics);
    honors(result, points);
    require(result.grid.size() == 4096, "documented output dimensions");
    for (const auto value : result.grid)
        require(value > 2000 && value < 3400, "documented model remains near physical datum");
    require(diagnostics.maximumPointError < 2e-6, "documented control diagnostic");
}

void targetDistributions() {
    // With pure nugget the free center is independent of the four corner
    // controls. Its ensemble CDF tests the full public transform pipeline.
    const auto base = grid(3, 3);
    const std::vector<Point> points{{0, 0, 1, 1}, {2, 0, 1, 1},
                                    {0, 2, 5, 1}, {2, 2, 10, 1}};
    VariogramParameters covariance;
    covariance.totalSill = covariance.nugget = 1;
    constexpr std::size_t draws = 4000;
    const auto phi = [](double score) { return 0.5 * std::erfc(-score / std::sqrt(2.0)); };
    const double lowerProbability = phi(-2.5), upperProbability = phi(2.5);
    for (const auto method : {SimulationMethod::SequentialGaussian, SimulationMethod::Spectral}) {
        for (const auto type : {DistributionType::Empirical, DistributionType::Normal}) {
            SimulationSettings settings;
            settings.method = method;
            settings.distribution.type = type;
            settings.distribution.minimum = 0;
            settings.distribution.maximum = type == DistributionType::Empirical ? 20 : 10;
            settings.distribution.estimateNormal = false;
            settings.distribution.mean = 5;
            settings.distribution.standardDeviation = 2;
            const std::vector<double> thresholds = type == DistributionType::Empirical
                ? std::vector<double>{1, 5, 10} : std::vector<double>{4, 6};
            const std::vector<double> expected = type == DistributionType::Empirical
                ? std::vector<double>{0.25, 0.625, 0.875}
                : std::vector<double>{(phi(-0.5) - lowerProbability) / (upperProbability - lowerProbability),
                                      (phi(0.5) - lowerProbability) / (upperProbability - lowerProbability)};
            const Simulator simulator(base, points, covariance, settings);
            std::vector<std::size_t> counts(thresholds.size(), 0);
            for (std::size_t draw = 0; draw < draws; ++draw) {
                const double value = simulator.generate(100000 + draw).grid[4];
                require(value >= 0 && value <= *settings.distribution.maximum,
                        "target distribution support");
                for (std::size_t i = 0; i < thresholds.size(); ++i)
                    if (value <= thresholds[i]) ++counts[i];
            }
            for (std::size_t i = 0; i < thresholds.size(); ++i)
                near(double(counts[i]) / double(draws), expected[i], 0.035,
                     type == DistributionType::Empirical ? "grouped empirical CDF" : "truncated Normal CDF");
        }
    }
}

// Independent physical covariance for the specific isotropic spherical model
// used below. No internal simulator helpers or kernels are used in this oracle.
double spherical(double ax, double ay, double bx, double by,
                 double sill, double nugget, double range) {
    const double distance = std::hypot(ax - bx, ay - by);
    if (distance == 0) return sill;
    const double r = distance / range;
    return r >= 1 ? 0 : (sill - nugget) * (1 - 1.5 * r + 0.5 * r * r * r);
}

void conditionalMoments() {
    const auto base = grid(3, 2);
    const std::vector<Point> points{{0, 0, 11.2, 1}, {2, 1, 9.4, 1}};
    VariogramParameters covariance;
    covariance.totalSill = 1.3;
    covariance.nugget = 0.07;
    covariance.majorRange = covariance.minorRange = 4;
    const std::vector<std::size_t> free{1, 2, 3, 4};
    Eigen::MatrixXd gg(4, 4), gd(4, 2), dd(2, 2);
    const auto cov = [&](double ax, double ay, double bx, double by) {
        return 4 * spherical(ax, ay, bx, by, 1.3, 0.07, 4);
    };
    for (Eigen::Index i = 0; i < 2; ++i)
        for (Eigen::Index j = 0; j < 2; ++j)
            dd(i, j) = cov(points[std::size_t(i)].x, points[std::size_t(i)].y,
                           points[std::size_t(j)].x, points[std::size_t(j)].y);
    for (Eigen::Index i = 0; i < 4; ++i) {
        const double x = double(free[std::size_t(i)] % base.nx);
        const double y = double(free[std::size_t(i)] / base.nx);
        for (Eigen::Index j = 0; j < 4; ++j)
            gg(i, j) = cov(x, y, double(free[std::size_t(j)] % base.nx),
                            double(free[std::size_t(j)] / base.nx));
        for (Eigen::Index j = 0; j < 2; ++j)
            gd(i, j) = cov(x, y, points[std::size_t(j)].x, points[std::size_t(j)].y);
    }
    const Eigen::Vector2d residual(1.2, -0.6);
    const Eigen::VectorXd expectedMean = Eigen::VectorXd::Constant(4, 10) + gd * dd.llt().solve(residual);
    const Eigen::MatrixXd expectedCovariance = gg - gd * dd.llt().solve(gd.transpose());
    constexpr std::size_t draws = 7000;
    for (const auto method : {SimulationMethod::SequentialGaussian, SimulationMethod::Spectral}) {
        auto settings = normalSettings(method);
        settings.distribution.estimateNormal = false;
        settings.distribution.mean = 10;
        settings.distribution.standardDeviation = 2;
        settings.search.radiusMultiplier = 10;
        settings.search.maxCombined = 64;
        settings.search.multigrid = false;
        const Simulator simulator(base, points, covariance, settings);
        Eigen::VectorXd sum = Eigen::VectorXd::Zero(4);
        Eigen::MatrixXd product = Eigen::MatrixXd::Zero(4, 4);
        for (std::size_t draw = 0; draw < draws; ++draw) {
            GenerationInfo diagnostic;
            const auto result = simulator.generate(1000 + draw, &diagnostic);
            honors(result, points);
            require(diagnostic.maximumBindingCorrection < 1e-6,
                    "nodal Gaussian realization needs no material physical repair");
            Eigen::VectorXd sample(4);
            for (Eigen::Index i = 0; i < 4; ++i)
                sample[i] = result.grid[free[std::size_t(i)]] - expectedMean[i];
            sum += sample;
            product.noalias() += sample * sample.transpose();
        }
        const Eigen::VectorXd bias = sum / double(draws);
        const Eigen::MatrixXd measured = product / double(draws) - bias * bias.transpose();
        for (Eigen::Index i = 0; i < 4; ++i) {
            near(bias[i], 0, 0.10, "analytic conditional mean");
            for (Eigen::Index j = 0; j < 4; ++j)
                near(measured(i, j), expectedCovariance(i, j), 0.15,
                     "analytic conditional covariance");
        }
    }
}

} // namespace

int main() {
    const std::vector<std::pair<const char*, void (*)()>> tests{
        {"PointsOnly and datum shifts", dataOnlyAndDatum},
        {"Physical hard controls and bounds", hardControlsAndBounds},
        {"Base residual modeling", baseResiduals},
        {"Seeds and concurrency", seedsAndThreads},
        {"Relative weights", relativeWeights},
        {"Search and multigrid", searchAndMultigrid},
        {"Settings validation", validation},
        {"Degenerate distributions", degenerateDistributions},
        {"No-data Normal and pure nugget", manualNormalPureNugget},
        {"Large origin and near-boundary controls", largeOriginBoundary},
        {"Empirical off-grid extrema", empiricalOffGridExtrema},
        {"Documented 64 by 64 example", documentedExample},
        {"Target empirical and truncated Normal distributions", targetDistributions},
        {"Independent Gaussian conditional moments", conditionalMoments}
    };
    std::size_t failures = 0;
    for (const auto& test : tests) {
        try {
            test.second();
            std::cout << "PASS " << test.first << '\n';
        } catch (const std::exception& error) {
            ++failures;
            std::cerr << "FAIL " << test.first << ": " << error.what() << '\n';
        }
    }
    return failures ? 1 : 0;
}
