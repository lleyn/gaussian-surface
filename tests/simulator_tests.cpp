#include <gaussian_surface/simulator.h>

#include <Eigen/Cholesky>
#include <Eigen/Dense>
#include <Eigen/SVD>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <future>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace header_only_peer {

gaussian_surface::Surface generate(const gaussian_surface::Simulator& simulator,
                                   std::uint64_t seed);
gaussian_surface::Simulator makeSimulator(
    const gaussian_surface::Surface& surface,
    const std::vector<gaussian_surface::Point>& points,
    const gaussian_surface::CovarianceParameters& covariance);

} // namespace header_only_peer

namespace {

using gaussian_surface::CovarianceParameters;
using gaussian_surface::Limits;
using gaussian_surface::Point;
using gaussian_surface::Simulator;
using gaussian_surface::Surface;
using gaussian_surface::VariogramType;

constexpr double maternRangeFactor = 4.743864518390578;

CovarianceParameters makeCovariance(VariogramType variogram, double deviation,
                                    double nugget, double range, double ratio,
                                    double azimuth) {
    CovarianceParameters result;
    result.variogram = variogram;
    result.standardDeviation = deviation;
    result.nugget = nugget;
    result.range = range;
    result.anisotropyRatio = ratio;
    result.azimuthDegrees = azimuth;
    return result;
}

CovarianceParameters legacyMatern(double deviation, double majorScale,
                                  double minorScale, double azimuth,
                                  double nugget = 0.0) {
    return makeCovariance(VariogramType::Matern32, deviation, nugget,
                          majorScale * maternRangeFactor / std::sqrt(3.0),
                          minorScale / majorScale, azimuth);
}

class TestFailure : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

void require(bool condition, const std::string& message) {
    if (!condition) throw TestFailure(message);
}

void requireNear(double actual, double expected, double tolerance,
                 const std::string& message) {
    if (!std::isfinite(actual) || std::abs(actual - expected) > tolerance) {
        throw TestFailure(message + ": actual=" + std::to_string(actual) +
                          ", expected=" + std::to_string(expected) +
                          ", tolerance=" + std::to_string(tolerance));
    }
}

template <class Exception, class Function>
void requireThrows(Function&& function, const std::string& message) {
    try {
        function();
    } catch (const Exception&) {
        return;
    } catch (const std::exception& error) {
        throw TestFailure(message + ": wrong exception: " + error.what());
    }
    throw TestFailure(message + ": no exception");
}

std::size_t indexOf(const Surface& surface, std::size_t ix, std::size_t iy) {
    return iy * surface.nx + ix;
}

Surface makeSurface(std::size_t nx, std::size_t ny, double minx, double maxx,
                    double miny, double maxy, bool zero = false) {
    Surface surface;
    surface.nx = nx;
    surface.ny = ny;
    surface.minx = minx;
    surface.maxx = maxx;
    surface.miny = miny;
    surface.maxy = maxy;
    surface.grid.resize(nx * ny);
    for (std::size_t iy = 0; iy < ny; ++iy) {
        for (std::size_t ix = 0; ix < nx; ++ix) {
            surface.grid[indexOf(surface, ix, iy)] = zero
                ? qreal(0)
                : qreal(0.25 + 0.31 * double(ix) - 0.22 * double(iy) +
                        0.07 * double(ix * iy));
        }
    }
    return surface;
}

double nodeX(const Surface& surface, std::size_t ix) {
    return double(surface.minx) + double(ix) *
        (double(surface.maxx) - double(surface.minx)) / double(surface.nx - 1);
}

double nodeY(const Surface& surface, std::size_t iy) {
    return double(surface.miny) + double(iy) *
        (double(surface.maxy) - double(surface.miny)) / double(surface.ny - 1);
}

Eigen::VectorXd valuesOf(const Surface& surface) {
    Eigen::VectorXd values(Eigen::Index(surface.grid.size()));
    for (std::size_t i = 0; i < surface.grid.size(); ++i) values[Eigen::Index(i)] = double(surface.grid[i]);
    return values;
}

Eigen::RowVectorXd observationRow(const Surface& surface, double x, double y) {
    const double dx = (double(surface.maxx) - double(surface.minx)) / double(surface.nx - 1);
    const double dy = (double(surface.maxy) - double(surface.miny)) / double(surface.ny - 1);
    const double px = (x - double(surface.minx)) / dx;
    const double py = (y - double(surface.miny)) / dy;
    const std::size_t ix = std::min<std::size_t>(std::size_t(std::floor(px)), surface.nx - 2);
    const std::size_t iy = std::min<std::size_t>(std::size_t(std::floor(py)), surface.ny - 2);
    const double fx = std::clamp(px - double(ix), 0.0, 1.0);
    const double fy = std::clamp(py - double(iy), 0.0, 1.0);
    Eigen::RowVectorXd row = Eigen::RowVectorXd::Zero(Eigen::Index(surface.grid.size()));
    row[Eigen::Index(indexOf(surface, ix, iy))] = (1.0 - fx) * (1.0 - fy);
    row[Eigen::Index(indexOf(surface, ix + 1, iy))] = fx * (1.0 - fy);
    row[Eigen::Index(indexOf(surface, ix, iy + 1))] = (1.0 - fx) * fy;
    row[Eigen::Index(indexOf(surface, ix + 1, iy + 1))] = fx * fy;
    return row;
}

double analyticCovariance(const Surface& surface,
                          const CovarianceParameters& parameters,
                          std::size_t first, std::size_t second) {
    const double totalVariance = parameters.standardDeviation * parameters.standardDeviation;
    if (first == second) return totalVariance;
    const std::size_t ax = first % surface.nx, ay = first / surface.nx;
    const std::size_t bx = second % surface.nx, by = second / surface.nx;
    const double dx = nodeX(surface, ax) - nodeX(surface, bx);
    const double dy = nodeY(surface, ay) - nodeY(surface, by);
    const double angle = parameters.azimuthDegrees * std::acos(-1.0) / 180.0;
    const double alongMajor = std::cos(angle) * dx + std::sin(angle) * dy;
    const double alongMinor = -std::sin(angle) * dx + std::cos(angle) * dy;
    const double r = std::hypot(alongMajor / parameters.range,
                                alongMinor / (parameters.range * parameters.anisotropyRatio));
    constexpr double logTwenty = 2.995732273553991;
    double correlation = 0.0;
    switch (parameters.variogram) {
    case VariogramType::Matern32: {
        const double t = maternRangeFactor * r;
        correlation = (1.0 + t) * std::exp(-t);
        break;
    }
    case VariogramType::Exponential:
        correlation = std::exp(-logTwenty * r);
        break;
    case VariogramType::Gaussian:
        correlation = std::exp(-logTwenty * r * r);
        break;
    case VariogramType::Spherical:
        correlation = r < 1.0 ? 1.0 - 1.5 * r + 0.5 * r * r * r : 0.0;
        break;
    default:
        throw TestFailure("unknown variogram in independent covariance calculation");
    }
    return (totalVariance - parameters.nugget) * correlation;
}

Eigen::MatrixXd covarianceMatrix(const Surface& surface,
                                 const CovarianceParameters& parameters) {
    const Eigen::Index n = Eigen::Index(surface.grid.size());
    Eigen::MatrixXd covariance(n, n);
    for (Eigen::Index i = 0; i < n; ++i)
        for (Eigen::Index j = 0; j < n; ++j)
            covariance(i, j) = analyticCovariance(surface, parameters,
                                                  std::size_t(i), std::size_t(j));
    return covariance;
}

struct Moments {
    Eigen::VectorXd mean;
    Eigen::MatrixXd covariance;
};

Eigen::VectorXd weightedPriorMean(const Surface& surface,
                                  const std::vector<Point>& points) {
    Eigen::VectorXd result = valuesOf(surface);
    std::vector<std::size_t> active;
    for (std::size_t i = 0; i < points.size(); ++i)
        if (double(points[i].weight) > 0.0) active.push_back(i);
    if (active.empty()) return result;

    bool equalWeights = true;
    for (std::size_t i = 1; i < active.size(); ++i)
        equalWeights = equalWeights &&
            points[active[i]].weight == points[active.front()].weight;
    if (equalWeights) return result;

    const Eigen::Index count = Eigen::Index(active.size());
    Eigen::MatrixXd basis(Eigen::Index(surface.grid.size()), 3);
    for (std::size_t iy = 0; iy < surface.ny; ++iy) {
        for (std::size_t ix = 0; ix < surface.nx; ++ix) {
            basis.row(Eigen::Index(indexOf(surface, ix, iy))) <<
                1.0,
                2.0 * double(ix) / double(surface.nx - 1) - 1.0,
                2.0 * double(iy) / double(surface.ny - 1) - 1.0;
        }
    }
    Eigen::MatrixXd design(count, 3);
    Eigen::VectorXd residuals(count), normalizedWeights(count);
    double maximumWeight = 0.0;
    for (std::size_t index : active)
        maximumWeight = std::max(maximumWeight, double(points[index].weight));
    double scaledSum = 0.0;
    for (std::size_t index : active)
        scaledSum += double(points[index].weight) / maximumWeight;

    for (Eigen::Index row = 0; row < count; ++row) {
        const Point& point = points[active[std::size_t(row)]];
        const Eigen::RowVectorXd h = observationRow(
            surface, double(point.x), double(point.y));
        design.row(row) = h * basis;
        residuals[row] = double(point.value) - h.dot(result);
        normalizedWeights[row] =
            (double(point.weight) / maximumWeight) * double(count) / scaledSum;
    }

    const double residualScale = residuals.cwiseAbs().maxCoeff();
    if (residualScale == 0.0) return result;
    const Eigen::VectorXd scaledResiduals = residuals / residualScale;
    const Eigen::VectorXd roots = normalizedWeights.array().sqrt();
    const Eigen::MatrixXd weightedDesign = roots.asDiagonal() * design;
    const Eigen::VectorXd weightedResiduals = roots.asDiagonal() * scaledResiduals;
    Eigen::JacobiSVD<Eigen::MatrixXd> weightedSvd(
        weightedDesign, Eigen::ComputeThinU | Eigen::ComputeThinV);
    weightedSvd.setThreshold(1e-10);

    Eigen::Vector3d difference = Eigen::Vector3d::Zero();
    if (weightedSvd.rank() == 3) {
        Eigen::JacobiSVD<Eigen::MatrixXd> equalSvd(
            design, Eigen::ComputeThinU | Eigen::ComputeThinV);
        equalSvd.setThreshold(1e-10);
        require(equalSvd.rank() == 3, "independent equal-weight trend fit lost rank");
        difference = residualScale *
            (weightedSvd.solve(weightedResiduals) - equalSvd.solve(scaledResiduals));
    } else {
        difference[0] = residualScale *
            (normalizedWeights.dot(scaledResiduals) / normalizedWeights.sum() -
             scaledResiduals.mean());
    }

    for (std::size_t iy = 0; iy < surface.ny; ++iy) {
        const double y = 2.0 * double(iy) / double(surface.ny - 1) - 1.0;
        for (std::size_t ix = 0; ix < surface.nx; ++ix) {
            const double x = 2.0 * double(ix) / double(surface.nx - 1) - 1.0;
            result[Eigen::Index(indexOf(surface, ix, iy))] +=
                difference[0] + difference[1] * x + difference[2] * y;
        }
    }
    return result;
}

Moments conditionalMoments(const Surface& surface, const std::vector<Point>& points,
                           const CovarianceParameters& parameters) {
    const Eigen::Index n = Eigen::Index(surface.grid.size()), m = Eigen::Index(points.size());
    const Eigen::VectorXd priorMean = weightedPriorMean(surface, points);
    const Eigen::MatrixXd priorCovariance = covarianceMatrix(surface, parameters);
    Eigen::MatrixXd h(m, n);
    Eigen::VectorXd targets(m);
    for (Eigen::Index i = 0; i < m; ++i) {
        h.row(i) = observationRow(surface, double(points[std::size_t(i)].x),
                                  double(points[std::size_t(i)].y));
        targets[i] = double(points[std::size_t(i)].value);
    }
    const Eigen::MatrixXd dataCovariance = h * priorCovariance * h.transpose();
    Eigen::LLT<Eigen::MatrixXd> llt(dataCovariance);
    require(llt.info() == Eigen::Success, "analytic conditioning matrix is not positive definite");
    const Eigen::MatrixXd solved = llt.solve(h * priorCovariance);
    Moments result;
    result.mean = priorMean + priorCovariance * h.transpose() *
                              llt.solve(targets - h * priorMean);
    result.covariance = priorCovariance - priorCovariance * h.transpose() * solved;
    result.covariance = (0.5 * (result.covariance + result.covariance.transpose())).eval();
    return result;
}

class EmpiricalMoments {
public:
    explicit EmpiricalMoments(Eigen::Index dimension)
        : mean_(Eigen::VectorXd::Zero(dimension)),
          m2_(Eigen::MatrixXd::Zero(dimension, dimension)) {}

    void add(const Eigen::VectorXd& value) {
        ++count_;
        const Eigen::VectorXd delta = value - mean_;
        mean_ += delta / double(count_);
        m2_.noalias() += delta * (value - mean_).transpose();
    }

    const Eigen::VectorXd& mean() const { return mean_; }
    Eigen::MatrixXd covariance() const { return m2_ / double(count_ - 1); }

private:
    std::size_t count_ = 0;
    Eigen::VectorXd mean_;
    Eigen::MatrixXd m2_;
};

void requireEmpiricalCovariance(const Eigen::MatrixXd& observed,
                                const Eigen::MatrixXd& expected,
                                std::size_t first, std::size_t second,
                                std::size_t samples, double toleranceFloor,
                                const std::string& message) {
    const Eigen::Index i = Eigen::Index(first), j = Eigen::Index(second);
    const double target = expected(i, j);
    const double samplingVariance =
        (expected(i, i) * expected(j, j) + target * target) / double(samples - 1);
    requireNear(observed(i, j), target,
                7.0 * std::sqrt(std::max(0.0, samplingVariance)) + toleranceFloor,
                message);
}

std::uint64_t sampleSeed(std::uint64_t value) {
    value += UINT64_C(0x9e3779b97f4a7c15);
    value = (value ^ (value >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    value = (value ^ (value >> 27)) * UINT64_C(0x94d049bb133111eb);
    return value ^ (value >> 31);
}

void requireSameGeometry(const Surface& actual, const Surface& expected) {
    require(actual.nx == expected.nx && actual.ny == expected.ny, "generated dimensions changed");
    require(actual.minx == expected.minx && actual.maxx == expected.maxx &&
            actual.miny == expected.miny && actual.maxy == expected.maxy,
            "generated bounds changed");
    require(actual.grid.size() == expected.grid.size(), "generated grid size changed");
}

void testGridLayoutBoundsAndFullRankConditioning() {
    const Surface surface = makeSurface(3, 2, -2.0, 4.0, 10.0, 12.0);
    const std::vector<double> targets{-2.5, 0.0, 4.25, 8.0, -1.0, 3.0};
    std::vector<Point> points;
    for (std::size_t iy = 0; iy < surface.ny; ++iy)
        for (std::size_t ix = 0; ix < surface.nx; ++ix)
            points.push_back({qreal(nodeX(surface, ix)), qreal(nodeY(surface, iy)),
                              qreal(targets[indexOf(surface, ix, iy)]), qreal(1)});
    const CovarianceParameters covariance = legacyMatern(0.75, 1.2, 0.6, 22.0);
    Simulator simulator(surface, points, covariance);
    require(simulator.info().controlPoints == targets.size(), "full-rank controls were lost");
    for (std::uint64_t seed : {UINT64_C(1), UINT64_C(9), UINT64_C(2027)}) {
        const Surface generated = simulator.generate(seed);
        requireSameGeometry(generated, surface);
        for (std::size_t i = 0; i < targets.size(); ++i)
            requireNear(double(generated.grid[i]), targets[i], 2e-8,
                        "full-rank conditioning or bottom-left grid layout failed");
    }
}

void testHardValuesAndBilinearBoundaries() {
    const Surface surface = makeSurface(3, 3, 0.0, 2.0, 0.0, 2.0);
    const std::vector<Point> points{{0, 0, 8, 0}, {1, 0, 4, 0.5},
                                    {0.25, 0.75, 3, 2}, {2, 0.5, -4, 3}};
    const CovarianceParameters covariance = legacyMatern(0.8, 1.1, 0.45, 31.0, 0.18);
    Simulator simulator(surface, points, covariance);
    for (std::uint64_t seed : {sampleSeed(1), sampleSeed(2), sampleSeed(3)}) {
        const Eigen::VectorXd generated = valuesOf(simulator.generate(seed));
        for (const Point& point : points) {
            const double actual = observationRow(surface, double(point.x), double(point.y)).dot(generated);
            requireNear(actual, double(point.value), 3e-8,
                        "hard value or bilinear boundary conditioning failed");
        }
    }
}

void testValidationAndDuplicateRules() {
    const Surface surface = makeSurface(3, 3, 0.0, 2.0, 0.0, 2.0);
    const CovarianceParameters covariance = legacyMatern(0.7, 1.0, 0.5, 10.0);
    Limits twoPoints;
    twoPoints.maxControlPoints = 2;
    const std::vector<Point> duplicates{{0.5, 0.5, 2, 3}, {0.5, 0.5, 2, 7},
                                        {1.5, 1.5, -3, 1}};
    const std::vector<Point> maximumWeights{{0.5, 0.5, 2, 7},
                                             {1.5, 1.5, -3, 1}};
    Simulator merged(surface, duplicates, covariance, twoPoints);
    Simulator explicitMaximum(surface, maximumWeights, covariance, twoPoints);
    require(merged.info().controlPoints == 2, "equal duplicate constraints were not merged");
    require(merged.generate(7).grid == explicitMaximum.generate(7).grid,
            "duplicate weights were not merged by maximum");
    requireNear(observationRow(surface, 0.5, 0.5).dot(valuesOf(merged.generate(7))),
                2.0, 3e-8, "merged duplicate hard value was not honored");

    requireThrows<std::invalid_argument>([&] {
        Simulator invalid(surface, {{0.5, 0.5, 2, 3}, {0.5, 0.5, 5, 1}}, covariance);
    }, "conflicting duplicate");
    requireThrows<std::invalid_argument>([&] {
        Simulator invalid(surface, {{2.01, 1, 0, 1}}, covariance);
    }, "off-grid point");
    requireThrows<std::invalid_argument>([&] {
        Simulator invalid(surface, {{1, 1, 0, -1}}, covariance);
    }, "negative influence weight");
    requireThrows<std::invalid_argument>([&] {
        Simulator invalid(surface, {{0, 0, 1, 0}, {2, 2, 2, 0}}, covariance);
    }, "all-zero influence weights");
    requireThrows<std::invalid_argument>([&] {
        Simulator invalid(surface,
                          {{1, 1, 0, std::numeric_limits<qreal>::infinity()}}, covariance);
    }, "non-finite influence weight");
    Limits noPoints;
    noPoints.maxControlPoints = 0;
    requireThrows<std::runtime_error>([&] {
        Simulator invalid(surface, {{1, 1, 0, 1}}, covariance, noPoints);
    }, "control-point limit");

    Surface invalidSurface = surface;
    invalidSurface.grid.pop_back();
    requireThrows<std::invalid_argument>([&] { Simulator invalid(invalidSurface, {}, covariance); },
                                         "grid size mismatch");
    invalidSurface = surface;
    invalidSurface.maxx = invalidSurface.minx;
    requireThrows<std::invalid_argument>([&] { Simulator invalid(invalidSurface, {}, covariance); },
                                         "unordered bounds");
    invalidSurface = surface;
    invalidSurface.grid[2] = std::numeric_limits<qreal>::quiet_NaN();
    requireThrows<std::invalid_argument>([&] { Simulator invalid(invalidSurface, {}, covariance); },
                                         "non-finite grid value");
    auto badCovariance = covariance;
    badCovariance.range = 0;
    requireThrows<std::invalid_argument>([&] { Simulator invalid(surface, {}, badCovariance); },
                                         "zero covariance length");
    badCovariance = covariance;
    badCovariance.standardDeviation = -1;
    requireThrows<std::invalid_argument>([&] { Simulator invalid(surface, {}, badCovariance); },
                                         "negative standard deviation");
    badCovariance = covariance;
    badCovariance.standardDeviation = std::numeric_limits<double>::denorm_min();
    requireThrows<std::invalid_argument>([&] { Simulator invalid(surface, {}, badCovariance); },
                                         "underflowed total variance");
    badCovariance = covariance;
    badCovariance.standardDeviation = std::numeric_limits<double>::max();
    requireThrows<std::invalid_argument>([&] { Simulator invalid(surface, {}, badCovariance); },
                                         "overflowed total variance");
    badCovariance = covariance;
    badCovariance.anisotropyRatio = 0;
    requireThrows<std::invalid_argument>([&] { Simulator invalid(surface, {}, badCovariance); },
                                         "zero anisotropy ratio");
    badCovariance = covariance;
    badCovariance.anisotropyRatio = 1.01;
    requireThrows<std::invalid_argument>([&] { Simulator invalid(surface, {}, badCovariance); },
                                         "anisotropy ratio above one");
    badCovariance = covariance;
    badCovariance.range = std::numeric_limits<double>::denorm_min();
    badCovariance.anisotropyRatio = std::numeric_limits<double>::denorm_min();
    requireThrows<std::invalid_argument>([&] { Simulator invalid(surface, {}, badCovariance); },
                                         "underflowed minor range");
    badCovariance = covariance;
    badCovariance.range = std::numeric_limits<double>::infinity();
    requireThrows<std::invalid_argument>([&] { Simulator invalid(surface, {}, badCovariance); },
                                         "infinite range");
    badCovariance = covariance;
    badCovariance.anisotropyRatio = std::numeric_limits<double>::quiet_NaN();
    requireThrows<std::invalid_argument>([&] { Simulator invalid(surface, {}, badCovariance); },
                                         "NaN anisotropy ratio");
    badCovariance = covariance;
    badCovariance.nugget = -0.01;
    requireThrows<std::invalid_argument>([&] { Simulator invalid(surface, {}, badCovariance); },
                                         "negative nugget");
    badCovariance = covariance;
    badCovariance.nugget = covariance.standardDeviation * covariance.standardDeviation + 0.01;
    requireThrows<std::invalid_argument>([&] { Simulator invalid(surface, {}, badCovariance); },
                                         "nugget above total variance");
    badCovariance = covariance;
    badCovariance.variogram = static_cast<VariogramType>(999);
    requireThrows<std::invalid_argument>([&] { Simulator invalid(surface, {}, badCovariance); },
                                         "unknown variogram enum");
}

void testSeedsAndConcurrentGeneration() {
    const Surface surface = makeSurface(4, 3, -1.0, 2.0, -1.0, 1.0);
    Simulator simulator(surface, {{-1, -1, 10, 0.5}, {0.25, 0.2, -1, 1}},
                        legacyMatern(0.9, 1.2, 0.5, 17.0));
    const std::uint64_t seed = sampleSeed(123);
    const Surface first = simulator.generate(seed), repeated = simulator.generate(seed);
    require(first.grid == repeated.grid, "same seed is not exactly repeatable");
    require(first.grid != simulator.generate(sampleSeed(124)).grid,
            "different seeds produced the same realization");

    std::vector<std::uint64_t> seeds;
    std::vector<Surface> serial;
    for (std::uint64_t i = 0; i < 12; ++i) {
        seeds.push_back(sampleSeed(1000 + i));
        serial.push_back(simulator.generate(seeds.back()));
    }
    std::vector<std::future<Surface>> futures;
    for (std::uint64_t current : seeds)
        futures.push_back(std::async(std::launch::async, [&simulator, current] {
            return simulator.generate(current);
        }));
    for (std::size_t i = 0; i < futures.size(); ++i) {
        const Surface parallel = futures[i].get();
        requireSameGeometry(parallel, serial[i]);
        require(parallel.grid == serial[i].grid,
                "concurrent result differs from serial result for the same seed");
    }
}

void testHeaderOnlyAcrossTranslationUnits() {
    const Surface surface = makeSurface(4, 3, -1.0, 2.0, -1.0, 1.0);
    const std::vector<Point> points{{-0.25, -0.4, 0.7, 1.5},
                                    {1.4, 0.65, -0.8, 0.5}};
    const CovarianceParameters covariance = legacyMatern(0.85, 1.15, 0.45, 24.0);
    const std::uint64_t seed = sampleSeed(9876);

    Simulator localSimulator(surface, points, covariance);
    const Surface local = localSimulator.generate(seed);
    const Surface generatedInPeer = header_only_peer::generate(localSimulator, seed);
    requireSameGeometry(generatedInPeer, local);
    require(generatedInPeer.grid == local.grid,
            "peer TU generated a different realization from a main-TU Simulator");

    Simulator peerSimulator = header_only_peer::makeSimulator(surface, points, covariance);
    const Surface generatedInMain = peerSimulator.generate(seed);
    requireSameGeometry(generatedInMain, local);
    require(generatedInMain.grid == local.grid,
            "main TU generated a different realization from a peer-TU Simulator");
    require(peerSimulator.info().controlPoints == localSimulator.info().controlPoints,
            "prepared metadata differs across translation units");
}

void testEmbeddingGrowthLimitsAndDependentConstraints() {
    const Surface surface = makeSurface(3, 3, 0.0, 2.0, 0.0, 2.0);
    const CovarianceParameters covariance = legacyMatern(1.0, 3.0, 3.0, 0.0);
    Simulator expanded(surface, {}, covariance);
    require(expanded.info().embeddingNx > 5 && expanded.info().embeddingNy > 5,
            "non-positive initial spectrum did not expand the embedding");
    requireSameGeometry(expanded.generate(42), surface);
    Limits noExpansion;
    noExpansion.maxEmbeddingNodes = 25;
    requireThrows<std::runtime_error>([&] {
        Simulator invalid(surface, {}, covariance, noExpansion);
    }, "embedding limit must not silently clip a negative spectrum");

    // The midpoint on an edge is the average of its two constrained nodes.
    requireThrows<std::runtime_error>([&] {
        Simulator invalid(surface, {{0, 0, 0, 1}, {1, 0, 2, 1}, {0.5, 0, 1, 1}},
                          legacyMatern(1.0, 0.8, 0.5, 0.0));
    }, "linearly dependent constraints at distinct coordinates");
}

void testDocumentedGridSize() {
    Surface surface = makeSurface(64, 48, 0.0, 630.0, 0.0, 470.0);
    surface.grid.assign(surface.grid.size(), qreal(8));
    Simulator simulator(surface, {{100, 120, 10, 0.5}, {500, 360, 14, 1.5}},
                        makeCovariance(VariogramType::Exponential,
                                       2.0, 0.25, 200.0, 0.5, 30.0));
    const Surface result = simulator.generate(42);
    requireSameGeometry(result, surface);
    requireNear(double(result.grid[indexOf(result, 10, 12)]), 10.0, 1e-8,
                "documented grid example misses its hard value");
    requireNear(double(result.grid[indexOf(result, 50, 36)]), 14.0, 1e-8,
                "documented grid example misses its second hard value");
    for (qreal value : result.grid)
        require(std::isfinite(double(value)), "documented grid example produced non-finite values");
}

void testSpectralKernelForAllVariogramsAndNuggets() {
    const Surface surface = makeSurface(3, 3, 0.0, 1.0, 0.0, 1.0, true);
    const auto geometry = gaussian_surface::detail::validateSurface(surface);
    const std::vector<VariogramType> types{
        VariogramType::Matern32, VariogramType::Exponential,
        VariogramType::Gaussian, VariogramType::Spherical};
    constexpr double deviation = 1.2;
    const double variance = deviation * deviation;
    const std::vector<double> nuggets{0.0, 0.37, variance};
    const std::size_t origin = indexOf(surface, 0, 0);
    const std::size_t majorRange = indexOf(surface, 2, 0); // dx=range=1.
    const std::size_t minorRange = indexOf(surface, 0, 1); // dy=range*ratio=0.5.

    for (VariogramType type : types) {
        for (double nugget : nuggets) {
            const CovarianceParameters parameters = makeCovariance(
                type, deviation, nugget, 1.0, 0.5, 0.0);
            gaussian_surface::detail::SpectralField field(
                geometry, parameters, Limits{}.maxEmbeddingNodes);
            for (std::size_t i = 0; i < surface.grid.size(); ++i) {
                for (std::size_t j = 0; j < surface.grid.size(); ++j) {
                    requireNear(field.covariance(i, j),
                                analyticCovariance(surface, parameters, i, j) / variance,
                                2e-9, "FFT covariance kernel differs from analytic model");
                }
            }
            const double structuredFraction = (variance - nugget) / variance;
            const double expectedAtRange = type == VariogramType::Spherical
                ? 0.0 : 0.05 * structuredFraction;
            requireNear(field.covariance(origin, majorRange), expectedAtRange, 2e-9,
                        "major-axis range does not have the documented correlation");
            requireNear(field.covariance(origin, minorRange), expectedAtRange, 2e-9,
                        "minor-axis range does not apply anisotropyRatio");
        }
    }
}

void testSelectableVariogramsAndRangeAnisotropy() {
    const Surface surface = makeSurface(3, 3, 0.0, 0.8, 0.0, 0.8, true);
    const std::vector<VariogramType> types{
        VariogramType::Matern32, VariogramType::Exponential,
        VariogramType::Gaussian, VariogramType::Spherical};
    std::vector<std::vector<qreal>> fixedSeedOutputs;
    constexpr std::size_t samples = 3000;
    const std::size_t center = indexOf(surface, 1, 1);
    const std::size_t right = indexOf(surface, 2, 1);
    const std::size_t above = indexOf(surface, 1, 2);
    const std::size_t left = indexOf(surface, 0, 1);

    for (VariogramType type : types) {
        const CovarianceParameters parameters = makeCovariance(
            type, 0.9, 0.0, 0.8, 0.65, 0.0);
        const Eigen::MatrixXd expected = covarianceMatrix(surface, parameters);
        Simulator simulator(surface, {}, parameters);
        fixedSeedOutputs.push_back(simulator.generate(sampleSeed(8080)).grid);
        EmpiricalMoments empirical(Eigen::Index(surface.grid.size()));
        for (std::size_t i = 0; i < samples; ++i)
            empirical.add(valuesOf(simulator.generate(
                sampleSeed(UINT64_C(0x300000) +
                           10000 * static_cast<std::uint64_t>(type) + i))));
        const Eigen::MatrixXd observed = empirical.covariance();
        const double floor = 0.006 * parameters.standardDeviation * parameters.standardDeviation;
        requireEmpiricalCovariance(observed, expected, center, center, samples, floor,
                                   "selected variogram variance mismatch");
        requireEmpiricalCovariance(observed, expected, center, right, samples, floor,
                                   "selected variogram/range covariance mismatch along X");
        requireEmpiricalCovariance(observed, expected, center, above, samples, floor,
                                   "selected variogram/anisotropy covariance mismatch along Y");
        requireEmpiricalCovariance(observed, expected, left, right, samples, floor,
                                   "selected variogram covariance at configured range mismatch");
    }
    for (std::size_t i = 0; i < fixedSeedOutputs.size(); ++i)
        for (std::size_t j = i + 1; j < fixedSeedOutputs.size(); ++j)
            require(fixedSeedOutputs[i] != fixedSeedOutputs[j],
                    "different variogram selections produced an identical realization");
}

void testNuggetAndPureWhiteCovariance() {
    const Surface surface = makeSurface(3, 3, 0.0, 2.0, 0.0, 2.0, true);
    constexpr std::size_t samples = 5000;
    const std::size_t center = indexOf(surface, 1, 1);
    const std::size_t right = indexOf(surface, 2, 1);
    const std::size_t corner = indexOf(surface, 0, 0);

    const CovarianceParameters withNugget = makeCovariance(
        VariogramType::Gaussian, 1.1, 0.35, 1.5, 0.75, 15.0);
    const Eigen::MatrixXd expectedNugget = covarianceMatrix(surface, withNugget);
    Simulator nuggetSimulator(surface, {}, withNugget);
    EmpiricalMoments nuggetEmpirical(Eigen::Index(surface.grid.size()));
    for (std::size_t i = 0; i < samples; ++i)
        nuggetEmpirical.add(valuesOf(nuggetSimulator.generate(
            sampleSeed(UINT64_C(0x400000) + i))));
    const Eigen::MatrixXd observedNugget = nuggetEmpirical.covariance();
    requireEmpiricalCovariance(observedNugget, expectedNugget, center, center,
                               samples, 0.006, "nugget changed total node variance");
    requireEmpiricalCovariance(observedNugget, expectedNugget, center, right,
                               samples, 0.006, "structured covariance with nugget mismatch");

    const double whiteDeviation = 0.9;
    const CovarianceParameters pureWhite = makeCovariance(
        VariogramType::Exponential, whiteDeviation,
        whiteDeviation * whiteDeviation, 1.3, 0.4, 67.0);
    const Eigen::MatrixXd expectedWhite = covarianceMatrix(surface, pureWhite);
    Simulator whiteSimulator(surface, {}, pureWhite);
    EmpiricalMoments whiteEmpirical(Eigen::Index(surface.grid.size()));
    for (std::size_t i = 0; i < samples; ++i)
        whiteEmpirical.add(valuesOf(whiteSimulator.generate(
            sampleSeed(UINT64_C(0x500000) + i))));
    const Eigen::MatrixXd observedWhite = whiteEmpirical.covariance();
    requireEmpiricalCovariance(observedWhite, expectedWhite, center, center,
                               samples, 0.004, "pure-white variance mismatch");
    requireEmpiricalCovariance(observedWhite, expectedWhite, center, right,
                               samples, 0.004, "pure-white adjacent covariance is not zero");
    requireEmpiricalCovariance(observedWhite, expectedWhite, center, corner,
                               samples, 0.004, "pure-white distant covariance is not zero");

    const std::vector<Point> hardPoints{{0, 0, 7, 0}, {0.35, 0.65, -2, 1.5}};
    Simulator conditionedWhite(surface, hardPoints, pureWhite);
    for (std::uint64_t seed : {sampleSeed(71), sampleSeed(72)}) {
        const Eigen::VectorXd generated = valuesOf(conditionedWhite.generate(seed));
        for (const Point& point : hardPoints)
            requireNear(observationRow(surface, double(point.x), double(point.y)).dot(generated),
                        double(point.value), 3e-8,
                        "hard nodal/off-grid target failed with pure nugget");
    }
}

void testRelativeWeightTrendAndScaleInvariance() {
    const Surface surface = makeSurface(5, 5, 0.0, 4.0, 0.0, 4.0, true);
    const CovarianceParameters covariance = makeCovariance(
        VariogramType::Spherical, 0.6, 0.0, 1.2, 1.0, 0.0);
    const std::vector<Point> unequal{{0, 0, 0, 1}, {4, 0, 2, 2},
                                     {0, 4, -1, 4}, {4, 4, 8, 8}};
    const std::vector<Point> scaled{{0, 0, 0, 10}, {4, 0, 2, 20},
                                    {0, 4, -1, 40}, {4, 4, 8, 80}};
    const double maximum = std::numeric_limits<double>::max();
    const std::vector<Point> hugeScaled{{0, 0, 0, maximum / 8},
                                        {4, 0, 2, maximum / 4},
                                        {0, 4, -1, maximum / 2},
                                        {4, 4, 8, maximum}};
    const std::vector<Point> equalOne{{0, 0, 0, 1}, {4, 0, 2, 1},
                                      {0, 4, -1, 1}, {4, 4, 8, 1}};
    const std::vector<Point> equalNine{{0, 0, 0, 9}, {4, 0, 2, 9},
                                       {0, 4, -1, 9}, {4, 4, 8, 9}};
    const std::vector<Point> equalPositiveWithZero{{0, 0, 0, 0}, {4, 0, 2, 5},
                                                    {0, 4, -1, 5}, {4, 4, 8, 5}};
    const std::uint64_t seed = sampleSeed(6060);

    Simulator unequalSimulator(surface, unequal, covariance);
    Simulator scaledSimulator(surface, scaled, covariance);
    Simulator hugeScaledSimulator(surface, hugeScaled, covariance);
    Simulator equalOneSimulator(surface, equalOne, covariance);
    Simulator equalNineSimulator(surface, equalNine, covariance);
    Simulator equalWithZeroSimulator(surface, equalPositiveWithZero, covariance);
    const Surface unequalResult = unequalSimulator.generate(seed);
    const Surface scaledResult = scaledSimulator.generate(seed);
    const Surface equalResult = equalOneSimulator.generate(seed);
    require(unequalResult.grid == scaledResult.grid,
            "uniform scaling of relative weights changed the realization");
    require(unequalResult.grid == hugeScaledSimulator.generate(seed).grid,
            "large finite relative weights overflowed normalization");
    require(equalResult.grid == equalNineSimulator.generate(seed).grid,
            "equal weights with different absolute scale changed the realization");
    require(equalResult.grid == equalWithZeroSimulator.generate(seed).grid,
            "zero-weight hard point leaked into the equal-weight trend fit");
    require(unequalResult.grid != equalResult.grid,
            "unequal weights did not change the deterministic conditional mean");

    const Moments unequalMoments = conditionalMoments(surface, unequal, covariance);
    const Moments equalMoments = conditionalMoments(surface, equalOne, covariance);
    const Eigen::VectorXd observedDifference = valuesOf(unequalResult) - valuesOf(equalResult);
    const Eigen::VectorXd expectedDifference = unequalMoments.mean - equalMoments.mean;
    for (Eigen::Index i = 0; i < observedDifference.size(); ++i)
        requireNear(observedDifference[i], expectedDifference[i], 3e-8,
                    "weighted plane trend differs from independent WLS calculation");
    require(std::abs(observedDifference[Eigen::Index(indexOf(surface, 2, 2))]) > 1e-4,
            "weight-dependent trend has no effect away from hard points");
    for (const Point& point : unequal)
        requireNear(observationRow(surface, double(point.x), double(point.y)).dot(
                        valuesOf(unequalResult)), double(point.value), 3e-8,
                    "relative weighting softened a hard point");

    const Eigen::VectorXd anotherDifference =
        valuesOf(unequalSimulator.generate(sampleSeed(6061))) -
        valuesOf(equalOneSimulator.generate(sampleSeed(6061)));
    for (Eigen::Index i = 0; i < observedDifference.size(); ++i)
        requireNear(anotherDifference[i], observedDifference[i], 3e-8,
                    "weight change affected the random part rather than only the mean");

    auto unequalWithZero = unequal;
    auto equalWithZero = equalOne;
    unequalWithZero.push_back({1.5, 2.5, 5.0, 0.0});
    equalWithZero.push_back({1.5, 2.5, 5.0, 0.0});
    Simulator unequalZeroSimulator(surface, unequalWithZero, covariance);
    Simulator equalZeroSimulator(surface, equalWithZero, covariance);
    const Eigen::VectorXd unequalZeroResult = valuesOf(unequalZeroSimulator.generate(seed));
    const Eigen::VectorXd actualZeroDifference =
        unequalZeroResult - valuesOf(equalZeroSimulator.generate(seed));
    const Eigen::VectorXd expectedZeroDifference =
        conditionalMoments(surface, unequalWithZero, covariance).mean -
        conditionalMoments(surface, equalWithZero, covariance).mean;
    for (Eigen::Index i = 0; i < actualZeroDifference.size(); ++i)
        requireNear(actualZeroDifference[i], expectedZeroDifference[i], 3e-8,
                    "zero-weight point participated in a weighted/reference trend fit");
    requireNear(observationRow(surface, 1.5, 2.5).dot(unequalZeroResult), 5.0, 3e-8,
                "zero-weight off-grid point lost its exact value");

    const std::vector<Point> singletonLow{{1.5, 2.5, 3.0, 0.25}};
    const std::vector<Point> singletonHigh{{1.5, 2.5, 3.0, 100.0}};
    Simulator lowSingleton(surface, singletonLow, covariance);
    Simulator highSingleton(surface, singletonHigh, covariance);
    require(lowSingleton.generate(seed).grid == highSingleton.generate(seed).grid,
            "singleton weight did not normalize to one");
}

void testConditionalEnsembleMoments() {
    const Surface surface = makeSurface(3, 3, -1.0, 1.0, -0.8, 0.8);
    const CovarianceParameters parameters = makeCovariance(
        VariogramType::Matern32, 0.75, 0.12, 1.25, 0.55, 28.0);
    const std::vector<Point> points{{-0.35, -0.15, 0.4, 1.25},
                                    {0.65, 0.45, -0.6, 0.5}};
    const Moments expected = conditionalMoments(surface, points, parameters);
    Simulator simulator(surface, points, parameters);
    constexpr std::size_t samples = 6000;
    EmpiricalMoments empirical(Eigen::Index(surface.grid.size()));
    for (std::size_t i = 0; i < samples; ++i)
        empirical.add(valuesOf(simulator.generate(sampleSeed(UINT64_C(0x100000) + i))));
    const Eigen::MatrixXd observedCovariance = empirical.covariance();

    for (Eigen::Index i = 0; i < expected.mean.size(); ++i) {
        const double meanSe = std::sqrt(std::max(0.0, expected.covariance(i, i)) / double(samples));
        requireNear(empirical.mean()[i], expected.mean[i], 6.5 * meanSe + 0.001,
                    "conditional ensemble mean mismatch at node " + std::to_string(i));
        for (Eigen::Index j = 0; j < expected.mean.size(); ++j) {
            const double samplingVariance =
                (expected.covariance(i, i) * expected.covariance(j, j) +
                 expected.covariance(i, j) * expected.covariance(i, j)) /
                double(samples - 1);
            const double tolerance = 6.5 * std::sqrt(std::max(0.0, samplingVariance)) +
                                     0.004 * parameters.standardDeviation * parameters.standardDeviation;
            requireNear(observedCovariance(i, j), expected.covariance(i, j), tolerance,
                        "conditional ensemble covariance mismatch at (" + std::to_string(i) +
                        "," + std::to_string(j) + ")");
        }
    }
}

void testUnconditionalRotatedAnisotropyAndScaling() {
    const Surface surface = makeSurface(4, 3, -1.0, 2.0, -1.0, 1.0, true);
    const CovarianceParameters parameters = makeCovariance(
        VariogramType::Matern32, 1.1, 0.0, 2.0, 0.25, 45.0);
    const Eigen::MatrixXd expected = covarianceMatrix(surface, parameters);
    Simulator simulator(surface, {}, parameters);
    constexpr std::size_t samples = 7000;
    EmpiricalMoments empirical(Eigen::Index(surface.grid.size()));
    for (std::size_t i = 0; i < samples; ++i)
        empirical.add(valuesOf(simulator.generate(sampleSeed(UINT64_C(0x200000) + i))));
    const Eigen::MatrixXd observed = empirical.covariance();
    const std::size_t center = indexOf(surface, 1, 1);
    const std::size_t positiveSlope = indexOf(surface, 2, 2);
    const std::size_t negativeSlope = indexOf(surface, 2, 0);
    require(expected(Eigen::Index(center), Eigen::Index(positiveSlope)) >
            8.0 * expected(Eigen::Index(center), Eigen::Index(negativeSlope)),
            "anisotropy test geometry is not discriminating signed lags");

    const auto compareCovariance = [&](std::size_t i, std::size_t j, const std::string& label) {
        const double target = expected(Eigen::Index(i), Eigen::Index(j));
        const double samplingVariance =
            (expected(Eigen::Index(i), Eigen::Index(i)) * expected(Eigen::Index(j), Eigen::Index(j)) +
             target * target) / double(samples - 1);
        const double tolerance = 6.5 * std::sqrt(samplingVariance) +
                                 0.004 * parameters.standardDeviation * parameters.standardDeviation;
        requireNear(observed(Eigen::Index(i), Eigen::Index(j)), target, tolerance, label);
    };
    compareCovariance(center, center, "unconditional variance/stddev scaling mismatch");
    compareCovariance(positiveSlope, positiveSlope, "unconditional variance is not stationary");
    compareCovariance(center, positiveSlope, "rotated positive-slope covariance mismatch");
    compareCovariance(center, negativeSlope,
                      "rotated negative-slope covariance mismatch (possible abs-lag bug)");
}

} // namespace

int main() {
    const std::vector<std::pair<const char*, void (*)()>> tests{
        {"grid layout, bounds, full-rank conditioning", testGridLayoutBoundsAndFullRankConditioning},
        {"hard values and bilinear boundaries", testHardValuesAndBilinearBoundaries},
        {"validation and duplicate rules", testValidationAndDuplicateRules},
        {"seeds and concurrent generation", testSeedsAndConcurrentGeneration},
        {"header-only cross-translation-unit use", testHeaderOnlyAcrossTranslationUnits},
        {"embedding growth, limits, dependent constraints", testEmbeddingGrowthLimitsAndDependentConstraints},
        {"documented grid size", testDocumentedGridSize},
        {"spectral kernels, ranges, nugget", testSpectralKernelForAllVariogramsAndNuggets},
        {"selectable variograms, range, anisotropy", testSelectableVariogramsAndRangeAnisotropy},
        {"nugget and pure-white covariance", testNuggetAndPureWhiteCovariance},
        {"relative-weight trend and scale invariance", testRelativeWeightTrendAndScaleInvariance},
        {"conditional ensemble moments", testConditionalEnsembleMoments},
        {"unconditional rotated anisotropy", testUnconditionalRotatedAnisotropyAndScaling},
    };
    int failures = 0;
    for (const auto& test : tests) {
        try {
            test.second();
            std::cout << "[PASS] " << test.first << '\n';
        } catch (const std::exception& error) {
            ++failures;
            std::cerr << "[FAIL] " << test.first << ": " << error.what() << '\n';
        }
    }
    if (failures != 0) std::cerr << failures << " test group(s) failed\n";
    return failures == 0 ? 0 : 1;
}
