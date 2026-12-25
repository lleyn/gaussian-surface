#pragma once

#include "simulator_settings.h"

// Header-only C++17. Keep dependency configuration consistent across all .cpp files.
// Dependency configuration belongs to the consuming application.
#include <QtGlobal>
#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <Eigen/QR>
#include <pocketfft.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <queue>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// -----------------------------------------------------------------------------
// 1. Public data structures and API
// -----------------------------------------------------------------------------

namespace gaussian_surface {

struct Surface {
    // Node values: grid[iy * nx + ix], bottom-left first. Bounds are inclusive.
    std::vector<qreal> grid;
    qreal minx = 0;
    qreal maxx = 0;
    qreal miny = 0;
    qreal maxy = 0;
    std::size_t nx = 0;
    std::size_t ny = 0;
};

struct Point {
    qreal x = 0;
    qreal y = 0;
    qreal value = 0;
    // Exact target is always value. Relative weight controls the mean trend only.
    // Nonnegative; zero excludes the point from the trend, not from hard constraints.
    qreal weight = 1;
};

struct GenerationInfo {
    double maximumBindingCorrection = 0.0; // Physical units, after back-transform.
    double maximumPointError = 0.0;
    std::size_t bindingIterations = 0;
};

struct PreparationInfo {
    std::size_t embeddingNx = 0;
    std::size_t embeddingNy = 0;
    std::size_t controlPoints = 0; // After merging identical constraints.
};

class Simulator {
public:
    // Copies inputs. Throws invalid_argument for invalid data and runtime_error
    // for an infeasible/ill-conditioned model or exceeded computational limits.
    Simulator(const Surface& surface, const std::vector<Point>& points,
              const CovarianceParameters& covariance, const Limits& limits = {});

    Simulator(const Surface& surface, const std::vector<Point>& points,
              const VariogramParameters& variogram,
              const SimulationSettings& settings = {}, const Limits& limits = {});

    // Thread-safe concurrent calls on one prepared Simulator.
    // Repeated seeds reproduce a realization in the same build/environment.
    Surface generate(std::uint64_t seed) const;
    Surface generate() const;
    Surface generate(std::uint64_t seed, GenerationInfo* diagnostics) const;
    PreparationInfo info() const;

private:
    struct Impl;
    std::shared_ptr<const Impl> impl_;
    struct ConfiguredImpl;
    std::shared_ptr<const ConfiguredImpl> configured_;
};

} // namespace gaussian_surface

// -----------------------------------------------------------------------------
// 2. Grid validation and bilinear control constraints
// -----------------------------------------------------------------------------

namespace gaussian_surface::detail {

struct GridGeometry {
    std::size_t nx;
    std::size_t ny;
    double minx;
    double maxx;
    double miny;
    double maxy;
    double dx;
    double dy;
};

struct Observation {
    std::array<std::size_t, 4> nodes{};
    std::array<double, 4> weights{};
    double target = 0.0;
    double relativeWeight = 1.0; // Normalized by the mean after merging duplicates.
    double x = 0.0, y = 0.0; // Original coordinates, never snapped to a grid node.

    double evaluate(const std::vector<double>& values) const;
};

GridGeometry validateSurface(const Surface& surface);
std::vector<Observation> makeObservations(const GridGeometry& geometry,
                                         const std::vector<Point>& points,
                                         std::size_t maxPoints);

struct CellCoordinate {
    std::size_t index;
    double fraction;
};

inline CellCoordinate locate(double value, double lower, double upper,
                      double spacing, std::size_t count) {
    if (!std::isfinite(value) || value < lower || value > upper) {
        throw std::invalid_argument("Control point is outside the surface bounds");
    }
    const double position = (value - lower) / spacing;
    const auto index = std::min(static_cast<std::size_t>(position), count - 2);
    return {index, std::clamp(position - static_cast<double>(index), 0.0, 1.0)};
}

inline GridGeometry validateSurface(const Surface& surface) {
    if (surface.nx < 2 || surface.ny < 2 ||
        surface.nx > std::numeric_limits<std::size_t>::max() / surface.ny ||
        surface.grid.size() != surface.nx * surface.ny) {
        throw std::invalid_argument("Surface needs nx, ny >= 2 and grid.size() == nx * ny");
    }
    GridGeometry grid{surface.nx, surface.ny,
                      double(surface.minx), double(surface.maxx),
                      double(surface.miny), double(surface.maxy), 0.0, 0.0};
    if (!std::isfinite(grid.minx) || !std::isfinite(grid.maxx) ||
        !std::isfinite(grid.miny) || !std::isfinite(grid.maxy) ||
        grid.maxx <= grid.minx || grid.maxy <= grid.miny) {
        throw std::invalid_argument("Surface bounds must be finite and strictly ordered");
    }
    grid.dx = (grid.maxx - grid.minx) / double(grid.nx - 1);
    grid.dy = (grid.maxy - grid.miny) / double(grid.ny - 1);
    if (!std::isfinite(grid.dx) || !std::isfinite(grid.dy) || grid.dx <= 0 || grid.dy <= 0) {
        throw std::invalid_argument("Invalid surface spacing");
    }
    for (qreal value : surface.grid) {
        if (!std::isfinite(double(value))) {
            throw std::invalid_argument("Surface grid must contain only finite values");
        }
    }
    return grid;
}

inline double Observation::evaluate(const std::vector<double>& values) const {
    double result = 0.0;
    for (std::size_t k = 0; k < nodes.size(); ++k) {
        result += weights[k] * values[nodes[k]];
    }
    return result;
}

inline std::vector<Observation> makeObservations(const GridGeometry& grid,
                                         const std::vector<Point>& points,
                                         std::size_t maxPoints) {
    std::vector<Observation> observations;
    // Merge equal coordinates before factorization; never soften hard data.
    std::map<std::pair<double, double>, std::size_t> locations;
    for (std::size_t p = 0; p < points.size(); ++p) {
        const auto& point = points[p];
        const double target = double(point.value);
        const double weight = double(point.weight);
        if (!std::isfinite(target) || !std::isfinite(weight) || weight < 0.0) {
            throw std::invalid_argument("Point needs a finite value and finite nonnegative weight at index " + std::to_string(p));
        }
        const auto x = locate(double(point.x), grid.minx, grid.maxx, grid.dx, grid.nx);
        const auto y = locate(double(point.y), grid.miny, grid.maxy, grid.dy, grid.ny);
        const auto inserted = locations.emplace(std::make_pair(double(point.x), double(point.y)), observations.size());
        if (!inserted.second) {
            auto& existing = observations[inserted.first->second];
            if (existing.target != target) {
                throw std::invalid_argument("Conflicting targets at duplicate point " + std::to_string(p));
            }
            existing.relativeWeight = std::max(existing.relativeWeight, weight);
            continue;
        }
        if (observations.size() >= maxPoints) {
            throw std::runtime_error("Control point limit exceeded");
        }
        const std::size_t lowerLeft = y.index * grid.nx + x.index;
        observations.push_back({
            {lowerLeft, lowerLeft + 1, lowerLeft + grid.nx, lowerLeft + grid.nx + 1},
            {(1 - x.fraction) * (1 - y.fraction), x.fraction * (1 - y.fraction),
             (1 - x.fraction) * y.fraction, x.fraction * y.fraction},
            target, weight, double(point.x), double(point.y)
        });
    }
    if (!observations.empty()) {
        double largestWeight = 0.0;
        for (const auto& point : observations) {
            largestWeight = std::max(largestWeight, point.relativeWeight);
        }
        if (largestWeight == 0.0) {
            throw std::invalid_argument("At least one control point must have positive weight");
        }
        // Scale first so that even large input weights cannot overflow the mean.
        long double sum = 0.0L;
        for (const auto& point : observations) {
            sum += point.relativeWeight / largestWeight;
        }
        const double scaledMean = double(sum / observations.size());
        for (auto& point : observations) {
            point.relativeWeight = (point.relativeWeight / largestWeight) / scaledMean;
        }
    }
    return observations;
}
// -----------------------------------------------------------------------------
// 3. Variogram model, circulant embedding and FFT generator
// -----------------------------------------------------------------------------

// PocketFFT defines this macro for its default or caller-selected namespace.
namespace fft = ::POCKETFFT_NAMESPACE;

// Unit-variance correlation field. The Simulator applies standardDeviation.
class SpectralField {
public:
    SpectralField(const GridGeometry& grid, const CovarianceParameters& parameters,
                  std::size_t maxEmbeddingNodes);

    std::vector<double> sample(std::uint64_t seed) const;
    std::vector<double> multiplyCovariance(const std::vector<double>& values) const;
    double covariance(std::size_t firstNode, std::size_t secondNode) const;

    std::size_t nx() const { return nx_; }
    std::size_t ny() const { return ny_; }

private:
    using Buffer = std::vector<std::complex<double>>;
    void transform(Buffer& buffer, bool forward) const;
    std::vector<double> crop(const Buffer& buffer) const;

    GridGeometry grid_;
    std::size_t nx_ = 0;
    std::size_t ny_ = 0;
    std::vector<double> spectrum_;
    // Effective covariance after removing only roundoff-negative eigenvalues.
    std::vector<double> kernel_;
};

inline constexpr double pi = 3.14159265358979323846;
// При r = 1 у каждой из этих моделей остаётся 5 % структурной корреляции.
inline constexpr double rangeFactor = 2.995732273553991; // −ln(0.05)
inline constexpr double matern32RangeFactor = 4.743864518390578; // (1 + a) exp(−a) = 0.05
inline constexpr double spectralTolerance = 1e-12;

inline void validateCovariance(const CovarianceParameters& p) {
    if (!std::isfinite(p.standardDeviation) || p.standardDeviation <= 0 ||
        !std::isfinite(p.range) || p.range <= 0 ||
        !std::isfinite(p.anisotropyRatio) || p.anisotropyRatio <= 0 || p.anisotropyRatio > 1 ||
        !std::isfinite(p.azimuthDegrees)) {
        throw std::invalid_argument("Covariance needs positive deviation and range, anisotropyRatio in (0, 1], finite angle");
    }
    const double variance = p.standardDeviation * p.standardDeviation;
    if (!std::isfinite(variance) || variance <= 0 ||
        !std::isfinite(p.nugget) || p.nugget < 0 || p.nugget > variance) {
        throw std::invalid_argument("Nugget must be in [0, standardDeviation^2], with finite positive total variance");
    }
    if (p.range * p.anisotropyRatio <= 0) {
        throw std::invalid_argument("Minor-axis range underflows");
    }
    switch (p.variogram) {
    case VariogramType::Matern32:
    case VariogramType::Exponential:
    case VariogramType::Gaussian:
    case VariogramType::Spherical:
        break;
    default:
        throw std::invalid_argument("Unknown variogram type");
    }
}

inline std::size_t expandedSize(std::size_t size) {
    if (size > std::numeric_limits<std::size_t>::max() / 2) {
        throw std::runtime_error("FFT embedding size overflow");
    }
    return 2 * size - 1;
}

// Odd dimensions avoid ambiguous Nyquist lags for rotated anisotropy.
inline double signedLag(std::size_t index, std::size_t size, double spacing) {
    const double steps = index <= size / 2 ? double(index) : -double(size - index);
    const double lag = steps * spacing;
    if (!std::isfinite(lag)) {
        throw std::invalid_argument("FFT embedding coordinates overflow");
    }
    return lag;
}

inline double structuredCorrelation(double r, VariogramType type) {
    if (!std::isfinite(r)) {
        return 0.0;
    }
    switch (type) {
    case VariogramType::Matern32: {
        const double t = matern32RangeFactor * r;
        return std::isfinite(t) ? (1.0 + t) * std::exp(-t) : 0.0;
    }
    case VariogramType::Exponential:
        return std::exp(-rangeFactor * r);
    case VariogramType::Gaussian:
        return std::exp(-rangeFactor * r * r);
    case VariogramType::Spherical:
        // Equivalent to 1 - 1.5*r + 0.5*r^3, stable near the cutoff.
        return r < 1.0 ? (1.0 - r) * (1.0 - r) * (1.0 + 0.5 * r) : 0.0;
    default:
        throw std::invalid_argument("Unknown variogram type");
    }
}

inline double correlationAtLag(double x, double y, const CovarianceParameters& p,
                               double cosine, double sine, double structuredFraction) {
    if (x == 0.0 && y == 0.0) {
        return 1.0; // Structured variance + independent nodal nugget.
    }
    if (structuredFraction == 0.0) {
        return 0.0; // Pure nugget: independent values at distinct grid nodes.
    }
    const double along = (cosine * x + sine * y) / p.range;
    const double across = (-sine * x + cosine * y) / (p.range * p.anisotropyRatio);
    return structuredFraction * structuredCorrelation(std::hypot(along, across), p.variogram);
}

inline SpectralField::SpectralField(const GridGeometry& grid, const CovarianceParameters& p,
                             std::size_t maxEmbeddingNodes) : grid_(grid) {
    validateCovariance(p);
    nx_ = expandedSize(grid.nx);
    ny_ = expandedSize(grid.ny);
    const double angle = std::remainder(p.azimuthDegrees, 360.0) * pi / 180.0;
    const double cosine = std::cos(angle);
    const double sine = std::sin(angle);
    const double variance = p.standardDeviation * p.standardDeviation;
    const double structuredFraction = (variance - p.nugget) / variance;

    for (;;) {
        if (nx_ > maxEmbeddingNodes / ny_) {
            throw std::runtime_error("No valid FFT embedding within maxEmbeddingNodes; increase limit or reduce range");
        }
        const std::size_t count = nx_ * ny_;
        if (count > std::size_t(std::numeric_limits<std::ptrdiff_t>::max()) / sizeof(std::complex<double>)) {
            throw std::runtime_error("FFT embedding exceeds addressable byte span");
        }
        Buffer buffer(count);
        for (std::size_t y = 0; y < ny_; ++y) {
            for (std::size_t x = 0; x < nx_; ++x) {
                buffer[y * nx_ + x] = correlationAtLag(
                    signedLag(x, nx_, grid.dx), signedLag(y, ny_, grid.dy),
                    p, cosine, sine, structuredFraction);
            }
        }
        transform(buffer, true);

        double largest = 0.0;
        double smallest = 0.0;
        double imaginary = 0.0;
        for (const auto& value : buffer) {
            largest = std::max(largest, std::abs(value.real()));
            smallest = std::min(smallest, value.real());
            imaginary = std::max(imaginary, std::abs(value.imag()));
        }
        const double tolerance = spectralTolerance * std::max(1.0, largest);
        if (imaginary > tolerance) {
            throw std::runtime_error("FFT covariance lost central symmetry");
        }
        if (smallest < -tolerance) {
            nx_ = expandedSize(nx_);
            ny_ = expandedSize(ny_);
            continue;
        }

        spectrum_.resize(count);
        // Pair opposite frequencies to preserve exact Hermitian symmetry.
        for (std::size_t y = 0; y < ny_; ++y) {
            for (std::size_t x = 0; x < nx_; ++x) {
                const std::size_t opposite = ((ny_ - y) % ny_) * nx_ + (nx_ - x) % nx_;
                spectrum_[y * nx_ + x] = std::max(0.0,
                    0.5 * (buffer[y * nx_ + x].real() + buffer[opposite].real()));
            }
        }
        long double spectrumSum = 0.0L;
        for (double value : spectrum_) {
            spectrumSum += value;
        }
        const double effectiveVariance = double(spectrumSum / count);
        if (!std::isfinite(effectiveVariance) || effectiveVariance <= 0.0) {
            throw std::runtime_error("Invalid FFT covariance variance");
        }
        for (std::size_t i = 0; i < count; ++i) {
            spectrum_[i] /= effectiveVariance;
            buffer[i] = spectrum_[i];
        }
        transform(buffer, false);
        kernel_.resize(count);
        for (std::size_t i = 0; i < count; ++i) {
            kernel_[i] = buffer[i].real();
        }
        return;
    }
}

inline void SpectralField::transform(Buffer& buffer, bool forward) const {
    const fft::shape_t shape{ny_, nx_};
    const fft::stride_t strides{
        static_cast<std::ptrdiff_t>(nx_ * sizeof(std::complex<double>)),
        static_cast<std::ptrdiff_t>(sizeof(std::complex<double>))};
    const fft::shape_t axes{0, 1};
    const double scale = forward ? 1.0 : 1.0 / double(buffer.size());
    fft::c2c(shape, strides, strides, axes, forward,
                                  buffer.data(), buffer.data(), scale, 1);
}

inline std::vector<double> SpectralField::crop(const Buffer& buffer) const {
    std::vector<double> result(grid_.nx * grid_.ny);
    for (std::size_t y = 0; y < grid_.ny; ++y) {
        for (std::size_t x = 0; x < grid_.nx; ++x) {
            result[y * grid_.nx + x] = buffer[y * nx_ + x].real();
        }
    }
    return result;
}

inline std::vector<double> SpectralField::sample(std::uint64_t seed) const {
    std::mt19937_64 random(seed);
    std::normal_distribution<double> normal;
    Buffer buffer(spectrum_.size());
    for (auto& value : buffer) {
        value = normal(random);
    }
    // Real white noise -> FFT -> sqrt(spectrum) -> inverse FFT / M.
    transform(buffer, true);
    for (std::size_t i = 0; i < buffer.size(); ++i) {
        buffer[i] *= std::sqrt(spectrum_[i]);
    }
    transform(buffer, false);
    return crop(buffer);
}

inline std::vector<double> SpectralField::multiplyCovariance(const std::vector<double>& values) const {
    Buffer buffer(spectrum_.size(), 0.0);
    for (std::size_t y = 0; y < grid_.ny; ++y) {
        for (std::size_t x = 0; x < grid_.nx; ++x) {
            buffer[y * nx_ + x] = values[y * grid_.nx + x];
        }
    }
    transform(buffer, true);
    for (std::size_t i = 0; i < buffer.size(); ++i) {
        buffer[i] *= spectrum_[i];
    }
    transform(buffer, false);
    return crop(buffer);
}

inline double SpectralField::covariance(std::size_t a, std::size_t b) const {
    const std::size_t ax = a % grid_.nx, ay = a / grid_.nx;
    const std::size_t bx = b % grid_.nx, by = b / grid_.nx;
    const std::size_t x = ax >= bx ? ax - bx : nx_ - (bx - ax);
    const std::size_t y = ay >= by ? ay - by : ny_ - (by - ay);
    return kernel_[y * nx_ + x];
}

} // namespace gaussian_surface::detail

// -----------------------------------------------------------------------------
// 4. Gaussian conditioning and public method definitions
// -----------------------------------------------------------------------------

namespace gaussian_surface {

struct Simulator::Impl {
    Surface base;
    std::vector<double> mean;
    double deviation;
    std::vector<detail::Observation> observations;
    detail::SpectralField field;
    Eigen::LLT<Eigen::MatrixXd> factor;
    Eigen::VectorXd standardizedTargets;

    Impl(const Surface& surface, const std::vector<Point>& points,
         const CovarianceParameters& covariance, const Limits& limits)
        : base(surface), mean(surface.grid.begin(), surface.grid.end()),
          deviation(covariance.standardDeviation),
          observations(detail::makeObservations(detail::validateSurface(surface),
                                                 points, limits.maxControlPoints)),
          field(detail::validateSurface(surface), covariance, limits.maxEmbeddingNodes) {
        prepareConditioning();
    }

    static Eigen::Vector3d trendBasis(const Surface& base, std::size_t node) {
        return {1.0,
                2.0 * double(node % base.nx) / double(base.nx - 1) - 1.0,
                2.0 * double(node / base.nx) / double(base.ny - 1) - 1.0};
    }

    static void applyWeightedTrend(const Surface& base, std::vector<double>& mean,
                                   const std::vector<detail::Observation>& observations) {
        std::size_t activeCount = 0;
        double firstWeight = 0.0;
        bool equalWeights = true;
        for (const auto& point : observations) {
            if (point.relativeWeight == 0.0) continue;
            if (activeCount == 0) firstWeight = point.relativeWeight;
            else if (point.relativeWeight != firstWeight) equalWeights = false;
            ++activeCount;
        }
        if (equalWeights) return; // Includes a single active point; preserve the base exactly.

        const auto count = static_cast<Eigen::Index>(activeCount);
        Eigen::MatrixXd design(count, 3);
        Eigen::VectorXd residuals(count), influence(count);
        Eigen::Index row = 0;
        for (const auto& point : observations) {
            if (point.relativeWeight == 0.0) continue;
            design.row(row).setZero();
            for (std::size_t k = 0; k < 4; ++k) {
                design.row(row) += point.weights[k] * trendBasis(base, point.nodes[k]).transpose();
            }
            residuals[row] = point.target - point.evaluate(mean);
            influence[row] = point.relativeWeight;
            ++row;
        }
        if (!residuals.allFinite()) {
            throw std::invalid_argument("Control residual overflows during trend preparation");
        }
        const double residualScale = residuals.cwiseAbs().maxCoeff();
        if (residualScale == 0.0) return;
        residuals /= residualScale;

        // WLS minimizes sum(q_i * error_i^2), hence sqrt(q_i) scales the rows.
        Eigen::MatrixXd weightedDesign = design;
        Eigen::VectorXd weightedResiduals = residuals;
        for (Eigen::Index i = 0; i < count; ++i) {
            const double scale = std::sqrt(influence[i]);
            weightedDesign.row(i) *= scale;
            weightedResiduals[i] *= scale;
        }
        Eigen::ColPivHouseholderQR<Eigen::MatrixXd> weightedFit(weightedDesign);
        Eigen::ColPivHouseholderQR<Eigen::MatrixXd> equalFit(design);
        weightedFit.setThreshold(1e-10);
        equalFit.setThreshold(1e-10);
        Eigen::Vector3d delta = Eigen::Vector3d::Zero();
        if (weightedFit.rank() == 3 && equalFit.rank() == 3) {
            delta = weightedFit.solve(weightedResiduals) - equalFit.solve(residuals);
        } else {
            // Both fits use the same constant basis when a plane cannot be resolved.
            delta[0] = influence.dot(residuals) / influence.sum() - residuals.mean();
        }
        delta *= residualScale;
        if (!delta.allFinite()) {
            throw std::runtime_error("Weighted trend coefficients overflow");
        }
        for (std::size_t i = 0; i < mean.size(); ++i) {
            mean[i] += trendBasis(base, i).dot(delta);
            if (!std::isfinite(mean[i])) {
                throw std::runtime_error("Weighted mean surface overflows");
            }
        }
    }

    void prepareConditioning() {
        if (observations.size() > std::size_t(std::numeric_limits<Eigen::Index>::max())) {
            throw std::runtime_error("Too many observations for Eigen");
        }
        const auto count = static_cast<Eigen::Index>(observations.size());
        standardizedTargets.resize(count);
        if (count == 0) {
            return;
        }
        applyWeightedTrend(base, mean, observations);
        Eigen::MatrixXd matrix(count, count);
        for (Eigen::Index i = 0; i < count; ++i) {
            const auto& a = observations[std::size_t(i)];
            standardizedTargets[i] = (a.target - a.evaluate(mean)) / deviation;
            for (Eigen::Index j = 0; j <= i; ++j) {
                const auto& b = observations[std::size_t(j)];
                double value = 0.0;
                // H * C * H^T: the same grid covariance as the FFT sampler.
                for (std::size_t u = 0; u < 4; ++u) {
                    for (std::size_t v = 0; v < 4; ++v) {
                        value += a.weights[u] * b.weights[v] * field.covariance(a.nodes[u], b.nodes[v]);
                    }
                }
                matrix(i, j) = matrix(j, i) = value;
            }
        }
        if (!standardizedTargets.allFinite()) {
            throw std::invalid_argument("Control residual divided by deviation overflows");
        }
        factor.compute(matrix);
        if (factor.info() != Eigen::Success || !std::isfinite(factor.rcond()) || factor.rcond() < 1e-12) {
            throw std::runtime_error("Dependent or ill-conditioned control constraints; remove redundant points or adjust covariance");
        }
    }

    Surface generate(std::uint64_t seed) const {
        auto residual = field.sample(seed);
        if (!observations.empty()) {
            Eigen::VectorXd difference = standardizedTargets;
            for (std::size_t i = 0; i < observations.size(); ++i) {
                difference[static_cast<Eigen::Index>(i)] -= observations[i].evaluate(residual);
            }
            const Eigen::VectorXd coefficients = factor.solve(difference);
            if (!coefficients.allFinite()) {
                throw std::runtime_error("Non-finite conditioning solution");
            }
            std::vector<double> scattered(mean.size(), 0.0);
            for (std::size_t i = 0; i < observations.size(); ++i) {
                const auto& point = observations[i];
                for (std::size_t k = 0; k < 4; ++k) {
                    scattered[point.nodes[k]] += point.weights[k] * coefficients[static_cast<Eigen::Index>(i)];
                }
            }
            const auto correction = field.multiplyCovariance(scattered);
            for (std::size_t i = 0; i < residual.size(); ++i) {
                residual[i] += correction[i];
            }
        }

        Surface result = base;
        for (std::size_t i = 0; i < residual.size(); ++i) {
            const double value = mean[i] + deviation * residual[i];
            if (!std::isfinite(value) || std::abs(value) > double(std::numeric_limits<qreal>::max())) {
                throw std::runtime_error("Generated value is not representable as qreal");
            }
            result.grid[i] = static_cast<qreal>(value);
            residual[i] = double(result.grid[i]); // Validate the returned representation.
        }
        for (std::size_t i = 0; i < observations.size(); ++i) {
            const auto& point = observations[i];
            double scale = std::max(1.0, std::abs(point.target));
            for (std::size_t k = 0; k < 4; ++k) {
                scale = std::max(scale, std::abs(residual[point.nodes[k]]));
            }
            const double tolerance = 1e-8 + std::max(1e-10, 32.0 * double(std::numeric_limits<qreal>::epsilon())) * scale;
            if (std::abs(point.evaluate(residual) - point.target) > tolerance) {
                throw std::runtime_error("Hard conditioning tolerance exceeded at point " + std::to_string(i));
            }
        }
        return result;
    }
};

} // namespace gaussian_surface

// -----------------------------------------------------------------------------
// 5. Physical distributions and normal-score transform (new settings API)
// -----------------------------------------------------------------------------
namespace gaussian_surface::detail {

inline double normalCdf(double value) {
    return 0.5 * std::erfc(-value / std::sqrt(2.0));
}

// Bisection is used only for control scores and bounded-Normal back-transform.
// Finite endpoint scores avoid infinities in local kriging systems.
inline double normalQuantile(double probability) {
    if (!std::isfinite(probability)) throw std::invalid_argument("Non-finite distribution probability");
    probability = std::clamp(probability, 1e-15, 1.0 - 1e-15);
    double lo = -9.0, hi = 9.0;
    for (unsigned i = 0; i < 60; ++i) {
        const double mid = (lo + hi) * 0.5;
        if (normalCdf(mid) < probability) lo = mid;
        else hi = mid;
    }
    return (lo + hi) * 0.5;
}

class ScoreTransform {
    DistributionSettings settings_;
    std::vector<double> values_, probabilities_;
    double mean_ = 0.0, deviation_ = 1.0;
    double cdfLo_ = 0.0, cdfHi_ = 1.0;
    bool constant_ = false, boundedNormal_ = false;

    static double interpolate(double x, double a, double b, double u, double v) {
        if (a == b) return u;
        // Scale the fraction if a and b span almost the whole double range.
        const double width = b - a;
        const double fraction = std::isfinite(width) ? (x - a) / width :
            (x * 0.5 - a * 0.5) / (b * 0.5 - a * 0.5);
        const double t = std::clamp(fraction, 0.0, 1.0);
        return (1.0 - t) * u + t * v;
    }

public:
    double lower = -std::numeric_limits<double>::infinity();
    double upper = std::numeric_limits<double>::infinity();
    bool isConstant() const { return constant_; }

    ScoreTransform(const DistributionSettings& settings, std::vector<double> data)
        : settings_(settings) {
        if (settings.minimum) lower = *settings.minimum;
        if (settings.maximum) upper = *settings.maximum;
        if ((settings.minimum && !std::isfinite(lower)) ||
            (settings.maximum && !std::isfinite(upper)) || lower > upper) {
            throw std::invalid_argument("Invalid physical output bounds");
        }
        for (double value : data) {
            if (!std::isfinite(value) || value < lower || value > upper)
                throw std::invalid_argument("A control value/residual is outside output bounds");
        }
        if (settings.type == DistributionType::Empirical) {
            if (data.empty()) throw std::invalid_argument("Empirical distribution needs control data");
            std::sort(data.begin(), data.end());
            if (!settings.minimum) lower = data.front();
            if (!settings.maximum) upper = data.back();
            for (std::size_t i = 0; i < data.size();) {
                std::size_t end = i + 1;
                while (end < data.size() && data[end] == data[i]) ++end;
                values_.push_back(data[i]);
                probabilities_.push_back((double(i) + double(end)) / (2.0 * double(data.size())));
                i = end;
            }
            constant_ = values_.size() == 1;
            mean_ = values_.front();
        } else if (settings.type == DistributionType::Normal) {
            mean_ = settings.mean;
            deviation_ = settings.standardDeviation;
            if (settings.estimateNormal) {
                if (data.empty()) throw std::invalid_argument("Estimating Normal distribution needs control data");
                // Stable centered calculation; an additive datum does not change SD.
                long double sum = 0.0L;
                for (double v : data) sum += static_cast<long double>(v) - data.front();
                mean_ = data.front() + double(sum / data.size());
                double norm = 0.0;
                for (double v : data) norm = std::hypot(norm, v - mean_);
                deviation_ = norm / std::sqrt(double(data.size()));
            }
            if (!std::isfinite(mean_) || !std::isfinite(deviation_) || deviation_ < 0)
                throw std::invalid_argument("Invalid Normal mean or standard deviation");
            constant_ = deviation_ == 0.0;
            if (constant_) {
                if (mean_ < lower || mean_ > upper)
                    throw std::invalid_argument("Constant Normal mean is outside output bounds");
                for (double v : data) if (v != mean_)
                    throw std::invalid_argument("Zero Normal deviation conflicts with controls");
            }
            boundedNormal_ = settings.minimum.has_value() || settings.maximum.has_value();
            if (boundedNormal_ && !constant_) {
                cdfLo_ = normalCdf((lower - mean_) / deviation_);
                cdfHi_ = normalCdf((upper - mean_) / deviation_);
                if (cdfHi_ - cdfLo_ < 1e-14)
                    throw std::invalid_argument("Normal probability within bounds is numerically unresolved");
            }
        } else throw std::invalid_argument("Unknown distribution type");
    }

    double forward(double value) const {
        if (constant_) return 0.0;
        if (settings_.type == DistributionType::Normal) {
            const double score = (value - mean_) / deviation_;
            return boundedNormal_ ? normalQuantile((normalCdf(score) - cdfLo_) / (cdfHi_ - cdfLo_)) : score;
        }
        auto it = std::lower_bound(values_.begin(), values_.end(), value);
        if (it == values_.begin()) return normalQuantile(probabilities_.front());
        if (it == values_.end()) return normalQuantile(probabilities_.back());
        const std::size_t i = std::size_t(it - values_.begin());
        return normalQuantile(interpolate(value, values_[i-1], values_[i], probabilities_[i-1], probabilities_[i]));
    }

    double inverse(double score) const {
        if (constant_) return mean_;
        if (settings_.type == DistributionType::Normal) {
            if (!boundedNormal_) return mean_ + deviation_ * score;
            const double p = cdfLo_ + (cdfHi_ - cdfLo_) * normalCdf(score);
            return std::clamp(mean_ + deviation_ * normalQuantile(p), lower, upper);
        }
        const double p = normalCdf(score);
        auto it = std::lower_bound(probabilities_.begin(), probabilities_.end(), p);
        if (it == probabilities_.begin())
            return interpolate(p, 0.0, probabilities_.front(), lower, values_.front());
        if (it == probabilities_.end())
            return interpolate(p, probabilities_.back(), 1.0, values_.back(), upper);
        const std::size_t i = std::size_t(it - probabilities_.begin());
        return interpolate(p, probabilities_[i-1], probabilities_[i], values_[i-1], values_[i]);
    }
};

inline CovarianceParameters scoreCovariance(const VariogramParameters& v) {
    if (!std::isfinite(v.totalSill) || v.totalSill <= 0 ||
        !std::isfinite(v.nugget) || v.nugget < 0 || v.nugget > v.totalSill ||
        !std::isfinite(v.majorRange) || !std::isfinite(v.minorRange) ||
        v.majorRange <= 0 || v.minorRange <= 0 || v.minorRange > v.majorRange)
        throw std::invalid_argument("Invalid total sill or major/minor ranges");
    CovarianceParameters p;
    p.variogram = v.type;
    p.standardDeviation = std::sqrt(v.totalSill);
    // sqrt(sill)^2 can round down: preserve the fraction for a pure nugget.
    p.nugget = (v.nugget / v.totalSill) * (p.standardDeviation * p.standardDeviation);
    p.range = v.majorRange;
    p.anisotropyRatio = v.minorRange / v.majorRange;
    p.azimuthDegrees = -v.azimuthDegrees;
    validateCovariance(p);
    return p;
}

// -----------------------------------------------------------------------------
// 6. Deterministic nearest-neighbor search and coarse-to-fine SGS path
// -----------------------------------------------------------------------------
struct SearchLocation { double x = 0, y = 0; std::size_t id = 0; };
using Neighbor = std::pair<double, std::size_t>; // Distance squared, stable ID.

class NeighborTree {
    std::vector<SearchLocation> entries_;
    static double axis(const SearchLocation& p, unsigned level) { return level % 2 ? p.y : p.x; }
    void build(std::size_t begin, std::size_t end, unsigned level) {
        if (begin == end) return;
        const auto middle = begin + (end - begin) / 2;
        std::nth_element(entries_.begin() + begin, entries_.begin() + middle, entries_.begin() + end,
            [level](const auto& a, const auto& b) {
                return axis(a, level) == axis(b, level) ? a.id < b.id : axis(a, level) < axis(b, level);
            });
        build(begin, middle, level + 1);
        build(middle + 1, end, level + 1);
    }
    template<class Active>
    void visit(std::size_t begin, std::size_t end, unsigned level, const SearchLocation& query,
               double radius2, std::size_t count, Active& active,
               std::priority_queue<Neighbor>& heap) const {
        if (begin == end) return;
        const auto middle = begin + (end - begin) / 2;
        const auto& p = entries_[middle];
        const double dx = p.x-query.x, dy = p.y-query.y;
        const Neighbor candidate{dx*dx + dy*dy, p.id};
        if (candidate.first <= radius2 && active(p.id)) {
            if (heap.size() < count) heap.push(candidate);
            else if (candidate < heap.top()) { heap.pop(); heap.push(candidate); }
        }
        const double delta = axis(query, level) - axis(p, level);
        const auto nearBegin = delta < 0 ? begin : middle+1;
        const auto nearEnd = delta < 0 ? middle : end;
        visit(nearBegin, nearEnd, level+1, query, radius2, count, active, heap);
        const double cutoff = heap.size() == count ? std::min(radius2, heap.top().first) : radius2;
        if (delta*delta <= cutoff) {
            visit(delta < 0 ? middle+1 : begin, delta < 0 ? end : middle,
                  level+1, query, radius2, count, active, heap);
        }
    }
public:
    NeighborTree() = default;
    explicit NeighborTree(std::vector<SearchLocation> entries) : entries_(std::move(entries)) {
        build(0, entries_.size(), 0);
    }
    template<class Active>
    std::vector<Neighbor> nearest(const SearchLocation& p, double radius, std::size_t count, Active active) const {
        std::priority_queue<Neighbor> heap;
        if (count) visit(0, entries_.size(), 0, p, radius*radius, count, active, heap);
        std::vector<Neighbor> result(heap.size());
        for (std::size_t i = result.size(); i > 0; --i) { result[i-1] = heap.top(); heap.pop(); }
        return result;
    }
};

inline std::vector<std::size_t> simulationPath(const GridGeometry& grid,
                                             const SearchSettings& settings, std::mt19937_64& random) {
    const unsigned levels = settings.multigrid ? settings.refinements : 0;
    std::vector<std::size_t> path;
    path.reserve(grid.nx * grid.ny);
    for (unsigned level = levels + 1; level-- > 0;) {
        const std::size_t step = std::size_t(1) << level;
        const auto start = path.size();
        for (std::size_t y = 0; y < grid.ny; y += step)
            for (std::size_t x = 0; x < grid.nx; x += step) {
                if (level != levels && (x / step) % 2 == 0 && (y / step) % 2 == 0) continue;
                path.push_back(y * grid.nx + x);
            }
        std::shuffle(path.begin() + start, path.end(), random);
    }
    return path;
}

// -----------------------------------------------------------------------------
// 7. Physical bilinear binding, optionally with bounds (Dykstra projection)
// -----------------------------------------------------------------------------
class PhysicalBinding {
    std::vector<Observation> rows_;
    std::vector<std::size_t> nodes_;
    std::vector<double> lower_, upper_;
    Eigen::CompleteOrthogonalDecomposition<Eigen::MatrixXd> gram_;
public:
    PhysicalBinding(const std::vector<Observation>& observations, const std::vector<double>& base,
                    double lower, double upper) : rows_(observations) {
        for (const auto& row : rows_)
            for (std::size_t k = 0; k < 4; ++k) if (row.weights[k] != 0) nodes_.push_back(row.nodes[k]);
        std::sort(nodes_.begin(), nodes_.end());
        nodes_.erase(std::unique(nodes_.begin(), nodes_.end()), nodes_.end());
        for (auto& row : rows_)
            for (std::size_t k = 0; k < 4; ++k)
                row.nodes[k] = row.weights[k] == 0 ? 0 :
                    std::size_t(std::lower_bound(nodes_.begin(), nodes_.end(), row.nodes[k]) - nodes_.begin());
        std::vector<double> baseSupport;
        for (auto node : nodes_) {
            baseSupport.push_back(base[node]);
            lower_.push_back(base[node] + lower);
            upper_.push_back(base[node] + upper);
        }
        const auto fix = [&](std::size_t node, double value) {
            if (value < lower_[node] || value > upper_[node])
                throw std::invalid_argument("Incompatible fixed nodes and physical bounds");
            lower_[node] = upper_[node] = value;
        };
        for (const auto& row : rows_) {
            const double quantity = row.target - row.evaluate(baseSupport);
            for (std::size_t k = 0; k < 4; ++k) {
                if (row.weights[k] == 0) continue;
                const auto node = row.nodes[k];
                // A convex bilinear average at a bound forces every contributing
                // node to that bound. Eliminate these degrees of freedom exactly.
                if (std::isfinite(lower) && quantity == lower) fix(node, baseSupport[node] + lower);
                if (std::isfinite(upper) && quantity == upper) fix(node, baseSupport[node] + upper);
                if (row.weights[k] == 1) fix(node, row.target);
            }
        }
        const auto count = static_cast<Eigen::Index>(rows_.size());
        Eigen::MatrixXd matrix = Eigen::MatrixXd::Zero(count, count);
        for (Eigen::Index i = 0; i < count; ++i)
            for (Eigen::Index j = 0; j <= i; ++j) {
                double value = 0;
                for (std::size_t a = 0; a < 4; ++a)
                    for (std::size_t b = 0; b < 4; ++b)
                        if (rows_[std::size_t(i)].nodes[a] == rows_[std::size_t(j)].nodes[b] &&
                            lower_[rows_[std::size_t(i)].nodes[a]] != upper_[rows_[std::size_t(i)].nodes[a]])
                            value += rows_[std::size_t(i)].weights[a] * rows_[std::size_t(j)].weights[b];
                matrix(i,j) = matrix(j,i) = value;
            }
        if (count) { gram_.setThreshold(1e-12); gram_.compute(matrix); }
    }

    void apply(std::vector<double>& values, GenerationInfo& info) const {
        if (rows_.empty()) return;
        std::vector<double> x(nodes_.size()), original(nodes_.size());
        for (std::size_t i = 0; i < nodes_.size(); ++i) {
            original[i] = values[nodes_[i]];
            x[i] = std::clamp(original[i], lower_[i], upper_[i]);
        }
        std::vector<double> affineDual(x.size(), 0.0), boxDual(x.size(), 0.0), y(x.size());
        double scale = 1.0;
        for (const auto& row : rows_) scale = std::max(scale, std::abs(row.target));
        const auto tolerance = [&]() {
            double magnitude = scale;
            for (double value : x) magnitude = std::max(magnitude, std::abs(value));
            return 1e-9 + 1e-11 * scale + 64 * std::numeric_limits<double>::epsilon() * magnitude;
        };
        const auto error = [&]() {
            double result = 0.0;
            for (const auto& row : rows_) result = std::max(result, std::abs(row.evaluate(x) - row.target));
            return result;
        };
        for (std::size_t iteration = 0; error() > tolerance(); ++iteration) {
            if (iteration == 10000)
                throw std::runtime_error("Bilinear controls and output bounds are incompatible or projection did not converge");
            for (std::size_t i = 0; i < x.size(); ++i) y[i] = x[i] + affineDual[i];
            Eigen::VectorXd residual(static_cast<Eigen::Index>(rows_.size()));
            for (std::size_t i = 0; i < rows_.size(); ++i)
                residual[static_cast<Eigen::Index>(i)] = rows_[i].target - rows_[i].evaluate(y);
            const Eigen::VectorXd alpha = gram_.solve(residual);
            if (!alpha.allFinite()) throw std::runtime_error("Non-finite physical binding solution");
            std::fill(affineDual.begin(), affineDual.end(), 0.0);
            for (std::size_t i = 0; i < rows_.size(); ++i)
                for (std::size_t k = 0; k < 4; ++k)
                    if (lower_[rows_[i].nodes[k]] != upper_[rows_[i].nodes[k]])
                        affineDual[rows_[i].nodes[k]] -= rows_[i].weights[k] * alpha[static_cast<Eigen::Index>(i)];
            for (const auto& row : rows_) {
                if (std::abs(row.evaluate(y) - row.evaluate(affineDual) - row.target) > tolerance())
                    throw std::runtime_error("Inconsistent or numerically unresolved bilinear controls");
            }
            for (std::size_t i = 0; i < x.size(); ++i) {
                const double proposed = y[i] - affineDual[i] + boxDual[i];
                x[i] = std::clamp(proposed, lower_[i], upper_[i]);
                boxDual[i] = proposed - x[i];
                if (!std::isfinite(x[i])) throw std::runtime_error("Physical binding overflows");
            }
            info.bindingIterations = iteration + 1;
        }
        for (std::size_t i = 0; i < x.size(); ++i) {
            info.maximumBindingCorrection = std::max(info.maximumBindingCorrection, std::abs(x[i] - original[i]));
            values[nodes_[i]] = x[i];
        }
    }
};

} // namespace gaussian_surface::detail

namespace gaussian_surface {

// -----------------------------------------------------------------------------
// 8. Configured pipeline: distribution -> SGS/FFT -> inverse -> physical binding
// -----------------------------------------------------------------------------
struct Simulator::ConfiguredImpl {
    Surface surface;
    detail::GridGeometry grid;
    SimulationSettings settings;
    CovarianceParameters covariance;
    std::vector<detail::Observation> observations;
    std::vector<double> physicalBase, mean;
    std::unique_ptr<detail::ScoreTransform> transform;
    std::unique_ptr<detail::PhysicalBinding> binding;
    std::shared_ptr<const Impl> spectral;
    std::vector<double> scores;
    std::vector<detail::SearchLocation> pointLocations;
    detail::NeighborTree dataTree, nodeTree;
    std::vector<bool> hardNodes;
    double cosine = 1.0, sine = 0.0, structuredFraction = 1.0;

    static void validateSettings(const SimulationSettings& s) {
        if (s.method != SimulationMethod::SequentialGaussian && s.method != SimulationMethod::Spectral)
            throw std::invalid_argument("Unknown simulation method");
        if (s.input != InputMode::PointsOnly && s.input != InputMode::BaseResiduals)
            throw std::invalid_argument("Unknown input mode");
        if (s.kriging != KrigingType::Simple && s.kriging != KrigingType::Ordinary)
            throw std::invalid_argument("Unknown kriging type");
        if (s.method == SimulationMethod::Spectral && s.kriging != KrigingType::Simple)
            throw std::invalid_argument("Spectral method supports Simple kriging only");
        const auto& search = s.search;
        if (search.mode != SearchMode::Separate && search.mode != SearchMode::Combined)
            throw std::invalid_argument("Unknown search mode");
        if (!std::isfinite(search.radiusMultiplier) || search.radiusMultiplier <= 0 ||
            !std::isfinite(search.radiusMultiplier * search.radiusMultiplier) || search.refinements > maximumGridRefinements)
            throw std::invalid_argument("Invalid search radius or multigrid refinements (maximum 20)");
        if (s.method == SimulationMethod::SequentialGaussian) {
            if (search.mode == SearchMode::Combined) {
                if (search.maxCombined == 0 || search.maxCombined > maximumSearchNeighbors)
                    throw std::invalid_argument("maxCombined must be in [1, 256]");
            } else if (search.maxData > maximumSearchNeighbors || search.maxSimulated > maximumSearchNeighbors ||
                       search.maxData + search.maxSimulated == 0 ||
                       search.maxData + search.maxSimulated > maximumSearchNeighbors || search.minData > search.maxData) {
                throw std::invalid_argument("Invalid separate search limits (total maximum 256)");
            }
        }
    }

    detail::SearchLocation location(double x, double y, std::size_t id) const {
        detail::SearchLocation p{(cosine*x + sine*y) / covariance.range,
                                 (-sine*x + cosine*y) / (covariance.range * covariance.anisotropyRatio), id};
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.x*p.x + p.y*p.y))
            throw std::invalid_argument("Anisotropic search coordinates overflow");
        return p;
    }
    detail::SearchLocation nodeLocation(std::size_t node) const {
        return location(double(node % grid.nx) * grid.dx, double(node / grid.nx) * grid.dy,
                        observations.size() + node);
    }
    detail::SearchLocation neighborLocation(std::size_t id) const {
        return id < observations.size() ? pointLocations[id] : nodeLocation(id - observations.size());
    }
    double correlation(const detail::SearchLocation& a, const detail::SearchLocation& b) const {
        if (a.x == b.x && a.y == b.y) return 1.0;
        return structuredFraction * detail::structuredCorrelation(std::hypot(a.x-b.x, a.y-b.y), covariance.variogram);
    }

    ConfiguredImpl(const Surface& input, const std::vector<Point>& points,
                   const VariogramParameters& variogram, const SimulationSettings& options, const Limits& limits)
        : surface(input), grid(detail::validateSurface(input)), settings(options),
          covariance(detail::scoreCovariance(variogram)),
          observations(detail::makeObservations(grid, points, limits.maxControlPoints)) {
        validateSettings(settings);
        if (input.grid.size() > limits.maxGridNodes) throw std::runtime_error("Grid node limit exceeded");
        physicalBase.assign(input.grid.size(), 0.0);
        if (settings.input == InputMode::BaseResiduals)
            physicalBase.assign(input.grid.begin(), input.grid.end());
        std::vector<double> quantities;
        quantities.reserve(observations.size());
        for (const auto& point : observations) quantities.push_back(point.target - point.evaluate(physicalBase));
        transform = std::make_unique<detail::ScoreTransform>(settings.distribution, quantities);
        binding = std::make_unique<detail::PhysicalBinding>(observations, physicalBase, transform->lower, transform->upper);
        if (transform->isConstant()) return; // No stochastic field to simulate.
        const double angle = std::remainder(covariance.azimuthDegrees, 360.0) * detail::pi / 180.0;
        cosine = std::cos(angle);
        sine = std::sin(angle);
        structuredFraction = (variogram.totalSill - variogram.nugget) / variogram.totalSill;
        auto gaussianObservations = observations;
        std::vector<Point> gaussianPoints;
        hardNodes.assign(input.grid.size(), false);
        for (std::size_t i = 0; i < observations.size(); ++i) {
            const auto& point = observations[i];
            const double score = transform->forward(quantities[i]);
            if (!std::isfinite(score)) throw std::invalid_argument("Non-finite control normal score");
            scores.push_back(score);
            gaussianObservations[i].target = score;
            auto position = location(point.x - grid.minx, point.y - grid.miny, i);
            for (std::size_t k = 0; k < 4; ++k) {
                if (point.weights[k] == 1.0) {
                    hardNodes[point.nodes[k]] = true;
                    position = nodeLocation(point.nodes[k]);
                    position.id = i;
                }
            }
            pointLocations.push_back(position);
            gaussianPoints.push_back({qreal(point.x), qreal(point.y),
                                      qreal(score), qreal(point.relativeWeight)});
        }
        Surface gaussianBase = surface;
        std::fill(gaussianBase.grid.begin(), gaussianBase.grid.end(), qreal(0));
        mean.assign(input.grid.size(), 0.0);
        if (settings.method == SimulationMethod::Spectral) {
            spectral = std::make_shared<Impl>(gaussianBase, gaussianPoints, covariance, limits);
        } else {
            Impl::applyWeightedTrend(gaussianBase, mean, gaussianObservations);
            dataTree = detail::NeighborTree(pointLocations);
            std::vector<detail::SearchLocation> nodes;
            nodes.reserve(input.grid.size());
            for (std::size_t i = 0; i < input.grid.size(); ++i) nodes.push_back(nodeLocation(i));
            nodeTree = detail::NeighborTree(std::move(nodes));
        }
    }

    std::vector<detail::Neighbor> neighbors(std::size_t node, const std::vector<double>& values) const {
        const auto& search = settings.search;
        const bool combined = search.mode == SearchMode::Combined;
        const auto query = nodeLocation(node);
        auto result = dataTree.nearest(query, search.radiusMultiplier,
            combined ? search.maxCombined : search.maxData, [](std::size_t) { return true; });
        if (!combined && result.size() < search.minData)
            throw std::runtime_error("Not enough original data within search radius");
        auto simulated = nodeTree.nearest(query, search.radiusMultiplier,
            combined ? search.maxCombined : search.maxSimulated, [&](std::size_t id) {
                const auto n = id - observations.size();
                return !hardNodes[n] && std::isfinite(values[n]);
            });
        result.insert(result.end(), simulated.begin(), simulated.end());
        std::sort(result.begin(), result.end());
        if (combined && result.size() > search.maxCombined) result.resize(search.maxCombined);
        return result;
    }

    std::vector<double> sequential(std::uint64_t seed) const {
        std::mt19937_64 random(seed);
        std::normal_distribution<double> normal(0, 1);
        auto path = detail::simulationPath(grid, settings.search, random);
        std::vector<double> values(surface.grid.size(), std::numeric_limits<double>::quiet_NaN());
        for (std::size_t i = 0; i < observations.size(); ++i)
            for (std::size_t k = 0; k < 4; ++k)
                if (observations[i].weights[k] == 1.0) values[observations[i].nodes[k]] = scores[i];
        for (auto node : path) {
            if (hardNodes[node]) continue;
            const auto selected = neighbors(node, values);
            const auto count = static_cast<Eigen::Index>(selected.size());
            double conditionalMean = mean[node], conditionalVariance = 1.0;
            if (count) {
                Eigen::MatrixXd matrix(count, count);
                Eigen::VectorXd cross(count), residual(count);
                for (Eigen::Index i = 0; i < count; ++i) {
                    const auto id = selected[std::size_t(i)].second;
                    const auto position = neighborLocation(id);
                    cross[i] = correlation(position, nodeLocation(node));
                    residual[i] = id < observations.size() ? scores[id] - observations[id].evaluate(mean)
                        : values[id - observations.size()] - mean[id - observations.size()];
                    for (Eigen::Index j = 0; j <= i; ++j)
                        matrix(i,j) = matrix(j,i) = correlation(position, neighborLocation(selected[std::size_t(j)].second));
                }
                Eigen::LLT<Eigen::MatrixXd> factor(matrix);
                if (factor.info() != Eigen::Success || !std::isfinite(factor.rcond()) || factor.rcond() < 1e-14)
                    throw std::runtime_error("SGS neighborhood covariance is ill-conditioned; review close points and variogram");
                Eigen::VectorXd weights = factor.solve(cross);
                conditionalVariance -= weights.dot(cross);
                if (settings.kriging == KrigingType::Ordinary) {
                    const Eigen::VectorXd ones = factor.solve(Eigen::VectorXd::Ones(count));
                    const double denominator = ones.sum(), deficit = 1.0 - weights.sum();
                    if (!(denominator > 0) || !std::isfinite(denominator))
                        throw std::runtime_error("Invalid Ordinary kriging system");
                    weights += ones * (deficit / denominator);
                    conditionalVariance += deficit * deficit / denominator;
                }
                conditionalMean += weights.dot(residual);
            }
            if (!std::isfinite(conditionalVariance) || conditionalVariance < -1e-9)
                throw std::runtime_error("Invalid SGS conditional variance");
            values[node] = conditionalMean + covariance.standardDeviation *
                std::sqrt(std::max(0.0, conditionalVariance)) * normal(random);
            if (!std::isfinite(values[node])) throw std::runtime_error("SGS generated a non-finite score");
        }
        return values;
    }

    Surface generate(std::uint64_t seed, GenerationInfo* diagnostics) const {
        GenerationInfo info;
        std::vector<double> values;
        if (transform->isConstant()) values.assign(surface.grid.size(), 0.0);
        else if (spectral) {
            const auto gaussian = spectral->generate(seed);
            values.assign(gaussian.grid.begin(), gaussian.grid.end());
        } else values = sequential(seed);
        for (std::size_t i = 0; i < values.size(); ++i) {
            values[i] = physicalBase[i] + transform->inverse(values[i]);
            if (!std::isfinite(values[i])) throw std::runtime_error("Back-transform overflows");
        }
        // H f(Y) != f(HY). This deterministic final projection changes local
        // statistics; it is not exact Gaussian conditioning after nonlinear f.
        binding->apply(values, info);
        Surface result = surface;
        for (std::size_t i = 0; i < values.size(); ++i) {
            if (std::abs(values[i]) > double(std::numeric_limits<qreal>::max()))
                throw std::runtime_error("Generated value is not representable as qreal");
            result.grid[i] = qreal(values[i]);
            values[i] = double(result.grid[i]);
            const double quantity = values[i] - physicalBase[i];
            const double tolerance = 64 * double(std::numeric_limits<qreal>::epsilon()) * std::max(1.0, std::abs(values[i]));
            if (quantity < transform->lower - tolerance || quantity > transform->upper + tolerance)
                throw std::runtime_error("Returned surface exceeds physical output bounds");
        }
        for (const auto& point : observations) {
            const double error = std::abs(point.evaluate(values) - point.target);
            info.maximumPointError = std::max(info.maximumPointError, error);
            double scale = std::max(1.0, std::abs(point.target));
            for (auto node : point.nodes) scale = std::max(scale, std::abs(values[node]));
            if (error > 1e-8 + std::max(1e-10, 32 * double(std::numeric_limits<qreal>::epsilon())) * scale)
                throw std::runtime_error("Returned surface violates a hard control");
        }
        if (diagnostics) *diagnostics = info;
        return result;
    }
};

inline Simulator::Simulator(const Surface& surface, const std::vector<Point>& points,
                     const CovarianceParameters& covariance, const Limits& limits)
    : impl_(std::make_shared<Impl>(surface, points, covariance, limits)) {}

inline Simulator::Simulator(const Surface& surface, const std::vector<Point>& points,
                             const VariogramParameters& variogram,
                             const SimulationSettings& settings, const Limits& limits)
    : configured_(std::make_shared<ConfiguredImpl>(surface, points, variogram, settings, limits)) {}

inline Surface Simulator::generate(std::uint64_t seed) const {
    return generate(seed, nullptr);
}

inline Surface Simulator::generate() const {
    return generate(configured_ ? configured_->settings.seed : 32543);
}

inline Surface Simulator::generate(std::uint64_t seed, GenerationInfo* diagnostics) const {
    if (diagnostics) *diagnostics = {};
    if (configured_) return configured_->generate(seed, diagnostics);
    if (!impl_) {
        throw std::logic_error("Cannot use a moved-from Simulator");
    }
    return impl_->generate(seed);
}

inline PreparationInfo Simulator::info() const {
    if (configured_) {
        const auto& field = configured_->spectral;
        return {field ? field->field.nx() : 0, field ? field->field.ny() : 0, configured_->observations.size()};
    }
    if (!impl_) {
        throw std::logic_error("Cannot use a moved-from Simulator");
    }
    return {impl_->field.nx(), impl_->field.ny(), impl_->observations.size()};
}

} // namespace gaussian_surface

