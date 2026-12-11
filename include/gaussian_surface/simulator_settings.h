#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>

namespace gaussian_surface {

enum class VariogramType {
    Matern32,
    Exponential,
    Gaussian,
    Spherical
};

struct CovarianceParameters {
    VariogramType variogram = VariogramType::Matern32;
    // Total prior standard deviation, including the nugget component.
    double standardDeviation = 1.0;
    // Independent nodal variance, in elevation units squared; [0, deviation^2].
    // Controls remain exact: this is not observation-error variance.
    double nugget = 0.0;
    // Major-axis radius: 95% of the structured sill, or the exact cutoff for Spherical.
    double range = 1.0;
    // Minor-axis radius / major-axis radius, in (0, 1]. One means isotropy.
    double anisotropyRatio = 1.0;
    // Counterclockwise from +X, in degrees.
    double azimuthDegrees = 0.0;
};

struct Limits {
    // Limits count elements, not bytes. See README for memory estimates.
    std::size_t maxEmbeddingNodes = 4 * 1024 * 1024;
    std::size_t maxControlPoints = 2048;
    std::size_t maxGridNodes = 4 * 1024 * 1024;
};

enum class SimulationMethod { SequentialGaussian, Spectral };
enum class InputMode { PointsOnly, BaseResiduals };
enum class DistributionType { Normal, Empirical };
enum class KrigingType { Simple, Ordinary };
enum class SearchMode { Separate, Combined };

// New API: variance is in Gaussian-score units; physical amplitude is separate.
struct VariogramParameters {
    VariogramType type = VariogramType::Spherical;
    double totalSill = 1.0;
    double nugget = 0.0001; // Part of totalSill, not an observation error.
    double majorRange = 1.0;
    double minorRange = 1.0;
    double azimuthDegrees = 0.0; // Clockwise from +X (east), Y points north.
};

struct DistributionSettings {
    DistributionType type = DistributionType::Empirical;
    bool estimateNormal = true; // Estimate arithmetic mean and population SD.
    double mean = 0.0;          // Used by Normal when estimateNormal == false.
    double standardDeviation = 1.0;
    // Bounds of the modeled quantity: absolute values or residuals from the base.
    // Empirical defaults to observed min/max; Normal defaults to unbounded.
    std::optional<double> minimum;
    std::optional<double> maximum;
};

struct SearchSettings {
    SearchMode mode = SearchMode::Combined;
    double radiusMultiplier = 2.0;
    std::size_t minData = 0;    // Separate mode only; shortage raises an error.
    std::size_t maxData = 31;   // Separate mode only.
    std::size_t maxSimulated = 12; // Separate mode only.
    std::size_t maxCombined = 12;  // Combined: original XY retained, no snapping.
    bool multigrid = true;
    unsigned refinements = 3; // Steps 2^refinements, ..., 2, 1.
};

struct SimulationSettings {
    SimulationMethod method = SimulationMethod::SequentialGaussian;
    InputMode input = InputMode::PointsOnly; // surface supplies geometry only.
    DistributionSettings distribution;
    KrigingType kriging = KrigingType::Simple; // Ordinary is SGS-only.
    SearchSettings search;
    std::uint64_t seed = 32543;
};

enum class SimulatorApi { Configured, Legacy };

// Values for both Simulator constructors. Legacy generation uses simulation.seed.
struct FormSettings {
    SimulatorApi api = SimulatorApi::Configured;
    VariogramParameters variogram;
    SimulationSettings simulation;
    CovarianceParameters legacy;
    Limits limits;
};

inline constexpr std::size_t maximumSearchNeighbors = 256;
inline constexpr unsigned maximumGridRefinements = 20;

} // namespace gaussian_surface
