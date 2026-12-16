#pragma once

// Standalone Qt host for the CalcSurface widget in this repository.
#include <gaussian_surface/sgs.hpp>
#include <gaussian_surface/surface_grfs.hpp>
#include <QMap>
#include <QSettings>
#include <QSharedPointer>
#include <QWidget>

namespace GeoOperations::CalcSurface {
class OptionGaussData;
class OptionGaussForm;
using GeoSettingsWrapper = QSettings;
enum class ModelFunction { SPHERICAL, EXPONENTIAL, GAUSSIAN };
namespace Algorithms { enum class algorithm { gauss }; }

class OptionData : public QObject {
    Q_OBJECT
public:
    using QObject::QObject;
    virtual int saveSettings(GeoSettingsWrapper&) const = 0;
    virtual void restoreSettings(GeoSettingsWrapper&, int version) = 0;
signals:
    void modelDataChanged(bool changed);
};

class OptionForm : public QWidget {
public:
    using QWidget::QWidget;
    enum SupportedFeatures { SupportAnizotropy = 1 };
    virtual Algorithms::algorithm algorithm() const = 0;
    virtual SupportedFeatures supportedFeatures() const = 0;
    virtual void updateWidget() = 0;
    virtual QSharedPointer<OptionData> createOption(bool install) = 0;
};
} // namespace GeoOperations::CalcSurface

namespace gaussian_surface::ui {
using GeoOperations::CalcSurface::OptionGaussData;
using GeoOperations::CalcSurface::OptionGaussForm;
enum class SurfaceAlgorithm { SGS, GRFS };
enum class BoundMode { automatic, absolute, relative };

// A copyable snapshot for the calculation thread. Distances are in XY units,
// azimuths clockwise from north, variances in squared elevation units.
struct SurfaceSimulationSettings {
    SurfaceAlgorithm algorithm = SurfaceAlgorithm::SGS;
    sgs::Kernel sgsKernel = sgs::Kernel::spherical;
    surface_grfs::Kernel grfsKernel = surface_grfs::Kernel::spherical;
    double nugget = 0, partialSill = 1;
    double majorRange = 2000, minorRange = 2000, azimuth = 0;
    bool fixedSeed = false;
    std::uint64_t seed = 123456;
    bool checkRange = false;
    double minimum = 0, maximum = 0;

    sgs::Kriging kriging = sgs::Kriging::simple;
    double residualMean = 0;
    double searchMajor = 2000, searchMinor = 2000, searchAzimuth = 0;
    std::size_t maxNeighbors = 16;

    bool useMean = false;
    double mean = 0;
    std::size_t fftThreads = 1;
    std::size_t maxEmbeddingNodes = 16 * 1024 * 1024;
    std::size_t maxControlPoints = 2048;

    surface_grfs::Kriging grfsKriging = surface_grfs::Kriging::simple;
    surface_grfs::SearchMode searchMode = surface_grfs::SearchMode::global;
    std::size_t grfsMaxNeighbors = 12;
    bool approximateSearch = false;
    double simulationExtentFactor = 1;

    bool colocatedCokriging = false;
    QString secondaryVariable;
    double correlationCoefficient = 0.8;
    bool estimateCorrelation = false;
    marginal::Distribution distribution = marginal::Distribution::gaussian;
    bool estimateNormal = false;
    double normalMean = 0, standardDeviation = 1;
    BoundMode minimumMode = BoundMode::automatic, maximumMode = BoundMode::automatic;
    double distributionMinimum = 0, distributionMaximum = 0;

    using SecondaryMaps = QMap<QString, std::vector<double>>;
    QString validationError() const;
    std::vector<double> generateSgs(const sgs::SurfaceCellGrid& grid, const std::vector<double>& base,
                                    const std::vector<sgs::SurfacePoint>& points,
                                    const std::vector<int>& regions = {},
                                    const SecondaryMaps& maps = {}) const;
    std::vector<double> generateGrfs(const surface_grfs::Grid& grid,
                                     const std::vector<surface_grfs::Point>& points,
                                     std::vector<double> trend = {},
                                     const SecondaryMaps& maps = {}) const;
};

} // namespace gaussian_surface::ui
