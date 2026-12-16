#include <gaussian_surface/ui/OptionGaussForm.h>
#include <QRandomGenerator>

namespace gaussian_surface::ui {
namespace {
std::uint64_t generationSeed(const SurfaceSimulationSettings& s, SurfaceAlgorithm expected) {
    if (s.algorithm != expected)
        throw std::invalid_argument("Surface algorithm does not match the selected form mode");
    const auto error = s.validationError();
    if (!error.isEmpty()) throw std::invalid_argument(error.toStdString());
    return s.fixedSeed ? s.seed : QRandomGenerator::global()->generate64();
}

template<class Options>
void applyDistribution(const SurfaceSimulationSettings& s, Options& options) {
    options.colocated_cokriging = s.colocatedCokriging;
    options.correlation_coefficient = s.correlationCoefficient;
    options.estimate_correlation = s.estimateCorrelation;
    options.distribution = s.distribution;
    if (s.distribution == marginal::Distribution::gaussian) return;
    if (s.distribution == marginal::Distribution::normal) {
        options.mean = s.normalMean;
        options.standard_deviation = s.standardDeviation;
        options.estimate_normal = s.estimateNormal;
    }
    if (s.minimumMode != BoundMode::automatic) options.minimum = s.distributionMinimum;
    if (s.maximumMode != BoundMode::automatic) options.maximum = s.distributionMaximum;
    options.minimum_relative = s.minimumMode == BoundMode::relative;
    options.maximum_relative = s.maximumMode == BoundMode::relative;
}

const std::vector<double>& secondaryGrid(const SurfaceSimulationSettings& s,
                                         const SurfaceSimulationSettings::SecondaryMaps& maps) {
    static const std::vector<double> empty;
    if (!s.colocatedCokriging) return empty;
    const auto it = maps.constFind(s.secondaryVariable);
    if (it == maps.cend()) throw std::invalid_argument("Selected secondary map is unavailable");
    return it.value();
}

// Clipping individual nodes could break a bilinear constraint between nodes.
void checkElevations(const SurfaceSimulationSettings& s, const std::vector<double>& values) {
    if (!s.checkRange) return;
    for (double value : values) {
        if (value < s.minimum || value > s.maximum)
            throw std::range_error("Surface elevation outside the selected range");
    }
}
} // namespace

QString SurfaceSimulationSettings::validationError() const {
    if (algorithm != SurfaceAlgorithm::SGS && algorithm != SurfaceAlgorithm::GRFS)
        return QStringLiteral("Выберите алгоритм моделирования.");
    if (sgsKernel != sgs::Kernel::spherical && sgsKernel != sgs::Kernel::exponential &&
        sgsKernel != sgs::Kernel::gaussian)
        return QStringLiteral("Выберите модель вариограммы SGS.");
    using Kernel = surface_grfs::Kernel;
    if (grfsKernel != Kernel::spherical && grfsKernel != Kernel::exponential &&
        grfsKernel != Kernel::gaussian && grfsKernel != Kernel::matern32)
        return QStringLiteral("Выберите модель вариограммы GRFS.");
    if (nugget < 0 || partialSill < 0 || !std::isfinite(nugget + partialSill) || nugget + partialSill <= 0)
        return QStringLiteral("Дисперсии должны быть неотрицательными, а их сумма — положительной и конечной.");
    auto validAxes = [](double major, double minor, double angle) {
        return std::isfinite(major) && minor > 0 && minor <= major && std::isfinite(angle);
    };
    if (!validAxes(majorRange, minorRange, azimuth))
        return QStringLiteral("Проверьте азимут и дальности вариограммы. Требуется 0 < малая ≤ главная.");
    if (checkRange && (!std::isfinite(minimum) || !std::isfinite(maximum) || minimum > maximum))
        return QStringLiteral("Задайте конечные границы. Минимум не может превышать максимум.");
    if (kriging != sgs::Kriging::simple && kriging != sgs::Kriging::ordinary)
        return QStringLiteral("Выберите вид кригинга SGS.");
    if (!std::isfinite(residualMean) || !maxNeighbors)
        return QStringLiteral("Для SGS задайте конечное среднее и хотя бы одного соседа.");
    if (!validAxes(searchMajor, searchMinor, searchAzimuth))
        return QStringLiteral("Проверьте азимут и полуоси поиска SGS. Требуется 0 < малая ≤ главная.");
    if (grfsKriging != surface_grfs::Kriging::simple && grfsKriging != surface_grfs::Kriging::ordinary)
        return QStringLiteral("Выберите вид кригинга GRFS.");
    if (searchMode != surface_grfs::SearchMode::global && searchMode != surface_grfs::SearchMode::local)
        return QStringLiteral("Выберите режим поиска GRFS.");
    if (!grfsMaxNeighbors || !std::isfinite(simulationExtentFactor) || simulationExtentFactor < 0)
        return QStringLiteral("Проверьте количество соседей GRFS и коэффициент расширения FFT.");
    if (colocatedCokriging && secondaryVariable.trimmed().isEmpty())
        return QStringLiteral("Выберите вторичную карту для совместного кригинга.");
    if (!std::isfinite(correlationCoefficient) || std::abs(correlationCoefficient) > 1)
        return QStringLiteral("Коэффициент корреляции должен быть от −1 до 1.");
    if (distribution < marginal::Distribution::gaussian || distribution > marginal::Distribution::normal ||
        minimumMode < BoundMode::automatic || minimumMode > BoundMode::relative ||
        maximumMode < BoundMode::automatic || maximumMode > BoundMode::relative ||
        !std::isfinite(normalMean) || !std::isfinite(standardDeviation) || standardDeviation < 0 ||
        !std::isfinite(distributionMinimum) || !std::isfinite(distributionMaximum))
        return QStringLiteral("Проверьте параметры распределения.");
    if (distribution != marginal::Distribution::gaussian &&
        ((minimumMode == BoundMode::relative && distributionMinimum < 0) ||
         (maximumMode == BoundMode::relative && distributionMaximum < 0) ||
         (minimumMode == BoundMode::absolute && maximumMode == BoundMode::absolute &&
          distributionMinimum > distributionMaximum)))
        return QStringLiteral("Проверьте границы распределения.");
    if (useMean && !std::isfinite(mean))
        return QStringLiteral("Задайте конечную среднюю отметку GRFS.");
    if (!fftThreads || !maxEmbeddingNodes || !maxControlPoints)
        return QStringLiteral("Число потоков и оба лимита GRFS должны быть положительными.");
    return {};
}

std::vector<double> SurfaceSimulationSettings::generateSgs(
    const sgs::SurfaceCellGrid& grid, const std::vector<double>& base,
    const std::vector<sgs::SurfacePoint>& points, const std::vector<int>& regions,
    const SecondaryMaps& maps) const {
    sgs::Options options;
    options.seed = generationSeed(*this, SurfaceAlgorithm::SGS);
    options.kriging = kriging;
    options.mean = residualMean;
    applyDistribution(*this, options);
    options.search = {{searchMajor, searchMinor, 1}, searchAzimuth};
    options.max_neighbors = maxNeighbors;
    const sgs::Covariance covariance{nugget, {{sgsKernel, partialSill, {{majorRange, minorRange, 1}, azimuth}}}};
    auto result = sgs::simulate_surface_cells(grid, base, points, covariance, options, regions, secondaryGrid(*this, maps));
    checkElevations(*this, result);
    return result;
}

std::vector<double> SurfaceSimulationSettings::generateGrfs(
    const surface_grfs::Grid& grid, const std::vector<surface_grfs::Point>& points,
    std::vector<double> trend, const SecondaryMaps& maps) const {
    const auto currentSeed = generationSeed(*this, SurfaceAlgorithm::GRFS);
    surface_grfs::Options options;
    options.kriging = grfsKriging;
    options.search_mode = searchMode;
    options.max_neighbors = grfsMaxNeighbors;
    options.approximate_search = approximateSearch;
    options.simulation_extent_factor = simulationExtentFactor;
    if (distribution == marginal::Distribution::gaussian && useMean) options.mean = mean;
    applyDistribution(*this, options);
    options.fft_threads = fftThreads;
    options.max_embedding_nodes = maxEmbeddingNodes;
    options.max_control_points = maxControlPoints;
    const surface_grfs::Covariance covariance{nugget, {{grfsKernel, partialSill, majorRange, minorRange, azimuth}}};
    const surface_grfs::Simulator simulator(grid, covariance, points, std::move(trend), options, secondaryGrid(*this, maps));
    auto result = simulator.generate(currentSeed);
    checkElevations(*this, result);
    return result;
}

} // namespace gaussian_surface::ui

namespace GeoOperations::CalcSurface {

void OptionGaussData::updateSettings()
{
    if (!validationError().isEmpty()) return;
    auto &s = m_settings;
    s.algorithm = m_method == Method::SGS ? gaussian_surface::ui::SurfaceAlgorithm::SGS
                                         : gaussian_surface::ui::SurfaceAlgorithm::GRFS;
    switch (m_model_func) {
    case ModelFunction::SPHERICAL: s.sgsKernel = sgs::Kernel::spherical; break;
    case ModelFunction::EXPONENTIAL: s.sgsKernel = sgs::Kernel::exponential; break;
    case ModelFunction::GAUSSIAN: s.sgsKernel = sgs::Kernel::gaussian; break;
    }
    switch (m_grfs_model) {
    case GrfsModel::SPHERICAL: s.grfsKernel = surface_grfs::Kernel::spherical; break;
    case GrfsModel::EXPONENTIAL: s.grfsKernel = surface_grfs::Kernel::exponential; break;
    case GrfsModel::GAUSSIAN: s.grfsKernel = surface_grfs::Kernel::gaussian; break;
    case GrfsModel::MATERN32: s.grfsKernel = surface_grfs::Kernel::matern32; break;
    }
    s.kriging = m_kriging == Kriging::SIMPLE ? sgs::Kriging::simple : sgs::Kriging::ordinary;
    // External settings own the axis ratios and directions.
    auto setRadius = [](double radius, double &major, double &minor) {
        if (major != radius) {
            minor = radius * (minor / major);
            major = radius;
        }
    };
    setRadius(m_radius_influence, s.majorRange, s.minorRange);
    s.nugget = m_nugget;
    s.partialSill = m_partial_sill;
    s.checkRange = m_minmax;
    s.minimum = m_min;
    s.maximum = m_max;
    s.fixedSeed = m_seed_enable;
    s.seed = m_seed;
    s.residualMean = m_residual_mean;
    setRadius(m_search_radius, s.searchMajor, s.searchMinor);
    s.maxNeighbors = m_max_neighbors;
    s.grfsKriging = m_grfs_kriging == Kriging::SIMPLE ? surface_grfs::Kriging::simple : surface_grfs::Kriging::ordinary;
    s.searchMode = m_search_mode == SearchMode::GLOBAL ? surface_grfs::SearchMode::global : surface_grfs::SearchMode::local;
    s.grfsMaxNeighbors = m_grfs_max_neighbors;
    s.approximateSearch = m_approximate_search;
    s.simulationExtentFactor = m_simulation_extent_factor;
    s.colocatedCokriging = m_colocated_cokriging;
    s.secondaryVariable = m_secondary_variable;
    s.correlationCoefficient = m_correlation_coefficient;
    s.estimateCorrelation = m_estimate_correlation;
    s.distribution = static_cast<gaussian_surface::marginal::Distribution>(m_distribution);
    s.estimateNormal = m_estimate_normal;
    s.normalMean = m_normal_mean;
    s.standardDeviation = m_standard_deviation;
    s.minimumMode = static_cast<gaussian_surface::ui::BoundMode>(m_minimum_mode);
    s.maximumMode = static_cast<gaussian_surface::ui::BoundMode>(m_maximum_mode);
    s.distributionMinimum = m_distribution_minimum;
    s.distributionMaximum = m_distribution_maximum;
    s.useMean = m_mean_enable;
    s.mean = m_mean;
    s.fftThreads = m_fft_threads;
    s.maxEmbeddingNodes = m_max_embedding_nodes;
    s.maxControlPoints = m_max_control_points;
}

void OptionGaussData::setSettings(const gaussian_surface::ui::SurfaceSimulationSettings &s)
{
    const auto error = s.validationError();
    if (!error.isEmpty()) throw std::invalid_argument(error.toStdString());
    m_method = s.algorithm == gaussian_surface::ui::SurfaceAlgorithm::SGS ? Method::SGS : Method::GRFS;
    switch (s.sgsKernel) {
    case sgs::Kernel::spherical: m_model_func = ModelFunction::SPHERICAL; break;
    case sgs::Kernel::exponential: m_model_func = ModelFunction::EXPONENTIAL; break;
    case sgs::Kernel::gaussian: m_model_func = ModelFunction::GAUSSIAN; break;
    }
    switch (s.grfsKernel) {
    case surface_grfs::Kernel::spherical: m_grfs_model = GrfsModel::SPHERICAL; break;
    case surface_grfs::Kernel::exponential: m_grfs_model = GrfsModel::EXPONENTIAL; break;
    case surface_grfs::Kernel::gaussian: m_grfs_model = GrfsModel::GAUSSIAN; break;
    case surface_grfs::Kernel::matern32: m_grfs_model = GrfsModel::MATERN32; break;
    }
    m_kriging = s.kriging == sgs::Kriging::simple ? Kriging::SIMPLE : Kriging::ORDINARY;
    m_settings = s;
    m_radius_influence = s.majorRange;
    m_nugget = s.nugget;
    m_partial_sill = s.partialSill;
    m_minmax = s.checkRange;
    m_min = s.minimum;
    m_max = s.maximum;
    m_seed_enable = s.fixedSeed;
    m_seed = s.seed;
    m_residual_mean = s.residualMean;
    m_search_radius = s.searchMajor;
    m_max_neighbors = s.maxNeighbors;
    m_grfs_kriging = s.grfsKriging == surface_grfs::Kriging::simple ? Kriging::SIMPLE : Kriging::ORDINARY;
    m_search_mode = s.searchMode == surface_grfs::SearchMode::global ? SearchMode::GLOBAL : SearchMode::LOCAL;
    m_grfs_max_neighbors = s.grfsMaxNeighbors;
    m_approximate_search = s.approximateSearch;
    m_simulation_extent_factor = s.simulationExtentFactor;
    m_colocated_cokriging = s.colocatedCokriging;
    m_secondary_variable = s.secondaryVariable;
    m_correlation_coefficient = s.correlationCoefficient;
    m_estimate_correlation = s.estimateCorrelation;
    m_distribution = static_cast<Distribution>(s.distribution);
    m_estimate_normal = s.estimateNormal;
    m_normal_mean = s.normalMean;
    m_standard_deviation = s.standardDeviation;
    m_minimum_mode = static_cast<BoundMode>(s.minimumMode);
    m_maximum_mode = static_cast<BoundMode>(s.maximumMode);
    m_distribution_minimum = s.distributionMinimum;
    m_distribution_maximum = s.distributionMaximum;
    m_mean_enable = s.useMean;
    m_mean = s.mean;
    m_fft_threads = s.fftThreads;
    m_max_embedding_nodes = s.maxEmbeddingNodes;
    m_max_control_points = s.maxControlPoints;
    emit modelDataChanged(true);
}
} // namespace GeoOperations::CalcSurface
