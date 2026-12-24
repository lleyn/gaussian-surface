#include "CalcSurface_MainForm.h"
#include "CalcSurface_OptionGaussForm.h"
#include "sgs.h"
#include "surface_grfs.h"

#include <QDebug>
#include <QRandomGenerator>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

using namespace GeoOperations;
using namespace CalcSurface;
using namespace GeoCalc;
using namespace MathStructures;

namespace
{
    std::size_t checkedCount(quint64 value)
    {
        if (!value || value > (std::numeric_limits<std::size_t>::max)())
            throw std::invalid_argument("Размер или лимит расчёта выходит за допустимые границы");
        return static_cast<std::size_t>(value);
    }

    template<class Buffer>
    void writeSurface(Buffer &&buffer, const std::vector<double> &result)
    {
        if constexpr (std::is_pointer_v<std::decay_t<Buffer>>)
        {
            if (!buffer)
                throw std::runtime_error("Не выделен буфер поверхности");
        }
        else if (static_cast<std::size_t>(buffer.size()) < result.size())
            throw std::length_error("Недостаточный размер буфера поверхности");

        for (std::size_t i = 0; i < result.size(); ++i)
            buffer[i] = result[i];
    }

    sgs::Kernel sgsKernel(ModelFunction model)
    {
        switch (model)
        {
        case ModelFunction::SPHERICAL:   return sgs::Kernel::spherical;
        case ModelFunction::EXPONENTIAL: return sgs::Kernel::exponential;
        case ModelFunction::GAUSSIAN:    return sgs::Kernel::gaussian;
        default: throw std::invalid_argument("Неизвестная модель вариограммы SGS");
        }
    }

    surface_grfs::Kernel grfsKernel(OptionGaussData::GrfsModel model)
    {
        using Model = OptionGaussData::GrfsModel;
        switch (model)
        {
        case Model::SPHERICAL:   return surface_grfs::Kernel::spherical;
        case Model::EXPONENTIAL: return surface_grfs::Kernel::exponential;
        case Model::GAUSSIAN:    return surface_grfs::Kernel::gaussian;
        case Model::MATERN32:    return surface_grfs::Kernel::matern32;
        default: throw std::invalid_argument("Неизвестная модель вариограммы GRFS");
        }
    }

    // В обоих методах параметры распределения заданы в единицах отметок Z.
    template<class Options>
    void setDistribution(const OptionGaussData &data, Options &options)
    {
        using Distribution = OptionGaussData::Distribution;
        using BoundMode = OptionGaussData::BoundMode;
        using Law = decltype(options.distribution);

        if (data.getDistribution() == Distribution::GAUSSIAN)
            return;

        if (data.getDistribution() == Distribution::NORMAL)
        {
            options.distribution = Law::normal;
            options.mean = data.getNormalMean();
            options.standard_deviation = data.getStandardDeviation();
            options.estimate_normal = data.getEstimateNormal();
        }
        else
            options.distribution = Law::empirical;

        if (data.getMinimumMode() != BoundMode::AUTOMATIC)
            options.minimum = data.getDistributionMinimum();
        if (data.getMaximumMode() != BoundMode::AUTOMATIC)
            options.maximum = data.getDistributionMaximum();

        options.minimum_relative = data.getMinimumMode() == BoundMode::RELATIVE;
        options.maximum_relative = data.getMaximumMode() == BoundMode::RELATIVE;
    }
}

void DataModel::calculateGauss(GeoSurface &surf, GeoCalc::Solvers::ProgresSender &pgp)
{
    auto progress = [&pgp](int percent)
    {
        bool abort = false;
        emit pgp.progress(abort, percent);
        if (abort)
            throw std::runtime_error("aborted");
    };
    progress(0);

    const auto m_option_gauss = optionGauss();
    if (!m_option_gauss || !m_source)
        throw std::invalid_argument("Не заданы настройки или источник данных");

    const OptionGaussData &data = *m_option_gauss;
    const auto error = data.validationError();
    if (!error.isEmpty())
        throw std::invalid_argument(error.toStdString());

    // Геометрия GeoSurface. Координаты относятся к первому и последнему узлу.
    if (surf.countX() <= 0 || surf.countY() <= 0)
        throw std::invalid_argument("Пустая сетка поверхности");

    const auto nx = checkedCount(surf.countX());
    const auto ny = checkedCount(surf.countY());
    if (nx > std::vector<double>().max_size() / ny)
        throw std::length_error("Слишком большая сетка поверхности");

    const double stepx = surf.stepX(), stepy = surf.stepY();
    const double minx = surf.xMin(), miny = surf.yMin();
    const double maxx = std::fma(double(nx - 1), stepx, minx);
    const double maxy = std::fma(double(ny - 1), stepy, miny);
    if (!std::isfinite(minx) || !std::isfinite(miny) || !std::isfinite(maxx) ||
        !std::isfinite(maxy) || stepx <= 0 || stepy <= 0)
        throw std::invalid_argument("Проверьте координаты и шаг сетки поверхности");

    // Внешняя анизотропия. Отношение малой полуоси к главной,
    // азимут в градусах от севера по часовой стрелке.
    const double ratio = m_anizotropy ? m_anizotropy->getRatio() : 1.;
    const double angle = m_anizotropy ? m_anizotropy->getAngle() : 0.;
    if (!(ratio > 0 && ratio <= 1) || !std::isfinite(angle))
        throw std::invalid_argument("Проверьте коэффициент и угол анизотропии");

    const double range = data.getRadiusInfluence();
    const quint64 seed = data.getSeedEnable() ? data.getSeed() : QRandomGenerator::global()->generate64();
    const bool useSgs = data.getMethod() == OptionGaussData::Method::SGS;
    const bool minmax = data.getMinMax();
    const double minZ = data.getMinMax_Min(), maxZ = data.getMinMax_Max();

    // Отбираем контрольные точки по границам исходной поверхности.
    std::vector<sgs::SurfacePoint> sgsPoints;
    std::vector<surface_grfs::Point> grfsPoints;
    std::size_t drop = 0;
    for (const auto &dot : m_source->extractDotValues())
    {
        if (!std::isfinite(dot.x) || !std::isfinite(dot.y))
            throw std::invalid_argument("Некорректные координаты контрольной точки");
        const double x = surface_grfs::snap_to_edge(dot.x, minx, maxx, stepx);
        const double y = surface_grfs::snap_to_edge(dot.y, miny, maxy, stepy);
        if (x < minx || x > maxx || y < miny || y > maxy)
        {
            ++drop;
            continue;
        }

        if (useSgs)
        {
            if (dot.weight != 0)
                sgsPoints.push_back({x, y, dot.value, dot.weight});
        }
        else
            grfsPoints.push_back({x, y, dot.value});
    }
    if (drop)
        qInfo() << "Точек за границами поверхности" << drop;

    progress(10);
    std::vector<double> result;
    if (useSgs)
    {
        // Центры ячеек SGS совпадают с узлами GeoSurface.
        const sgs::SurfaceCellGrid grid{nx, ny, minx - stepx / 2, maxx + stepx / 2,
                                               miny - stepy / 2, maxy + stepy / 2};
        const sgs::Ellipsoid geometry{{range, range * ratio, 1.}, angle};
        const sgs::Covariance covariance{data.getNugget(), {
            {sgsKernel(data.getModelFunction()), data.getPartialSill(), geometry}
        }};

        const double radius = data.getSearchRadius();
        sgs::Options options;
        options.seed = seed;
        options.kriging = data.getKriging() == OptionGaussData::Kriging::ORDINARY
            ? sgs::Kriging::ordinary : sgs::Kriging::simple;
        options.mean = data.getResidualMean();
        options.search = {{radius, radius * ratio, 1.}, angle};
        options.max_neighbors = checkedCount(data.getMaxNeighbors());
        setDistribution(data, options);

        // Каждая занятая ячейка даёт одну отметку с учётом весов точек.
        std::vector<double> base(nx * ny, 0.);
        if (options.distribution == sgs::Distribution::gaussian && !sgsPoints.empty())
        {
            const auto stats = sgs::estimate_statistics(grid, base, sgsPoints);
            std::fill(base.begin(), base.end(), stats.mean);
        }

        progress(20);
        result = sgs::simulate_surface_cells(grid, base, sgsPoints, covariance, options);
    }
    else
    {
        const surface_grfs::Grid grid{nx, ny, minx, miny, stepx, stepy};
        const surface_grfs::Covariance covariance{data.getNugget(), {
            {grfsKernel(data.getGrfsModel()), data.getPartialSill(), range, range * ratio, angle}
        }};

        surface_grfs::Options options;
        options.kriging = data.getGrfsKriging() == OptionGaussData::Kriging::ORDINARY
            ? surface_grfs::Kriging::ordinary : surface_grfs::Kriging::simple;
        options.search_mode = data.getSearchMode() == OptionGaussData::SearchMode::LOCAL
            ? surface_grfs::SearchMode::local : surface_grfs::SearchMode::global;
        options.max_neighbors = checkedCount(data.getGrfsMaxNeighbors());
        options.approximate_search = data.getApproximateSearch();
        options.simulation_extent_factor = data.getSimulationExtentFactor();
        options.fft_threads = checkedCount(data.getFftThreads());
        options.max_embedding_nodes = checkedCount(data.getMaxEmbeddingNodes());
        options.max_control_points = checkedCount(data.getMaxControlPoints());
        if (data.getDistribution() == OptionGaussData::Distribution::GAUSSIAN && data.getMeanEnable())
            options.mean = data.getMean();
        setDistribution(data, options);

        const surface_grfs::Simulator sim(grid, covariance, grfsPoints, {}, options);
        progress(40);
        result = sim.generate(seed);
    }

    // Проверяем всю карту до записи. Обрезка узлов нарушила бы привязку GRFS.
    if (result.size() != nx * ny)
        throw std::runtime_error("Размер результата не совпадает с сеткой поверхности");
    if (minmax)
    {
        const auto bounds = std::minmax_element(result.begin(), result.end());
        if (*bounds.first < minZ || *bounds.second > maxZ)
            throw std::range_error("Отметки поверхности выходят за заданный диапазон");
    }

    progress(95);
    writeSurface(surf.buffer(), result);

    bool abort = false;
    emit pgp.progress(abort, 100);
}
