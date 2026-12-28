#include "CalcSurface_MainForm.h"
#include "CalcSurface_OptionGaussForm.h"
#if __has_include("sgs.h")
#include "sgs.h"
#else
#include "sgs_compact.h"
#endif
#if __has_include("surface_grfs.h")
#include "surface_grfs.h"
#else
#include "grfs_compact.h"
#endif

#include <QDebug>
#include <QRandomGenerator>

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

using namespace GeoOperations;
using namespace CalcSurface;
using namespace GeoCalc;
using namespace MathStructures;

namespace grfs = surface_grfs;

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

    grfs::Kernel grfsKernel(OptionGaussData::GrfsModel model)
    {
        using Model = OptionGaussData::GrfsModel;
        switch (model)
        {
        case Model::SPHERICAL:   return grfs::Kernel::spherical;
        case Model::EXPONENTIAL: return grfs::Kernel::exponential;
        case Model::GAUSSIAN:    return grfs::Kernel::gaussian;
        case Model::MATERN32:    return grfs::Kernel::matern32;
        default: throw std::invalid_argument("Неизвестная модель вариограммы GRFS");
        }
    }

    // После взвешивания каждая занятая ячейка даёт одну отметку.
    double meanElevation(const std::vector<sgs::CellData> &hard)
    {
        if (hard.empty())
            return 0.;
        std::vector<double> elevations;
        elevations.reserve(hard.size());
        for (const auto &cell : hard)
            elevations.push_back(cell.value);
        return gaussian_surface::marginal::statistics(elevations).mean;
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

    sgs::Options makeSgsOptions(const OptionGaussData &data, double ratio, double angle)
    {
        const double radius = data.getSearchRadius();
        const bool ordinary = data.getKriging() == OptionGaussData::Kriging::ORDINARY;

        sgs::Options options;
        options.kriging = ordinary ? sgs::Kriging::ordinary : sgs::Kriging::simple;
        options.mean = data.getResidualMean();
        options.search = {{radius, radius * ratio, 1.}, angle};
        options.max_neighbors = checkedCount(data.getMaxNeighbors());
        setDistribution(data, options);
        return options;
    }

    grfs::Options makeGrfsOptions(const OptionGaussData &data)
    {
        const bool ordinary = data.getGrfsKriging() == OptionGaussData::Kriging::ORDINARY;
        const bool local = data.getSearchMode() == OptionGaussData::SearchMode::LOCAL;

        grfs::Options options;
        options.kriging = ordinary ? grfs::Kriging::ordinary : grfs::Kriging::simple;
        options.search_mode = local ? grfs::SearchMode::local : grfs::SearchMode::global;
        options.max_neighbors = checkedCount(data.getGrfsMaxNeighbors());
        options.approximate_search = data.getApproximateSearch();
        options.simulation_extent_factor = data.getSimulationExtentFactor();
        options.fft_threads = checkedCount(data.getFftThreads());
        options.max_embedding_nodes = checkedCount(data.getMaxEmbeddingNodes());
        options.max_control_points = checkedCount(data.getMaxControlPoints());

        const bool gaussian = data.getDistribution() == OptionGaussData::Distribution::GAUSSIAN;
        if (gaussian && data.getMeanEnable())
            options.mean = data.getMean();
        setDistribution(data, options);
        return options;
    }
}

void DataModel::calculateGauss(GeoSurface &surf, GeoCalc::Solvers::ProgresSender &pgp)
{
    int last = -1;
    const auto progress = [&pgp, &last](int percent)
    {
        if (percent <= last)
            return;
        last = percent;
        bool abort = false;
        emit pgp.progress(abort, percent);
        if (abort && percent < 100)
            throw std::runtime_error("aborted");
    };
    progress(0);

    // 99% — поле готово к записи, 100% — запись завершена.
    const auto sgsProgress = [&progress](std::size_t done, std::size_t total)
    {
        if (done < total)
            progress((std::min)(98, static_cast<int>(100. * done / total)));
    };

    const auto settings = optionGauss();
    if (!settings || !m_source)
        throw std::invalid_argument("Не заданы настройки или источник данных");

    const OptionGaussData &data = *settings;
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

    const bool useSgs = data.getMethod() == OptionGaussData::Method::SGS;
    const quint64 seed = data.getSeedEnable()
        ? data.getSeed()
        : QRandomGenerator::global()->generate64();

    const double range = data.getRadiusInfluence();
    const double partialSill = data.getPartialSill();
    const double nugget = data.getNugget();

    const bool clampRange = data.getMinMax();
    const double minZ = data.getMinMax_Min(), maxZ = data.getMinMax_Max();

    // За один проход заполняем только массив выбранного метода.
    std::vector<sgs::SurfacePoint> sgsPoints;
    std::vector<grfs::Point> grfsPoints;
    std::size_t dropped = 0;
    const auto &dots = m_source->extractDotValues();
    for (const auto &dot : dots)
    {
        if (!std::isfinite(dot.x) || !std::isfinite(dot.y))
            throw std::invalid_argument("Некорректные координаты контрольной точки");

        const double x = grfs::snap_to_edge(dot.x, minx, maxx, stepx);
        const double y = grfs::snap_to_edge(dot.y, miny, maxy, stepy);
        if (x < minx || x > maxx || y < miny || y > maxy)
        {
            ++dropped;
            continue;
        }

        if (!useSgs)
            grfsPoints.push_back({x, y, dot.value});
        else if (dot.weight != 0)
            sgsPoints.push_back({x, y, dot.value, dot.weight});
    }
    if (dropped)
        qInfo() << "Точек за границами поверхности" << dropped;

    std::vector<double> result;
    if (useSgs)
    {
        // Центры ячеек SGS совпадают с узлами GeoSurface.
        const sgs::SurfaceCellGrid grid{
            nx, ny,
            minx - stepx / 2, maxx + stepx / 2,
            miny - stepy / 2, maxy + stepy / 2
        };
        const auto kernel = sgsKernel(data.getModelFunction());
        const sgs::Ellipsoid geometry{{range, range * ratio, 1.}, angle};
        const sgs::Structure structure{kernel, partialSill, geometry};
        const sgs::Covariance covariance{nugget, {structure}};

        auto options = makeSgsOptions(data, ratio, angle);
        options.seed = seed;
        options.progress = std::cref(sgsProgress);

        std::vector<sgs::CellData> hard;
        const auto layer = sgs::prepare_surface_cells(grid, sgsPoints, hard);
        const bool gaussian = options.distribution == sgs::Distribution::gaussian;
        const std::vector<double> base(nx * ny, gaussian ? meanElevation(hard) : 0.);

        sgs::simulate_surface(layer, base, covariance, result, options, hard);
    }
    else
    {
        const grfs::Grid grid{nx, ny, minx, miny, stepx, stepy};
        const auto kernel = grfsKernel(data.getGrfsModel());
        const grfs::Structure structure{kernel, partialSill, range, range * ratio, angle};
        const grfs::Covariance covariance{nugget, {structure}};

        auto options = makeGrfsOptions(data);
        const bool local = options.search_mode == grfs::SearchMode::local
            && options.max_neighbors < grfsPoints.size();
        const int planShare = local ? 20 : 60;
        options.progress = [&progress, planShare](int p) { progress(planShare * p / 100); };
        const grfs::Simulator sim(grid, covariance, grfsPoints, {}, options);

        grfs::Workspace work;
        work.progress = [&progress, local, planShare](int p)
        {
            if (p == 100)
                return;
            // В GRFS локальный обход узлов занимает интервал 35–80% генерации.
            if (local && p <= 35)
                progress(planShare + 10 * p / 35);
            else if (local && p <= 80)
                progress(30 + 65 * (p - 35) / 45);
            else if (local)
                progress(95 + (p - 80) / 5);
            else
                progress(planShare + (100 - planShare) * p / 100);
        };
        sim.generate(seed, result, work);
    }

    if (result.size() != nx * ny)
        throw std::runtime_error("Размер результата не совпадает с сеткой поверхности");

    if (clampRange)
    {
        for (double &value : result)
            value = std::clamp(value, minZ, maxZ);
    }

    progress(99);
    writeSurface(surf.buffer(), result);
    progress(100);
}
