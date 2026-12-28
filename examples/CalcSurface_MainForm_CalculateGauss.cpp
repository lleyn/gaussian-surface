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
    // В автономных заголовках compact-minimal-final доступны только границы этапов.
    template<class T, class = void>
    constexpr bool hasProgress = false;

    template<class T>
    constexpr bool hasProgress<T, std::void_t<decltype(&T::progress)>> = true;

    class CalculationProgress
    {
        GeoCalc::Solvers::ProgresSender &sender;
        int previous = -1;

    public:
        explicit CalculationProgress(GeoCalc::Solvers::ProgresSender &pgp) : sender(pgp) {}

        void operator()(int percent)
        {
            if (percent <= previous)
                return;
            previous = percent;
            bool abort = false;
            emit sender.progress(abort, percent);
            // На 100% поверхность уже записана. Отменить можно только до записи.
            if (abort && percent < 100)
                throw std::runtime_error("aborted");
        }

        void part(int from, int to, std::size_t done, std::size_t total)
        {
            // Отношение вычисляем до умножения, чтобы избежать переполнения size_t.
            const double fraction = done < total ? double(done) / double(total) : 1.;
            (*this)(from + static_cast<int>((to - from) * fraction));
        }

        template<class Stage>
        void track(Stage &stage, int from, int to)
        {
            if constexpr (hasProgress<Stage>)
                stage.progress = [this, from, to](std::size_t done, std::size_t total = 100)
                {
                    part(from, to, done, total);
                };
        }
    };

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
}

void DataModel::calculateGauss(GeoSurface &surf, GeoCalc::Solvers::ProgresSender &pgp)
{
    CalculationProgress progress(pgp);
    progress(0);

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

    const double range = data.getRadiusInfluence();
    const quint64 seed = data.getSeedEnable() ? data.getSeed() : QRandomGenerator::global()->generate64();
    const bool useSgs = data.getMethod() == OptionGaussData::Method::SGS;
    const bool minmax = data.getMinMax();
    const double minZ = data.getMinMax_Min(), maxZ = data.getMinMax_Max();

    // Обходим источник ровно один раз. В прогресс входят и пропущенные строки.
    const auto collectPoints = [&](auto append)
    {
        progress(2);
        const auto &dots = m_source->extractDotValues();
        const auto count = static_cast<std::size_t>(dots.size());
        std::size_t read = 0, dropped = 0;
        for (const auto &dot : dots)
        {
            if (!std::isfinite(dot.x) || !std::isfinite(dot.y))
                throw std::invalid_argument("Некорректные координаты контрольной точки");
            const double x = surface_grfs::snap_to_edge(dot.x, minx, maxx, stepx);
            const double y = surface_grfs::snap_to_edge(dot.y, miny, maxy, stepy);
            if (x < minx || x > maxx || y < miny || y > maxy)
                ++dropped;
            else
                append(x, y, dot);
            if (++read % 1024 == 0)
                progress.part(2, 10, read, count);
        }
        if (dropped)
            qInfo() << "Точек за границами поверхности" << dropped;
        progress(10);
    };

    // Хост получает результат только после последней возможности отмены.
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

        std::vector<sgs::SurfacePoint> points;
        collectPoints([&](double x, double y, const auto &dot)
        {
            if (dot.weight != 0)
                points.push_back({x, y, dot.value, dot.weight});
        });

        std::vector<sgs::CellData> hard;
        const auto layer = sgs::prepare_surface_cells(grid, points, hard);
        progress(15);
        const double level = options.distribution == sgs::Distribution::gaussian ? meanElevation(hard) : 0.;
        const std::vector<double> base(nx * ny, level);
        progress(20);
        progress.track(options, 20, 90);
        sgs::simulate_surface(layer, base, covariance, result, options, hard);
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

        std::vector<surface_grfs::Point> points;
        collectPoints([&](double x, double y, const auto &dot)
        {
            points.push_back({x, y, dot.value});
        });

        progress.track(options, 10, 40);
        const surface_grfs::Simulator sim(grid, covariance, points, {}, options);
        progress(40);
        surface_grfs::Workspace work;
        progress.track(work, 40, 90);
        sim.generate(seed, result, work);
    }

    if (result.size() != nx * ny)
        throw std::runtime_error("Размер результата не совпадает с сеткой поверхности");
    progress(90);

    // Ограничиваем готовую карту после привязки к контрольным точкам.
    if (minmax)
    {
        for (std::size_t i = 0; i < result.size(); ++i)
        {
            result[i] = std::clamp(result[i], minZ, maxZ);
            if ((i + 1) % 4096 == 0)
                progress.part(90, 95, i + 1, result.size());
        }
    }

    progress(95);
    writeSurface(surf.buffer(), result);
    progress(100);
}
