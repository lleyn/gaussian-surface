#include "FormValidation.h"

#include <cmath>
#include <limits>

namespace gaussian_surface::ui {
namespace {

bool validVariogramType(VariogramType type)
{
    switch (type) {
    case VariogramType::Spherical:
    case VariogramType::Gaussian:
    case VariogramType::Exponential:
    case VariogramType::Matern32:
        return true;
    }
    return false;
}

bool positiveFinite(double value)
{
    return std::isfinite(value) && value > 0;
}

QString legacyError(const CovarianceParameters& parameters)
{
    if (!validVariogramType(parameters.variogram))
        return QStringLiteral("Выберите тип вариограммы.");
    if (!positiveFinite(parameters.standardDeviation))
        return QStringLiteral("Стандартное отклонение поля должно быть положительным конечным числом.");
    const double variance = parameters.standardDeviation * parameters.standardDeviation;
    if (!positiveFinite(variance))
        return QStringLiteral("Квадрат стандартного отклонения поля выходит за пределы числовой точности.");
    if (!std::isfinite(parameters.nugget) || parameters.nugget < 0 || parameters.nugget > variance)
        return QStringLiteral("Наггет должен лежать между нулём и квадратом стандартного отклонения поля.");
    if (!positiveFinite(parameters.range))
        return QStringLiteral("Радиус вариограммы должен быть положительным конечным числом.");
    if (!positiveFinite(parameters.anisotropyRatio) || parameters.anisotropyRatio > 1)
        return QStringLiteral("Отношение радиусов должно быть больше нуля и не больше единицы.");
    if (parameters.range * parameters.anisotropyRatio == 0)
        return QStringLiteral("Малый радиус слишком мал для заданного отношения радиусов.");
    if (!std::isfinite(parameters.azimuthDegrees))
        return QStringLiteral("Азимут должен быть конечным числом.");
    return {};
}

QString variogramError(const VariogramParameters& parameters)
{
    if (!validVariogramType(parameters.type))
        return QStringLiteral("Выберите тип вариограммы.");
    if (!positiveFinite(parameters.totalSill))
        return QStringLiteral("Полная дисперсия вариограммы должна быть положительным конечным числом.");
    if (!std::isfinite(parameters.nugget) || parameters.nugget < 0 || parameters.nugget > parameters.totalSill)
        return QStringLiteral("Наггет должен лежать между нулём и полной дисперсией вариограммы.");
    if (!positiveFinite(parameters.majorRange))
        return QStringLiteral("Большой радиус должен быть положительным конечным числом.");
    if (!positiveFinite(parameters.minorRange) || parameters.minorRange > parameters.majorRange)
        return QStringLiteral("Малый радиус должен быть больше нуля и не больше большого радиуса.");
    if (parameters.minorRange / parameters.majorRange == 0)
        return QStringLiteral("Отношение малого радиуса к большому слишком мало для расчёта.");
    if (!std::isfinite(parameters.azimuthDegrees))
        return QStringLiteral("Азимут должен быть конечным числом.");
    return {};
}

QString distributionError(const DistributionSettings& distribution)
{
    if (distribution.minimum && !std::isfinite(*distribution.minimum))
        return QStringLiteral("Нижняя граница должна быть конечным числом.");
    if (distribution.maximum && !std::isfinite(*distribution.maximum))
        return QStringLiteral("Верхняя граница должна быть конечным числом.");
    if (distribution.minimum && distribution.maximum && *distribution.minimum > *distribution.maximum)
        return QStringLiteral("Нижняя граница не может превышать верхнюю.");
    if (distribution.type == DistributionType::Empirical)
        return {};
    if (distribution.type != DistributionType::Normal)
        return QStringLiteral("Выберите распределение.");
    if (distribution.estimateNormal)
        return {};
    if (!std::isfinite(distribution.mean))
        return QStringLiteral("Среднее нормального распределения должно быть конечным числом.");
    if (!std::isfinite(distribution.standardDeviation) || distribution.standardDeviation < 0)
        return QStringLiteral("Стандартное отклонение распределения должно быть конечным и неотрицательным.");
    if (!distribution.minimum && !distribution.maximum)
        return {};

    const double lower = distribution.minimum.value_or(-std::numeric_limits<double>::infinity());
    const double upper = distribution.maximum.value_or(std::numeric_limits<double>::infinity());
    if (distribution.standardDeviation == 0) {
        if (distribution.mean < lower || distribution.mean > upper)
            return QStringLiteral("При нулевом отклонении среднее должно находиться внутри заданных границ.");
    } else {
        const auto cdf = [&](double value) {
            const double score = (value - distribution.mean) / distribution.standardDeviation;
            return 0.5 * std::erfc(-score / std::sqrt(2.0));
        };
        if (cdf(upper) - cdf(lower) < 1e-14)
            return QStringLiteral("Вероятность внутри заданных границ слишком мала. Проверьте границы, среднее и отклонение.");
    }
    return {};
}

QString searchError(const SimulationSettings& settings)
{
    const auto& search = settings.search;
    if (!positiveFinite(search.radiusMultiplier) || !std::isfinite(search.radiusMultiplier * search.radiusMultiplier))
        return QStringLiteral("Задайте положительный множитель радиуса поиска с конечным квадратом.");
    if (search.refinements > maximumGridRefinements)
        return QStringLiteral("Число сгущений сетки должно быть от 0 до %1.").arg(maximumGridRefinements);
    if (search.mode != SearchMode::Separate && search.mode != SearchMode::Combined)
        return QStringLiteral("Выберите режим поиска соседей.");
    if (settings.method == SimulationMethod::Spectral)
        return {};

    const auto cap = maximumSearchNeighbors;
    if (search.mode == SearchMode::Combined) {
        if (search.maxCombined == 0 || search.maxCombined > cap)
            return QStringLiteral("Общий максимум соседей должен быть от 1 до %1.").arg(qulonglong(cap));
    } else {
        if (search.minData > search.maxData)
            return QStringLiteral("Минимум исходных точек не может превышать их максимум.");
        if (search.maxData > cap || search.maxSimulated > cap ||
            search.maxData + search.maxSimulated == 0 || search.maxData + search.maxSimulated > cap)
            return QStringLiteral("Сумма максимумов исходных точек и смоделированных узлов должна быть от 1 до %1.").arg(qulonglong(cap));
    }
    return {};
}

} // namespace

QString validationError(const FormSettings& settings)
{
    if (settings.api == SimulatorApi::Legacy)
        return legacyError(settings.legacy);
    if (settings.api != SimulatorApi::Configured)
        return QStringLiteral("Выберите вариант расчёта.");
    const auto& simulation = settings.simulation;
    if (simulation.method != SimulationMethod::Spectral && simulation.method != SimulationMethod::SequentialGaussian)
        return QStringLiteral("Выберите метод моделирования.");
    if (simulation.input != InputMode::BaseResiduals && simulation.input != InputMode::PointsOnly)
        return QStringLiteral("Выберите режим использования базовой поверхности.");
    if (simulation.kriging != KrigingType::Simple && simulation.kriging != KrigingType::Ordinary)
        return QStringLiteral("Выберите тип кригинга.");
    if (simulation.method == SimulationMethod::Spectral && simulation.kriging != KrigingType::Simple)
        return QStringLiteral("Для спектрального метода выберите простой кригинг.");
    if (const auto error = variogramError(settings.variogram); !error.isEmpty())
        return error;
    if (const auto error = distributionError(simulation.distribution); !error.isEmpty())
        return error;
    return searchError(simulation);
}

} // namespace gaussian_surface::ui
