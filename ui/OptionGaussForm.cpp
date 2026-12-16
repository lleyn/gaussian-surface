#include <gaussian_surface/ui/OptionGaussForm.h>

#include <cmath>
#include <limits>

using namespace GeoOperations;
using namespace CalcSurface;

OptionGaussData::OptionGaussData(QObject *parent)
    : OptionData(parent),
      m_method(Method::SGS),
      m_model_func(static_cast<ModelFunction>(def_model_func)),
      m_grfs_model(GrfsModel::SPHERICAL),
      m_radius_influence(def_radius),
      m_partial_sill(1),
      m_nugget(0),
      m_minmax(false),
      m_min(0),
      m_max(0),
      m_seed_enable(false),
      m_seed(def_seed),
      m_kriging(Kriging::SIMPLE),
      m_residual_mean(0),
      m_search_radius(def_radius),
      m_max_neighbors(16),
      m_grfs_kriging(Kriging::SIMPLE),
      m_search_mode(SearchMode::GLOBAL),
      m_grfs_max_neighbors(12),
      m_approximate_search(false),
      m_simulation_extent_factor(1),
      m_colocated_cokriging(false),
      m_correlation_coefficient(0.8),
      m_estimate_correlation(false),
      m_distribution(Distribution::GAUSSIAN),
      m_estimate_normal(false),
      m_normal_mean(0),
      m_standard_deviation(1),
      m_minimum_mode(BoundMode::AUTOMATIC),
      m_maximum_mode(BoundMode::AUTOMATIC),
      m_distribution_minimum(0),
      m_distribution_maximum(0),
      m_mean_enable(false),
      m_mean(0),
      m_fft_threads(1),
      m_max_embedding_nodes(16 * 1024 * 1024),
      m_max_control_points(2048)
{
#ifdef GAUSSIAN_SURFACE_STANDALONE
    connect(this, &OptionData::modelDataChanged, this, &OptionGaussData::updateSettings);
    updateSettings();
#endif
}

int OptionGaussData::saveSettings(GeoSettingsWrapper &gsw) const
{
    gsw.setValue("algorithm", static_cast<int>(m_method));
    gsw.setValue("model", static_cast<int>(m_model_func));
    gsw.setValue("grfs/model", static_cast<int>(m_grfs_model));
    gsw.setValue("radius", m_radius_influence);
    gsw.setValue("partial_sill", m_partial_sill);
    gsw.setValue("nugget", m_nugget);
    gsw.setValue("minmax", m_minmax);
    gsw.setValue("min", m_min);
    gsw.setValue("max", m_max);
    gsw.setValue("seed_set", m_seed_enable);
    gsw.setValue("seed", QString::number(m_seed));

    gsw.setValue("sgs/kriging", static_cast<int>(m_kriging));
    gsw.setValue("sgs/residual_mean", m_residual_mean);
    gsw.setValue("sgs/search_radius", m_search_radius);
    gsw.setValue("sgs/max_neighbors", QString::number(m_max_neighbors));

    gsw.setValue("grfs/kriging", static_cast<int>(m_grfs_kriging));
    gsw.setValue("grfs/search_mode", static_cast<int>(m_search_mode));
    gsw.setValue("grfs/max_neighbors", QString::number(m_grfs_max_neighbors));
    gsw.setValue("grfs/approximate_search", m_approximate_search);
    gsw.setValue("grfs/simulation_extent_factor", m_simulation_extent_factor);

    gsw.setValue("cokriging/colocated_cokriging", m_colocated_cokriging);
    gsw.setValue("cokriging/secondary_variable", m_secondary_variable);
    gsw.setValue("cokriging/correlation_coefficient", m_correlation_coefficient);
    gsw.setValue("cokriging/estimate_correlation", m_estimate_correlation);

    // Retain the original distribution keys for existing CalcSurface projects.
    gsw.setValue("grfs/distribution", static_cast<int>(m_distribution));
    gsw.setValue("grfs/estimate_normal", m_estimate_normal);
    gsw.setValue("grfs/normal_mean", m_normal_mean);
    gsw.setValue("grfs/standard_deviation", m_standard_deviation);
    gsw.setValue("grfs/minimum_mode", static_cast<int>(m_minimum_mode));
    gsw.setValue("grfs/maximum_mode", static_cast<int>(m_maximum_mode));
    gsw.setValue("grfs/distribution_minimum", m_distribution_minimum);
    gsw.setValue("grfs/distribution_maximum", m_distribution_maximum);
    gsw.setValue("grfs/use_mean", m_mean_enable);
    gsw.setValue("grfs/mean", m_mean);
    gsw.setValue("grfs/fft_threads", QString::number(m_fft_threads));
    gsw.setValue("grfs/max_embedding_nodes", QString::number(m_max_embedding_nodes));
    gsw.setValue("grfs/max_control_points", QString::number(m_max_control_points));
    return 0;
}

void OptionGaussData::restoreSettings(GeoSettingsWrapper &gsw, [[maybe_unused]] int version)
{
    restoreSettings(gsw);
}

bool OptionGaussData::restoreSettings(GeoSettingsWrapper &gsw)
{
    OptionGaussData data;
    bool ok = true;

    data.m_method = static_cast<Method>(gsw.value("algorithm", static_cast<int>(data.m_method)).toInt(&ok));
    if (!ok) return false;
    data.m_model_func = static_cast<ModelFunction>(gsw.value("model", static_cast<int>(data.m_model_func)).toInt(&ok));
    if (!ok) return false;
    data.m_grfs_model = static_cast<GrfsModel>(gsw.value("grfs/model", static_cast<int>(data.m_grfs_model)).toInt(&ok));
    if (!ok) return false;
    data.m_radius_influence = gsw.value("radius", data.m_radius_influence).toReal(&ok);
    if (!ok) return false;
    data.m_partial_sill = gsw.value("partial_sill", data.m_partial_sill).toReal(&ok);
    if (!ok) return false;
    data.m_nugget = gsw.value("nugget", data.m_nugget).toReal(&ok);
    if (!ok) return false;
    data.m_minmax = gsw.value("minmax", data.m_minmax).toBool();
    data.m_min = gsw.value("min", data.m_min).toReal(&ok);
    if (!ok) return false;
    data.m_max = gsw.value("max", data.m_max).toReal(&ok);
    if (!ok) return false;
    data.m_seed_enable = gsw.value("seed_set", data.m_seed_enable).toBool();
    data.m_seed = gsw.value("seed", QString::number(data.m_seed)).toString().toULongLong(&ok);
    if (!ok) return false;

    data.m_kriging = static_cast<Kriging>(gsw.value("sgs/kriging", static_cast<int>(data.m_kriging)).toInt(&ok));
    if (!ok) return false;
    data.m_residual_mean = gsw.value("sgs/residual_mean", data.m_residual_mean).toReal(&ok);
    if (!ok) return false;
    const auto oldRadius = gsw.value("sgs/search_major", data.m_search_radius);
    data.m_search_radius = gsw.value("sgs/search_radius", oldRadius).toReal(&ok);
    if (!ok) return false;
    data.m_max_neighbors = gsw.value("sgs/max_neighbors", QString::number(data.m_max_neighbors)).toString().toULongLong(&ok);
    if (!ok) return false;

    data.m_grfs_kriging = static_cast<Kriging>(gsw.value("grfs/kriging", static_cast<int>(data.m_grfs_kriging)).toInt(&ok));
    if (!ok) return false;
    data.m_search_mode = static_cast<SearchMode>(gsw.value("grfs/search_mode", static_cast<int>(data.m_search_mode)).toInt(&ok));
    if (!ok) return false;
    data.m_grfs_max_neighbors = gsw.value("grfs/max_neighbors", QString::number(data.m_grfs_max_neighbors)).toString().toULongLong(&ok);
    if (!ok) return false;
    data.m_approximate_search = gsw.value("grfs/approximate_search", data.m_approximate_search).toBool();
    data.m_simulation_extent_factor = gsw.value("grfs/simulation_extent_factor", data.m_simulation_extent_factor).toReal(&ok);
    if (!ok) return false;
    data.m_colocated_cokriging = gsw.value("cokriging/colocated_cokriging", data.m_colocated_cokriging).toBool();
    data.m_secondary_variable = gsw.value("cokriging/secondary_variable", data.m_secondary_variable).toString();
    data.m_correlation_coefficient = gsw.value("cokriging/correlation_coefficient", data.m_correlation_coefficient).toReal(&ok);
    if (!ok) return false;
    data.m_estimate_correlation = gsw.value("cokriging/estimate_correlation", data.m_estimate_correlation).toBool();
    data.m_distribution = static_cast<Distribution>(gsw.value("grfs/distribution", static_cast<int>(data.m_distribution)).toInt(&ok));
    if (!ok) return false;
    data.m_estimate_normal = gsw.value("grfs/estimate_normal", data.m_estimate_normal).toBool();
    data.m_normal_mean = gsw.value("grfs/normal_mean", data.m_normal_mean).toReal(&ok);
    if (!ok) return false;
    data.m_standard_deviation = gsw.value("grfs/standard_deviation", data.m_standard_deviation).toReal(&ok);
    if (!ok) return false;
    data.m_minimum_mode = static_cast<BoundMode>(gsw.value("grfs/minimum_mode", static_cast<int>(data.m_minimum_mode)).toInt(&ok));
    if (!ok) return false;
    data.m_maximum_mode = static_cast<BoundMode>(gsw.value("grfs/maximum_mode", static_cast<int>(data.m_maximum_mode)).toInt(&ok));
    if (!ok) return false;
    data.m_distribution_minimum = gsw.value("grfs/distribution_minimum", data.m_distribution_minimum).toReal(&ok);
    if (!ok) return false;
    data.m_distribution_maximum = gsw.value("grfs/distribution_maximum", data.m_distribution_maximum).toReal(&ok);
    if (!ok) return false;
    data.m_mean_enable = gsw.value("grfs/use_mean", data.m_mean_enable).toBool();
    data.m_mean = gsw.value("grfs/mean", data.m_mean).toReal(&ok);
    if (!ok) return false;
    data.m_fft_threads = gsw.value("grfs/fft_threads", QString::number(data.m_fft_threads)).toString().toULongLong(&ok);
    if (!ok) return false;
    data.m_max_embedding_nodes = gsw.value("grfs/max_embedding_nodes", QString::number(data.m_max_embedding_nodes)).toString().toULongLong(&ok);
    if (!ok) return false;
    data.m_max_control_points = gsw.value("grfs/max_control_points", QString::number(data.m_max_control_points)).toString().toULongLong(&ok);
    if (!ok) return false;

    if (!data.validationError().isEmpty())
        return false;

    m_method = data.m_method;
    m_model_func = data.m_model_func;
    m_grfs_model = data.m_grfs_model;
    m_radius_influence = data.m_radius_influence;
    m_partial_sill = data.m_partial_sill;
    m_nugget = data.m_nugget;
    m_minmax = data.m_minmax;
    m_min = data.m_min;
    m_max = data.m_max;
    m_seed_enable = data.m_seed_enable;
    m_seed = data.m_seed;
    m_kriging = data.m_kriging;
    m_residual_mean = data.m_residual_mean;
    m_search_radius = data.m_search_radius;
    m_max_neighbors = data.m_max_neighbors;
    m_grfs_kriging = data.m_grfs_kriging;
    m_search_mode = data.m_search_mode;
    m_grfs_max_neighbors = data.m_grfs_max_neighbors;
    m_approximate_search = data.m_approximate_search;
    m_simulation_extent_factor = data.m_simulation_extent_factor;
    m_colocated_cokriging = data.m_colocated_cokriging;
    m_secondary_variable = data.m_secondary_variable;
    m_correlation_coefficient = data.m_correlation_coefficient;
    m_estimate_correlation = data.m_estimate_correlation;
    m_distribution = data.m_distribution;
    m_estimate_normal = data.m_estimate_normal;
    m_normal_mean = data.m_normal_mean;
    m_standard_deviation = data.m_standard_deviation;
    m_minimum_mode = data.m_minimum_mode;
    m_maximum_mode = data.m_maximum_mode;
    m_distribution_minimum = data.m_distribution_minimum;
    m_distribution_maximum = data.m_distribution_maximum;
    m_mean_enable = data.m_mean_enable;
    m_mean = data.m_mean;
    m_fft_threads = data.m_fft_threads;
    m_max_embedding_nodes = data.m_max_embedding_nodes;
    m_max_control_points = data.m_max_control_points;

    emit modelDataChanged(true);
    return true;
}

QString OptionGaussData::validationError() const
{
    if (m_method != Method::SGS && m_method != Method::GRFS)
        return tr("Выберите алгоритм моделирования.");
    if (m_model_func != ModelFunction::SPHERICAL && m_model_func != ModelFunction::GAUSSIAN &&
        m_model_func != ModelFunction::EXPONENTIAL)
        return tr("Выберите модель вариограммы SGS.");
    if (m_grfs_model < GrfsModel::SPHERICAL || m_grfs_model > GrfsModel::MATERN32)
        return tr("Выберите модель вариограммы GRFS.");
    if (m_nugget < 0 || m_partial_sill < 0 || !std::isfinite(m_nugget + m_partial_sill) ||
        m_nugget + m_partial_sill <= 0)
        return tr("Дисперсии должны быть неотрицательными, а их сумма — положительной.");
    if (!std::isfinite(m_radius_influence) || m_radius_influence <= 0)
        return tr("Радиус влияния должен быть положительным.");
    if (m_minmax && (!std::isfinite(m_min) || !std::isfinite(m_max) || m_min > m_max))
        return tr("Минимум не может превышать максимум.");
    if (m_kriging != Kriging::SIMPLE && m_kriging != Kriging::ORDINARY)
        return tr("Выберите тип кригинга.");
    if (!std::isfinite(m_residual_mean) || !m_max_neighbors)
        return tr("Проверьте среднее отклонение и количество соседей.");
    if (!std::isfinite(m_search_radius) || m_search_radius <= 0)
        return tr("Радиус поиска должен быть положительным.");
    if (m_grfs_kriging != Kriging::SIMPLE && m_grfs_kriging != Kriging::ORDINARY)
        return tr("Выберите тип кригинга GRFS.");
    if (m_search_mode != SearchMode::GLOBAL && m_search_mode != SearchMode::LOCAL)
        return tr("Выберите режим поиска GRFS.");
    if (!m_grfs_max_neighbors || m_grfs_max_neighbors > (std::numeric_limits<std::size_t>::max)())
        return tr("Укажите положительное количество соседей GRFS.");
    if (!std::isfinite(m_simulation_extent_factor) || m_simulation_extent_factor < 0)
        return tr("Коэффициент расширения FFT должен быть конечным и неотрицательным.");
    if (m_colocated_cokriging && m_secondary_variable.trimmed().isEmpty())
        return tr("Выберите вторичную карту для совместного кригинга.");
    if (!std::isfinite(m_correlation_coefficient) || std::abs(m_correlation_coefficient) > 1)
        return tr("Коэффициент корреляции должен быть от −1 до 1.");
    if (m_distribution < Distribution::GAUSSIAN || m_distribution > Distribution::NORMAL)
        return tr("Выберите распределение.");
    if (m_minimum_mode < BoundMode::AUTOMATIC || m_minimum_mode > BoundMode::RELATIVE ||
        m_maximum_mode < BoundMode::AUTOMATIC || m_maximum_mode > BoundMode::RELATIVE)
        return tr("Выберите тип границ распределения.");
    if (!std::isfinite(m_normal_mean) || !std::isfinite(m_standard_deviation) || m_standard_deviation < 0 ||
        !std::isfinite(m_distribution_minimum) || !std::isfinite(m_distribution_maximum))
        return tr("Проверьте параметры распределения.");
    if (m_distribution != Distribution::GAUSSIAN)
    {
        if ((m_minimum_mode == BoundMode::RELATIVE && m_distribution_minimum < 0) ||
            (m_maximum_mode == BoundMode::RELATIVE && m_distribution_maximum < 0))
            return tr("Расширение диапазона в процентах должно быть неотрицательным.");
        if (m_minimum_mode == BoundMode::ABSOLUTE && m_maximum_mode == BoundMode::ABSOLUTE &&
            m_distribution_minimum > m_distribution_maximum)
            return tr("Нижняя граница распределения превышает верхнюю.");
    }
    if (m_mean_enable && !std::isfinite(m_mean))
        return tr("Задайте конечную среднюю отметку.");
    if (!m_fft_threads || !m_max_embedding_nodes || !m_max_control_points)
        return tr("Число потоков и лимиты GRFS должны быть положительными.");
    return {};
}

OptionGaussForm::OptionGaussForm(QWidget *parent)
    : OptionForm(parent)
{
    setupUi(this);

    algorithmCombo->addItem(tr("SGS — последовательное гауссово моделирование"), static_cast<int>(OptionGaussData::Method::SGS));
    algorithmCombo->addItem(tr("GRFS — моделирование гауссова поля через FFT"), static_cast<int>(OptionGaussData::Method::GRFS));

    variogrammSelectCombo->addItem(tr("Гауссиан"), static_cast<int>(ModelFunction::GAUSSIAN));
    variogrammSelectCombo->addItem(tr("Сферическая"), static_cast<int>(ModelFunction::SPHERICAL));
    variogrammSelectCombo->addItem(tr("Экспоненциальная"), static_cast<int>(ModelFunction::EXPONENTIAL));

    grfsModelCombo->addItem(tr("Гауссиан"), static_cast<int>(OptionGaussData::GrfsModel::GAUSSIAN));
    grfsModelCombo->addItem(tr("Сферическая"), static_cast<int>(OptionGaussData::GrfsModel::SPHERICAL));
    grfsModelCombo->addItem(tr("Экспоненциальная"), static_cast<int>(OptionGaussData::GrfsModel::EXPONENTIAL));
    grfsModelCombo->addItem(tr("Матерна 3/2"), static_cast<int>(OptionGaussData::GrfsModel::MATERN32));

    krigingCombo->addItem(tr("Простой"), static_cast<int>(OptionGaussData::Kriging::SIMPLE));
    krigingCombo->addItem(tr("Обыкновенный"), static_cast<int>(OptionGaussData::Kriging::ORDINARY));

    grfsKrigingCombo->addItem(tr("Простой"), static_cast<int>(OptionGaussData::Kriging::SIMPLE));
    grfsKrigingCombo->addItem(tr("Обыкновенный"), static_cast<int>(OptionGaussData::Kriging::ORDINARY));
    searchModeCombo->addItem(tr("Глобальный"), static_cast<int>(OptionGaussData::SearchMode::GLOBAL));
    searchModeCombo->addItem(tr("Локальный"), static_cast<int>(OptionGaussData::SearchMode::LOCAL));

    distributionCombo->addItem(tr("Гауссово по вариограмме"), static_cast<int>(OptionGaussData::Distribution::GAUSSIAN));
    distributionCombo->addItem(tr("По исходным данным"), static_cast<int>(OptionGaussData::Distribution::EMPIRICAL));
    distributionCombo->addItem(tr("Нормальное"), static_cast<int>(OptionGaussData::Distribution::NORMAL));
    for (auto *combo : {minimumModeCombo, maximumModeCombo})
    {
        combo->addItem(tr("Авто"), static_cast<int>(OptionGaussData::BoundMode::AUTOMATIC));
        combo->addItem(tr("Значение"), static_cast<int>(OptionGaussData::BoundMode::ABSOLUTE));
        combo->addItem(tr("Запас, %"), static_cast<int>(OptionGaussData::BoundMode::RELATIVE));
    }

    setSecondaryVariables({});
    minmaxButton->hide();
    setModel(new OptionGaussData(this));
}

OptionGaussForm::~OptionGaussForm()
{
    if (!m_options.isNull())
        disconnect(m_options, nullptr, this, nullptr);
}

void OptionGaussForm::setModel(OptionGaussData *options)
{
    if (!m_options.isNull())
        disconnect(m_options, nullptr, this, nullptr);

    m_has_statistics = false;
    m_options = options;
    if (!m_options.isNull())
    {
        connect(options, &OptionGaussData::modelDataChanged, this, &OptionGaussForm::updateWidget);
        connect(options, &QObject::destroyed, this, &OptionGaussForm::updateWidget);
    }
    updateWidget();
}

QSharedPointer<OptionData> OptionGaussForm::createOption(bool doInstallOption)
{
    auto opt = QSharedPointer<OptionGaussData>::create();
    if (doInstallOption)
        setModel(opt.data());
    return opt;
}

QSharedPointer<OptionGaussData> OptionGaussForm::createOption()
{
    return createOption(true).staticCast<OptionGaussData>();
}

void OptionGaussForm::updateWidget()
{
    setEnabled(!m_options.isNull());
    if (m_options.isNull())
    {
        showError(tr("Подключите модель настроек."));
        return;
    }

    algorithmCombo->setCurrentIndex(algorithmCombo->findData(static_cast<int>(m_options->getMethod())));
    variogrammSelectCombo->setCurrentIndex(variogrammSelectCombo->findData(static_cast<int>(m_options->getModelFunction())));
    grfsModelCombo->setCurrentIndex(grfsModelCombo->findData(static_cast<int>(m_options->getGrfsModel())));
    radiusInfluenceEdit->setValue(m_options->getRadiusInfluence());
    partialSillEdit->setValue(m_options->getPartialSill());
    nuggetEdit->setValue(m_options->getNugget());

    minmaxCheckBox->setChecked(m_options->getMinMax());
    minSpinBox->setValue(m_options->getMinMax_Min());
    maxSpinBox->setValue(m_options->getMinMax_Max());

    seedCheckBox->setChecked(m_options->getSeedEnable());
    seedSpinBox->setText(QString::number(m_options->getSeed()));

    krigingCombo->setCurrentIndex(krigingCombo->findData(static_cast<int>(m_options->getKriging())));
    residualMeanEdit->setValue(m_options->getResidualMean());
    searchRadiusEdit->setValue(m_options->getSearchRadius());
    maxNeighborsEdit->setText(QString::number(m_options->getMaxNeighbors()));

    grfsKrigingCombo->setCurrentIndex(grfsKrigingCombo->findData(static_cast<int>(m_options->getGrfsKriging())));
    searchModeCombo->setCurrentIndex(searchModeCombo->findData(static_cast<int>(m_options->getSearchMode())));
    grfsMaxNeighborsEdit->setText(QString::number(m_options->getGrfsMaxNeighbors()));
    approximateSearchCheckBox->setChecked(m_options->getApproximateSearch());
    simulationExtentFactorEdit->setValue(m_options->getSimulationExtentFactor());

    const bool local = m_options->getSearchMode() == OptionGaussData::SearchMode::LOCAL;
    grfsMaxNeighborsLabel->setEnabled(local);
    grfsMaxNeighborsEdit->setEnabled(local);
    approximateSearchCheckBox->setEnabled(local);
    searchHint->setText(local ? tr("Для каждого узла выбираются ближайшие точки по расстоянию в XY.")
                              : tr("Все контрольные точки участвуют в одной системе кригинга."));

    meanCheckBox->setChecked(m_options->getMeanEnable());
    meanEdit->setValue(m_options->getMean());
    fftThreadsEdit->setText(QString::number(m_options->getFftThreads()));
    maxEmbeddingNodesEdit->setText(QString::number(m_options->getMaxEmbeddingNodes()));
    maxControlPointsEdit->setText(QString::number(m_options->getMaxControlPoints()));

    setMethodEnabled(m_options->getMethod());
    updateDistribution();
    setMinMaxEnabled(m_options->getMinMax());
    setSeedEnabled(m_options->getSeedEnable());
    meanEdit->setEnabled(m_options->getMeanEnable());
    cokrigingBox->setChecked(m_options->getColocatedCokriging());
    const int index = secondaryVariableCombo->findData(m_options->getSecondaryVariable());
    secondaryVariableCombo->setCurrentIndex(index < 0 ? 0 : index);
    estimateCorrelationCheckBox->setChecked(m_options->getEstimateCorrelation());
    const bool estimate = m_options->getEstimateCorrelation();
    correlationEdit->setEnabled(m_options->getColocatedCokriging() && !estimate);
    correlationEdit->setSpecialValueText(estimate ? tr("Авто") : QString());
    correlationEdit->setValue(estimate ? correlationEdit->minimum() : m_options->getCorrelationCoefficient());
    if (m_options->getColocatedCokriging() && index < 0)
        showError(tr("Карта «%1» недоступна. Выберите другую карту.").arg(m_options->getSecondaryVariable()));
    else
        showError(m_options->validationError());
}

void OptionGaussForm::setMethodEnabled(OptionGaussData::Method method)
{
    const bool sgs = method == OptionGaussData::Method::SGS;
    pages->setCurrentWidget(sgs ? sgsBox : grfsBox);
    resourcesBox->setVisible(!sgs);
    variogrammSelectCombo->setVisible(sgs);
    grfsModelCombo->setVisible(!sgs);
}

void OptionGaussForm::updateDistribution()
{
    using Distribution = OptionGaussData::Distribution;
    const auto type = m_options->getDistribution();
    const bool gaussian = type == Distribution::GAUSSIAN;
    const bool normal = type == Distribution::NORMAL;
    const bool estimate = m_options->getEstimateNormal();
    const bool hasStatistics = m_has_statistics && m_statistics_method == m_options->getMethod();

    residualMeanLabel->setVisible(gaussian);
    residualMeanEdit->setVisible(gaussian);

    distributionCombo->setCurrentIndex(distributionCombo->findData(static_cast<int>(type)));
    meanCheckBox->setVisible(gaussian);
    meanEdit->setVisible(gaussian);
    estimateNormalCheckBox->setVisible(normal);
    estimateNormalCheckBox->setChecked(estimate);
    estimateButton->setVisible(normal && hasStatistics);
    normalMeanEdit->setEnabled(!estimate);
    standardDeviationEdit->setEnabled(!estimate);
    normalMeanEdit->setValue(estimate && hasStatistics ? m_data_mean : m_options->getNormalMean());
    standardDeviationEdit->setValue(estimate && hasStatistics ? m_data_deviation : m_options->getStandardDeviation());
    normalPanel->setVisible(normal && (!estimate || hasStatistics));

    boundsPanel->setVisible(!gaussian);
    estimateBoundsButton->setVisible(hasStatistics && m_has_bounds);
    minimumModeCombo->setCurrentIndex(minimumModeCombo->findData(static_cast<int>(m_options->getMinimumMode())));
    maximumModeCombo->setCurrentIndex(maximumModeCombo->findData(static_cast<int>(m_options->getMaximumMode())));
    setBoundEdit(distributionMinimumEdit, m_options->getMinimumMode(), m_options->getDistributionMinimum());
    setBoundEdit(distributionMaximumEdit, m_options->getMaximumMode(), m_options->getDistributionMaximum());

    if (gaussian)
        distributionHint->setText(tr("Разброс задают наггет и частичная дисперсия."));
    else if (normal)
        distributionHint->setText(tr("Границы усекают распределение. С базовой картой они задаются для отклонений от неё."));
    else
        distributionHint->setText(tr("Авто — границы исходных значений. С базовой картой используются отклонения от неё."));
}

void OptionGaussForm::setBoundEdit(QDoubleSpinBox *edit, OptionGaussData::BoundMode mode, qreal value)
{
    const bool automatic = mode == OptionGaussData::BoundMode::AUTOMATIC;
    edit->setEnabled(!automatic);
    edit->setSpecialValueText(automatic ? tr("—") : QString());
    edit->setValue(automatic ? edit->minimum() : value);
}

void OptionGaussForm::setSecondaryVariables(const QStringList &names)
{
    secondaryVariableCombo->clear();
    secondaryVariableCombo->addItem(tr("Выберите карту"), QString());
    for (const auto &name : names)
        if (!name.trimmed().isEmpty() && secondaryVariableCombo->findData(name) < 0)
            secondaryVariableCombo->addItem(name, name);

    if (!m_options.isNull())
        updateWidget();
}

void OptionGaussForm::setDistributionStatistics(qreal mean, qreal deviation)
{
    const auto missing = std::numeric_limits<qreal>::quiet_NaN();
    setDistributionStatistics(mean, deviation, missing, missing);
}

void OptionGaussForm::setDistributionStatistics(qreal mean, qreal deviation, qreal minimum, qreal maximum)
{
    m_has_bounds = std::isfinite(minimum) && std::isfinite(maximum) && minimum <= maximum;
    m_distribution_min = minimum;
    m_distribution_max = maximum;
    if (!m_options.isNull())
        m_statistics_method = m_options->getMethod();
    m_has_statistics = std::isfinite(mean) && std::isfinite(deviation) && deviation >= 0;
    m_data_mean = mean;
    m_data_deviation = deviation;
    if (!m_options.isNull())
        updateDistribution();
}

void OptionGaussForm::setMinMaxEnabled(bool enable)
{
    minLabel->setEnabled(enable);
    maxLabel->setEnabled(enable);
    minSpinBox->setEnabled(enable);
    maxSpinBox->setEnabled(enable);
    minmaxButton->setEnabled(enable);
}

void OptionGaussForm::setSeedEnabled(bool enable)
{
    seedLabel->setEnabled(enable);
    seedSpinBox->setEnabled(enable);
}

void OptionGaussForm::setDataRange(qreal min, qreal max)
{
    m_data_min = min;
    m_data_max = max;
    minmaxButton->setVisible(std::isfinite(min) && std::isfinite(max) && min <= max);
}

void OptionGaussForm::showError(const QString &message)
{
    errorLabel->setText(message);
    errorLabel->setVisible(!message.isEmpty());
    if (m_valid != message.isEmpty())
    {
        m_valid = message.isEmpty();
        emit validityChanged(m_valid);
    }
}

// Variogram settings

void OptionGaussForm::on_algorithmCombo_activated(int index)
{
    if (!m_options.isNull() && index >= 0)
        m_options->setMethod(static_cast<OptionGaussData::Method>(algorithmCombo->itemData(index).toInt()));
}

void OptionGaussForm::on_variogrammSelectCombo_activated(int index)
{
    if (!m_options.isNull() && index >= 0)
        m_options->setModelFunction(static_cast<ModelFunction>(variogrammSelectCombo->itemData(index).toInt()));
}

void OptionGaussForm::on_grfsModelCombo_activated(int index)
{
    if (!m_options.isNull() && index >= 0)
        m_options->setGrfsModel(static_cast<OptionGaussData::GrfsModel>(grfsModelCombo->itemData(index).toInt()));
}

void OptionGaussForm::on_radiusInfluenceEdit_editingFinished()
{
    if (!m_options.isNull())
        m_options->setRadiusInfluence(radiusInfluenceEdit->value());
}

void OptionGaussForm::on_partialSillEdit_editingFinished()
{
    if (!m_options.isNull())
        m_options->setPartialSill(partialSillEdit->value());
}

void OptionGaussForm::on_nuggetEdit_editingFinished()
{
    if (!m_options.isNull())
        m_options->setNugget(nuggetEdit->value());
}

// MinMax settings

void OptionGaussForm::on_minmaxCheckBox_clicked(bool check)
{
    if (!m_options.isNull())
        m_options->setMinMax(check);
}

void OptionGaussForm::on_minSpinBox_editingFinished()
{
    if (!m_options.isNull())
        m_options->setMinMax_Min(minSpinBox->value());
}

void OptionGaussForm::on_maxSpinBox_editingFinished()
{
    if (!m_options.isNull())
        m_options->setMinMax_Max(maxSpinBox->value());
}

void OptionGaussForm::on_minmaxButton_clicked()
{
    if (m_options.isNull())
        return;

    m_options->setMinMax_Min(m_data_min);
    m_options->setMinMax_Max(m_data_max);
}

// Seed settings

void OptionGaussForm::on_seedCheckBox_clicked(bool check)
{
    if (!m_options.isNull())
        m_options->setSeedEnable(check);
}

void OptionGaussForm::on_seedSpinBox_editingFinished()
{
    if (m_options.isNull())
        return;

    bool ok = false;
    const quint64 value = seedSpinBox->text().trimmed().toULongLong(&ok);
    if (!ok)
    {
        showError(tr("Проверьте поле «%1».").arg(seedSpinBox->accessibleName()));
        return;
    }
    m_options->setSeed(value);
}

// SGS settings

void OptionGaussForm::on_krigingCombo_activated(int index)
{
    if (!m_options.isNull() && index >= 0)
        m_options->setKriging(static_cast<OptionGaussData::Kriging>(krigingCombo->itemData(index).toInt()));
}

void OptionGaussForm::on_residualMeanEdit_editingFinished()
{
    if (!m_options.isNull())
        m_options->setResidualMean(residualMeanEdit->value());
}

void OptionGaussForm::on_searchRadiusEdit_editingFinished()
{
    if (!m_options.isNull())
        m_options->setSearchRadius(searchRadiusEdit->value());
}

void OptionGaussForm::on_maxNeighborsEdit_editingFinished()
{
    if (m_options.isNull())
        return;

    bool ok = false;
    const quint64 value = maxNeighborsEdit->text().trimmed().toULongLong(&ok);
    if (!ok || !value || value > (std::numeric_limits<std::size_t>::max)())
    {
        showError(tr("Проверьте поле «%1».").arg(maxNeighborsEdit->accessibleName()));
        return;
    }
    m_options->setMaxNeighbors(value);
}

// GRFS settings

void OptionGaussForm::on_grfsKrigingCombo_activated(int index)
{
    if (!m_options.isNull() && index >= 0)
        m_options->setGrfsKriging(static_cast<OptionGaussData::Kriging>(grfsKrigingCombo->itemData(index).toInt()));
}

void OptionGaussForm::on_searchModeCombo_activated(int index)
{
    if (!m_options.isNull() && index >= 0)
        m_options->setSearchMode(static_cast<OptionGaussData::SearchMode>(searchModeCombo->itemData(index).toInt()));
}

void OptionGaussForm::on_grfsMaxNeighborsEdit_editingFinished()
{
    if (m_options.isNull())
        return;

    bool ok = false;
    const quint64 value = grfsMaxNeighborsEdit->text().trimmed().toULongLong(&ok);
    if (!ok || !value || value > (std::numeric_limits<std::size_t>::max)())
    {
        showError(tr("Укажите положительное количество соседей GRFS."));
        return;
    }
    m_options->setGrfsMaxNeighbors(value);
}

void OptionGaussForm::on_approximateSearchCheckBox_clicked(bool check)
{
    if (!m_options.isNull())
        m_options->setApproximateSearch(check);
}

void OptionGaussForm::on_simulationExtentFactorEdit_editingFinished()
{
    if (!m_options.isNull())
        m_options->setSimulationExtentFactor(simulationExtentFactorEdit->value());
}

// Shared SGS and GRFS settings

void OptionGaussForm::on_cokrigingBox_clicked(bool check)
{
    if (!m_options.isNull())
        m_options->setColocatedCokriging(check);
}

void OptionGaussForm::on_secondaryVariableCombo_activated(int index)
{
    if (!m_options.isNull() && index >= 0)
        m_options->setSecondaryVariable(secondaryVariableCombo->itemData(index).toString());
}

void OptionGaussForm::on_correlationEdit_editingFinished()
{
    if (!m_options.isNull() && !m_options->getEstimateCorrelation())
        m_options->setCorrelationCoefficient(correlationEdit->value());
}

void OptionGaussForm::on_estimateCorrelationCheckBox_clicked(bool check)
{
    if (!m_options.isNull())
        m_options->setEstimateCorrelation(check);
}

void OptionGaussForm::on_distributionCombo_activated(int index)
{
    if (!m_options.isNull() && index >= 0)
        m_options->setDistribution(static_cast<OptionGaussData::Distribution>(distributionCombo->itemData(index).toInt()));
}

void OptionGaussForm::on_estimateNormalCheckBox_clicked(bool check)
{
    if (!m_options.isNull())
        m_options->setEstimateNormal(check);
}

void OptionGaussForm::on_normalMeanEdit_editingFinished()
{
    if (!m_options.isNull())
        m_options->setNormalMean(normalMeanEdit->value());
}

void OptionGaussForm::on_standardDeviationEdit_editingFinished()
{
    if (!m_options.isNull())
        m_options->setStandardDeviation(standardDeviationEdit->value());
}

void OptionGaussForm::on_minimumModeCombo_activated(int index)
{
    if (!m_options.isNull() && index >= 0)
        m_options->setMinimumMode(static_cast<OptionGaussData::BoundMode>(minimumModeCombo->itemData(index).toInt()));
}

void OptionGaussForm::on_maximumModeCombo_activated(int index)
{
    if (!m_options.isNull() && index >= 0)
        m_options->setMaximumMode(static_cast<OptionGaussData::BoundMode>(maximumModeCombo->itemData(index).toInt()));
}

void OptionGaussForm::on_distributionMinimumEdit_editingFinished()
{
    if (!m_options.isNull() && distributionMinimumEdit->isEnabled())
        m_options->setDistributionMinimum(distributionMinimumEdit->value());
}

void OptionGaussForm::on_distributionMaximumEdit_editingFinished()
{
    if (!m_options.isNull() && distributionMaximumEdit->isEnabled())
        m_options->setDistributionMaximum(distributionMaximumEdit->value());
}

void OptionGaussForm::on_estimateButton_clicked()
{
    if (m_options.isNull() || !m_has_statistics || m_statistics_method != m_options->getMethod())
        return;

    m_options->setNormalMean(m_data_mean);
    m_options->setStandardDeviation(m_data_deviation);
    m_options->setEstimateNormal(false);
}

void OptionGaussForm::on_estimateBoundsButton_clicked()
{
    if (m_options.isNull() || !m_has_statistics || !m_has_bounds || m_statistics_method != m_options->getMethod())
        return;

    m_options->setMinimumMode(OptionGaussData::BoundMode::ABSOLUTE);
    m_options->setMaximumMode(OptionGaussData::BoundMode::ABSOLUTE);
    m_options->setDistributionMinimum(m_distribution_min);
    m_options->setDistributionMaximum(m_distribution_max);
}

void OptionGaussForm::on_meanCheckBox_clicked(bool check)
{
    if (!m_options.isNull())
        m_options->setMeanEnable(check);
}

void OptionGaussForm::on_meanEdit_editingFinished()
{
    if (!m_options.isNull())
        m_options->setMean(meanEdit->value());
}

void OptionGaussForm::on_fftThreadsEdit_editingFinished()
{
    if (m_options.isNull())
        return;

    bool ok = false;
    const quint64 value = fftThreadsEdit->text().trimmed().toULongLong(&ok);
    if (!ok || !value || value > (std::numeric_limits<std::size_t>::max)())
    {
        showError(tr("Проверьте поле «%1».").arg(fftThreadsEdit->accessibleName()));
        return;
    }
    m_options->setFftThreads(value);
}

void OptionGaussForm::on_maxEmbeddingNodesEdit_editingFinished()
{
    if (m_options.isNull())
        return;

    bool ok = false;
    const quint64 value = maxEmbeddingNodesEdit->text().trimmed().toULongLong(&ok);
    if (!ok || !value || value > (std::numeric_limits<std::size_t>::max)())
    {
        showError(tr("Проверьте поле «%1».").arg(maxEmbeddingNodesEdit->accessibleName()));
        return;
    }
    m_options->setMaxEmbeddingNodes(value);
}

void OptionGaussForm::on_maxControlPointsEdit_editingFinished()
{
    if (m_options.isNull())
        return;

    bool ok = false;
    const quint64 value = maxControlPointsEdit->text().trimmed().toULongLong(&ok);
    if (!ok || !value || value > (std::numeric_limits<std::size_t>::max)())
    {
        showError(tr("Проверьте поле «%1».").arg(maxControlPointsEdit->accessibleName()));
        return;
    }
    m_options->setMaxControlPoints(value);
}
