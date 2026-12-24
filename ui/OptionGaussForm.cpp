#include <gaussian_surface/ui/OptionGaussForm.h>

#include <QSignalBlocker>
#include <QValidator>

#include <cmath>
#include <limits>

using namespace GeoOperations;
using namespace CalcSurface;

namespace {
constexpr double maxPercent = 1000;

class SeedValidator final : public QValidator
{
public:
    using QValidator::QValidator;

    State validate(QString &text, int &) const override
    {
        if (text.isEmpty())
            return Intermediate;
        if (text.size() > 20)
            return Invalid;
        for (const auto digit : text)
            if (digit < QLatin1Char('0') || digit > QLatin1Char('9'))
                return Invalid;

        bool ok = false;
        text.toULongLong(&ok);
        return ok ? Acceptable : Invalid;
    }
};
}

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

    seedSpinBox->setValidator(new SeedValidator(seedSpinBox));
    connect(seedSpinBox, &QLineEdit::textEdited, this, &OptionGaussForm::validateInput);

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

// При загрузке формы округление в поле не должно менять исходное значение.
template<class Editor, class Value>
void OptionGaussForm::setNumber(Editor *edit, Value value)
{
    const QSignalBlocker blocker(edit);
    const auto minimum = static_cast<Value>(edit->minimum());
    const auto maximum = static_cast<Value>(edit->maximum());
    if ((value < minimum || value > maximum) && m_range_error.isEmpty())
        m_range_error = tr("Поле «%1» допускает значения от %2 до %3. Получено %4.")
                            .arg(edit->accessibleName()).arg(minimum).arg(maximum).arg(value);
    edit->setValue(static_cast<decltype(edit->value())>(qBound(minimum, value, maximum)));
}

void OptionGaussForm::updateWidget()
{
    setEnabled(!m_options.isNull());
    if (m_options.isNull())
    {
        showError(tr("Подключите модель настроек."));
        return;
    }

    m_range_error.clear();
    algorithmCombo->setCurrentIndex(algorithmCombo->findData(static_cast<int>(m_options->getMethod())));
    variogrammSelectCombo->setCurrentIndex(variogrammSelectCombo->findData(static_cast<int>(m_options->getModelFunction())));
    grfsModelCombo->setCurrentIndex(grfsModelCombo->findData(static_cast<int>(m_options->getGrfsModel())));
    setNumber(radiusInfluenceEdit, m_options->getRadiusInfluence());
    setNumber(partialSillEdit, m_options->getPartialSill());
    setNumber(nuggetEdit, m_options->getNugget());

    minmaxCheckBox->setChecked(m_options->getMinMax());
    setNumber(minSpinBox, m_options->getMinMax_Min());
    setNumber(maxSpinBox, m_options->getMinMax_Max());

    seedCheckBox->setChecked(m_options->getSeedEnable());
    seedSpinBox->setText(QString::number(m_options->getSeed()));

    krigingCombo->setCurrentIndex(krigingCombo->findData(static_cast<int>(m_options->getKriging())));
    setNumber(residualMeanEdit, m_options->getResidualMean());
    setNumber(searchRadiusEdit, m_options->getSearchRadius());
    setNumber(maxNeighborsEdit, m_options->getMaxNeighbors());

    grfsKrigingCombo->setCurrentIndex(grfsKrigingCombo->findData(static_cast<int>(m_options->getGrfsKriging())));
    searchModeCombo->setCurrentIndex(searchModeCombo->findData(static_cast<int>(m_options->getSearchMode())));
    setNumber(grfsMaxNeighborsEdit, m_options->getGrfsMaxNeighbors());
    approximateSearchCheckBox->setChecked(m_options->getApproximateSearch());
    setNumber(simulationExtentFactorEdit, m_options->getSimulationExtentFactor());

    const bool local = m_options->getSearchMode() == OptionGaussData::SearchMode::LOCAL;
    grfsMaxNeighborsLabel->setEnabled(local);
    grfsMaxNeighborsEdit->setEnabled(local);
    approximateSearchCheckBox->setEnabled(local);

    meanCheckBox->setChecked(m_options->getMeanEnable());
    setNumber(meanEdit, m_options->getMean());
    setNumber(fftThreadsEdit, m_options->getFftThreads());
    setNumber(maxEmbeddingNodesEdit, m_options->getMaxEmbeddingNodes());
    setNumber(maxControlPointsEdit, m_options->getMaxControlPoints());

    setMethodEnabled(m_options->getMethod());
    updateDistribution();
    setMinMaxEnabled(m_options->getMinMax());
    setSeedEnabled(m_options->getSeedEnable());
    meanEdit->setEnabled(m_options->getMeanEnable());
    validateInput();
}

void OptionGaussForm::validateInput()
{
    if (m_options.isNull())
        return;

    if (m_options->getSeedEnable() && !seedSpinBox->hasAcceptableInput())
    {
        showError(tr("Зерно должно быть целым числом от 0 до 18446744073709551615."));
        return;
    }
    const QString error = m_options->validationError();
    showError(error.isEmpty() ? m_range_error : error);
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
    setNumber(normalMeanEdit, estimate && hasStatistics ? m_data_mean : m_options->getNormalMean());
    setNumber(standardDeviationEdit, estimate && hasStatistics ? m_data_deviation : m_options->getStandardDeviation());
    normalPanel->setVisible(normal && (!estimate || hasStatistics));

    boundsPanel->setVisible(!gaussian);
    estimateBoundsButton->setVisible(hasStatistics && m_has_bounds);
    minimumModeCombo->setCurrentIndex(minimumModeCombo->findData(static_cast<int>(m_options->getMinimumMode())));
    maximumModeCombo->setCurrentIndex(maximumModeCombo->findData(static_cast<int>(m_options->getMaximumMode())));
    setBoundEdit(distributionMinimumEdit, m_options->getMinimumMode(), m_options->getDistributionMinimum());
    setBoundEdit(distributionMaximumEdit, m_options->getMaximumMode(), m_options->getDistributionMaximum());
}

void OptionGaussForm::setBoundEdit(QDoubleSpinBox *edit, OptionGaussData::BoundMode mode, qreal value)
{
    const bool automatic = mode == OptionGaussData::BoundMode::AUTOMATIC;
    const bool relative = mode == OptionGaussData::BoundMode::RELATIVE;
    const QSignalBlocker blocker(edit);
    edit->setEnabled(!automatic);
    edit->setDecimals(relative ? 2 : minSpinBox->decimals());
    edit->setRange(relative ? 0 : minSpinBox->minimum(), relative ? maxPercent : minSpinBox->maximum());
    edit->setSuffix(relative ? tr(" %") : QString());
    edit->setSpecialValueText(automatic ? tr("—") : QString());
    setNumber(edit, automatic ? edit->minimum() : value);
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
        updateWidget();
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

void OptionGaussForm::on_radiusInfluenceEdit_valueChanged(double value)
{
    if (!m_options.isNull())
        m_options->setRadiusInfluence(value);
}

void OptionGaussForm::on_partialSillEdit_valueChanged(double value)
{
    if (!m_options.isNull())
        m_options->setPartialSill(value);
}

void OptionGaussForm::on_nuggetEdit_valueChanged(double value)
{
    if (!m_options.isNull())
        m_options->setNugget(value);
}

// MinMax settings

void OptionGaussForm::on_minmaxCheckBox_clicked(bool check)
{
    if (!m_options.isNull())
        m_options->setMinMax(check);
}

void OptionGaussForm::on_minSpinBox_valueChanged(double value)
{
    if (!m_options.isNull())
        m_options->setMinMax_Min(value);
}

void OptionGaussForm::on_maxSpinBox_valueChanged(double value)
{
    if (!m_options.isNull())
        m_options->setMinMax_Max(value);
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
    if (!m_options.isNull() && seedSpinBox->hasAcceptableInput())
        m_options->setSeed(seedSpinBox->text().toULongLong());
    else
        validateInput();
}

// SGS settings

void OptionGaussForm::on_krigingCombo_activated(int index)
{
    if (!m_options.isNull() && index >= 0)
        m_options->setKriging(static_cast<OptionGaussData::Kriging>(krigingCombo->itemData(index).toInt()));
}

void OptionGaussForm::on_residualMeanEdit_valueChanged(double value)
{
    if (!m_options.isNull())
        m_options->setResidualMean(value);
}

void OptionGaussForm::on_searchRadiusEdit_valueChanged(double value)
{
    if (!m_options.isNull())
        m_options->setSearchRadius(value);
}

void OptionGaussForm::on_maxNeighborsEdit_valueChanged(int value)
{
    if (!m_options.isNull())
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

void OptionGaussForm::on_grfsMaxNeighborsEdit_valueChanged(int value)
{
    if (!m_options.isNull())
        m_options->setGrfsMaxNeighbors(value);
}

void OptionGaussForm::on_approximateSearchCheckBox_clicked(bool check)
{
    if (!m_options.isNull())
        m_options->setApproximateSearch(check);
}

void OptionGaussForm::on_simulationExtentFactorEdit_valueChanged(double value)
{
    if (!m_options.isNull())
        m_options->setSimulationExtentFactor(value);
}

// Shared SGS and GRFS settings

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

void OptionGaussForm::on_normalMeanEdit_valueChanged(double value)
{
    if (!m_options.isNull())
        m_options->setNormalMean(value);
}

void OptionGaussForm::on_standardDeviationEdit_valueChanged(double value)
{
    if (!m_options.isNull())
        m_options->setStandardDeviation(value);
}

void OptionGaussForm::on_minimumModeCombo_activated(int index)
{
    if (m_options.isNull() || index < 0)
        return;

    const auto mode = static_cast<OptionGaussData::BoundMode>(minimumModeCombo->itemData(index).toInt());
    const auto value = m_options->getDistributionMinimum();
    if (mode == OptionGaussData::BoundMode::RELATIVE && (value < 0 || value > maxPercent))
        m_options->setDistributionMinimum(0);
    m_options->setMinimumMode(mode);
}

void OptionGaussForm::on_maximumModeCombo_activated(int index)
{
    if (m_options.isNull() || index < 0)
        return;

    const auto mode = static_cast<OptionGaussData::BoundMode>(maximumModeCombo->itemData(index).toInt());
    const auto value = m_options->getDistributionMaximum();
    if (mode == OptionGaussData::BoundMode::RELATIVE && (value < 0 || value > maxPercent))
        m_options->setDistributionMaximum(0);
    m_options->setMaximumMode(mode);
}

void OptionGaussForm::on_distributionMinimumEdit_valueChanged(double value)
{
    if (!m_options.isNull() && distributionMinimumEdit->isEnabled())
        m_options->setDistributionMinimum(value);
}

void OptionGaussForm::on_distributionMaximumEdit_valueChanged(double value)
{
    if (!m_options.isNull() && distributionMaximumEdit->isEnabled())
        m_options->setDistributionMaximum(value);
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

void OptionGaussForm::on_meanEdit_valueChanged(double value)
{
    if (!m_options.isNull())
        m_options->setMean(value);
}

void OptionGaussForm::on_fftThreadsEdit_valueChanged(int value)
{
    if (!m_options.isNull())
        m_options->setFftThreads(value);
}

void OptionGaussForm::on_maxEmbeddingNodesEdit_valueChanged(int value)
{
    if (!m_options.isNull())
        m_options->setMaxEmbeddingNodes(value);
}

void OptionGaussForm::on_maxControlPointsEdit_valueChanged(int value)
{
    if (!m_options.isNull())
        m_options->setMaxControlPoints(value);
}
