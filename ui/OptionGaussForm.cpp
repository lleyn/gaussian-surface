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

    meanCheckBox->setChecked(m_options->getMeanEnable());
    meanEdit->setValue(m_options->getMean());
    fftThreadsEdit->setText(QString::number(m_options->getFftThreads()));
    maxEmbeddingNodesEdit->setText(QString::number(m_options->getMaxEmbeddingNodes()));
    maxControlPointsEdit->setText(QString::number(m_options->getMaxControlPoints()));

    setMethodEnabled(m_options->getMethod());
    setMinMaxEnabled(m_options->getMinMax());
    setSeedEnabled(m_options->getSeedEnable());
    meanEdit->setEnabled(m_options->getMeanEnable());
    showError(m_options->validationError());
}

void OptionGaussForm::setMethodEnabled(OptionGaussData::Method method)
{
    const bool sgs = method == OptionGaussData::Method::SGS;
    pages->setCurrentWidget(sgs ? sgsBox : grfsBox);
    variogrammSelectCombo->setVisible(sgs);
    grfsModelCombo->setVisible(!sgs);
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
