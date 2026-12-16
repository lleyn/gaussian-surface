#include <gaussian_surface/ui/OptionGaussForm.h>
#include "ui_OptionGaussForm.h"

#include <QLocale>
#include <QRandomGenerator>
#include <QScopedValueRollback>
#include <QSettings>
#include <cmath>
#include <limits>
#include <type_traits>

namespace gaussian_surface::ui {
namespace {

// Stable keys independent of UI captions. Use the caller's QSettings group.
template<class Settings, class Field>
void visitSettings(Settings& s, Field field) {
    field("algorithm", s.algorithm);
    field("model", s.sgsKernel);
    field("grfs/model", s.grfsKernel);
    field("radius", s.majorRange);
    field("minor_radius", s.minorRange);
    field("azimuth", s.azimuth);
    field("nugget", s.nugget);
    field("partial_sill", s.partialSill);
    field("minmax", s.checkRange);
    field("min", s.minimum);
    field("max", s.maximum);
    field("seed_set", s.fixedSeed);
    field("seed", s.seed);
    field("sgs/kriging", s.kriging);
    field("sgs/residual_mean", s.residualMean);
    field("sgs/search_major", s.searchMajor);
    field("sgs/search_minor", s.searchMinor);
    field("sgs/search_azimuth", s.searchAzimuth);
    field("sgs/max_neighbors", s.maxNeighbors);
    field("grfs/use_mean", s.useMean);
    field("grfs/mean", s.mean);
    field("grfs/fft_threads", s.fftThreads);
    field("grfs/max_embedding_nodes", s.maxEmbeddingNodes);
    field("grfs/max_control_points", s.maxControlPoints);
}

std::uint64_t generationSeed(const SurfaceSimulationSettings& s, SurfaceAlgorithm expected) {
    if (s.algorithm != expected)
        throw std::invalid_argument("Surface algorithm does not match the selected form mode");
    const auto error = s.validationError();
    if (!error.isEmpty()) throw std::invalid_argument(error.toStdString());
    return s.fixedSeed ? s.seed : QRandomGenerator::global()->generate64();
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
    if (useMean && !std::isfinite(mean))
        return QStringLiteral("Задайте конечную среднюю отметку GRFS.");
    if (!fftThreads || !maxEmbeddingNodes || !maxControlPoints)
        return QStringLiteral("Число потоков и оба лимита GRFS должны быть положительными.");
    return {};
}

std::vector<double> SurfaceSimulationSettings::generateSgs(
    const sgs::SurfaceCellGrid& grid, const std::vector<double>& base,
    const std::vector<sgs::SurfacePoint>& points, const std::vector<int>& regions) const {
    sgs::Options options;
    options.seed = generationSeed(*this, SurfaceAlgorithm::SGS);
    options.kriging = kriging;
    options.mean = residualMean;
    options.search = {{searchMajor, searchMinor, 1}, searchAzimuth};
    options.max_neighbors = maxNeighbors;
    const sgs::Covariance covariance{nugget, {{sgsKernel, partialSill, {{majorRange, minorRange, 1}, azimuth}}}};
    auto result = sgs::simulate_surface_cells(grid, base, points, covariance, options, regions);
    checkElevations(*this, result);
    return result;
}

std::vector<double> SurfaceSimulationSettings::generateGrfs(
    const surface_grfs::Grid& grid, const std::vector<surface_grfs::Point>& points,
    std::vector<double> trend) const {
    const auto currentSeed = generationSeed(*this, SurfaceAlgorithm::GRFS);
    surface_grfs::Options options;
    if (useMean) options.mean = mean;
    options.fft_threads = fftThreads;
    options.max_embedding_nodes = maxEmbeddingNodes;
    options.max_control_points = maxControlPoints;
    const surface_grfs::Covariance covariance{nugget, {{grfsKernel, partialSill, majorRange, minorRange, azimuth}}};
    const surface_grfs::Simulator simulator(grid, covariance, points, std::move(trend), options);
    auto result = simulator.generate(currentSeed);
    checkElevations(*this, result);
    return result;
}

void OptionGaussData::setSettings(const SurfaceSimulationSettings& settings) {
    const auto error = settings.validationError();
    if (!error.isEmpty()) throw std::invalid_argument(error.toStdString());
    settings_ = settings;
    emit modelDataChanged(true);
}

void OptionGaussData::saveSettings(QSettings& storage) const {
    visitSettings(settings_, [&](const char* key, auto value) {
        using T = decltype(value);
        if constexpr (std::is_enum_v<T>)
            storage.setValue(key, static_cast<int>(value));
        else if constexpr (std::is_same_v<T, bool> || std::is_same_v<T, double>)
            storage.setValue(key, value);
        else
            storage.setValue(key, QString::number(static_cast<qulonglong>(value)));
    });
}

bool OptionGaussData::restoreSettings(QSettings& storage) {
    SurfaceSimulationSettings restored;
    bool ok = true;
    visitSettings(restored, [&](const char* key, auto& value) {
        if (!ok || !storage.contains(key)) return;
        const auto text = storage.value(key).toString();
        using T = std::decay_t<decltype(value)>;
        if constexpr (std::is_enum_v<T>) {
            value = static_cast<T>(text.toInt(&ok));
        } else if constexpr (std::is_same_v<T, bool>) {
            ok = text == "true" || text == "false" || text == "0" || text == "1";
            value = text == "true" || text == "1";
        } else if constexpr (std::is_same_v<T, double>) {
            value = text.toDouble(&ok);
            ok = ok && std::isfinite(value);
        } else {
            const auto number = text.toULongLong(&ok);
            ok = ok && number <= (std::numeric_limits<T>::max)();
            value = static_cast<T>(number);
        }
    });
    // A single saved radius describes an isotropic variogram.
    if (!storage.contains("minor_radius")) restored.minorRange = restored.majorRange;
    if (!ok || storage.status() != QSettings::NoError || !restored.validationError().isEmpty()) return false;
    setSettings(restored);
    return true;
}

namespace {
struct Load {
    template<class E> void operator()(QComboBox* box, E value) const {
        box->setCurrentIndex(box->findData(static_cast<int>(value)));
    }
    void operator()(QCheckBox* box, bool value) const { box->setChecked(value); }
    void operator()(QLineEdit* edit, double value) const {
        edit->setText(QString::number(value, 'g', QLocale::FloatingPointShortest));
    }
    template<class UInt> void operator()(QLineEdit* edit, UInt value) const {
        static_assert(std::is_unsigned_v<UInt>);
        edit->setText(QString::number(static_cast<qulonglong>(value)));
    }
};

struct Read {
    QWidget* invalid = nullptr;
    void fail(QWidget* widget) {
        if (!invalid && widget->isEnabled()) invalid = widget;
    }
    template<class E> void operator()(QComboBox* box, E& value) {
        if (box->currentIndex() < 0) fail(box);
        else value = static_cast<E>(box->currentData().toInt());
    }
    void operator()(QCheckBox* box, bool& value) const { value = box->isChecked(); }
    void operator()(QLineEdit* edit, double& value) {
        QString text = edit->text().trimmed();
        text.replace(QLatin1Char(','), QLatin1Char('.'));
        bool ok = false;
        const double parsed = text.toDouble(&ok);
        if (ok && std::isfinite(parsed)) value = parsed;
        else fail(edit);
    }
    template<class UInt> void operator()(QLineEdit* edit, UInt& value) {
        static_assert(std::is_unsigned_v<UInt>);
        const QString text = edit->text().trimmed();
        bool ok = false;
        const auto parsed = text.toULongLong(&ok);
        if (ok && !text.startsWith(QLatin1Char('-')) && parsed <= std::numeric_limits<UInt>::max())
            value = static_cast<UInt>(parsed);
        else fail(edit);
    }
};

template<class Field>
void visitControls(::Ui::OptionGaussForm& f, SurfaceSimulationSettings& s, Field& field) {
    field(f.algorithmCombo, s.algorithm);
    field(f.variogrammSelectCombo, s.sgsKernel);
    field(f.grfsModelCombo, s.grfsKernel);
    field(f.radiusInfluenceEdit, s.majorRange);
    field(f.minorRange, s.minorRange);
    field(f.azimuth, s.azimuth);
    field(f.partialSill, s.partialSill);
    field(f.nuggetEdit, s.nugget);
    field(f.seedCheckBox, s.fixedSeed);
    field(f.seedSpinBox, s.seed);
    field(f.minmaxCheckBox, s.checkRange);
    field(f.minSpinBox, s.minimum);
    field(f.maxSpinBox, s.maximum);
    field(f.kriging, s.kriging);
    field(f.residualMean, s.residualMean);
    field(f.searchMajor, s.searchMajor);
    field(f.searchMinor, s.searchMinor);
    field(f.searchAzimuth, s.searchAzimuth);
    field(f.maxNeighbors, s.maxNeighbors);
    field(f.useMean, s.useMean);
    field(f.mean, s.mean);
    field(f.fftThreads, s.fftThreads);
    field(f.maxEmbeddingNodes, s.maxEmbeddingNodes);
    field(f.maxControlPoints, s.maxControlPoints);
}

void refreshControls(::Ui::OptionGaussForm& f) {
    const bool sequential = f.algorithmCombo->currentData().toInt() == int(SurfaceAlgorithm::SGS);
    f.pages->setCurrentWidget(sequential ? f.sgsBox : f.grfsBox);
    f.sgsBox->setEnabled(sequential);
    f.grfsBox->setEnabled(!sequential);
    f.variogrammSelectCombo->setVisible(sequential);
    f.grfsModelCombo->setVisible(!sequential);
    f.mean->setEnabled(f.useMean->isChecked());
    f.seedSpinBox->setEnabled(f.seedCheckBox->isChecked());
    const bool bounds = f.minmaxCheckBox->isChecked();
    f.minLabel->setEnabled(bounds);
    f.maxLabel->setEnabled(bounds);
    f.minSpinBox->setEnabled(bounds);
    f.maxSpinBox->setEnabled(bounds);
    f.minmaxButton->setEnabled(bounds);
}
} // namespace

OptionGaussForm::OptionGaussForm(QWidget* parent)
    : QWidget(parent), ui_(std::make_unique<::Ui::OptionGaussForm>()) {
    ui_->setupUi(this);
    auto& f = *ui_;
    f.algorithmCombo->addItem(tr("SGS — последовательное гауссово моделирование"), int(SurfaceAlgorithm::SGS));
    f.algorithmCombo->addItem(tr("GRFS — моделирование гауссова поля через FFT"), int(SurfaceAlgorithm::GRFS));
    f.kriging->addItem(tr("Простой"), int(sgs::Kriging::simple));
    f.kriging->addItem(tr("Обыкновенный"), int(sgs::Kriging::ordinary));
    f.variogrammSelectCombo->addItem(tr("Сферическая"), int(sgs::Kernel::spherical));
    f.variogrammSelectCombo->addItem(tr("Экспоненциальная"), int(sgs::Kernel::exponential));
    f.variogrammSelectCombo->addItem(tr("Гауссова"), int(sgs::Kernel::gaussian));
    f.grfsModelCombo->addItem(tr("Сферическая"), int(surface_grfs::Kernel::spherical));
    f.grfsModelCombo->addItem(tr("Экспоненциальная"), int(surface_grfs::Kernel::exponential));
    f.grfsModelCombo->addItem(tr("Гауссова"), int(surface_grfs::Kernel::gaussian));
    f.grfsModelCombo->addItem(tr("Матерна 3/2"), int(surface_grfs::Kernel::matern32));
    for (auto* combo : {f.kriging, f.variogrammSelectCombo, f.grfsModelCombo}) {
        combo->setSizeAdjustPolicy(QComboBox::AdjustToContents);
        combo->setMinimumWidth(combo->sizeHint().width());
    }
    f.minmaxButton->hide();
    connect(f.minmaxButton, &QPushButton::clicked, this, [this] {
        {
            QScopedValueRollback<bool> guard(updating_, true);
            Load{}(ui_->minSpinBox, dataMin_);
            Load{}(ui_->maxSpinBox, dataMax_);
        }
        readControls();
    });
    for (auto* box : findChildren<QComboBox*>())
        connect(box, QOverload<int>::of(&QComboBox::currentIndexChanged), this, &OptionGaussForm::readControls);
    for (auto* edit : findChildren<QLineEdit*>())
        connect(edit, &QLineEdit::textChanged, this, &OptionGaussForm::readControls);
    for (auto* box : findChildren<QCheckBox*>())
        connect(box, &QCheckBox::toggled, this, &OptionGaussForm::readControls);
    setModel(new OptionGaussData(this));
}

OptionGaussForm::~OptionGaussForm() {
    // The default child model is destroyed after the UI member.
    if (model_) disconnect(model_, nullptr, this, nullptr);
}

void OptionGaussForm::setDataRange(double minimum, double maximum) {
    dataMin_ = minimum;
    dataMax_ = maximum;
    ui_->minmaxButton->setVisible(std::isfinite(minimum) && std::isfinite(maximum) && minimum <= maximum);
}

QSharedPointer<OptionGaussData> OptionGaussForm::createOption(bool install) {
    auto options = QSharedPointer<OptionGaussData>::create();
    if (install) setModel(options.data());
    return options;
}

void OptionGaussForm::setModel(OptionGaussData* model) {
    if (model_) disconnect(model_, nullptr, this, nullptr);
    model_ = model;
    if (model) {
        connect(model, &OptionGaussData::modelDataChanged, this, &OptionGaussForm::updateWidget);
        connect(model, &QObject::destroyed, this, [this] {
            model_.clear();
            updateWidget();
        });
    }
    updateWidget();
}

void OptionGaussForm::updateWidget() {
    if (updating_) return;
    setEnabled(model_ != nullptr);
    if (!model_) {
        showError(tr("Подключите модель настроек."));
        return;
    }
    {
        QScopedValueRollback<bool> guard(updating_, true);
        auto settings = model_->settings();
        Load load;
        visitControls(*ui_, settings, load);
        refreshControls(*ui_);
    }
    showError({});
}

void OptionGaussForm::showError(const QString& message) {
    ui_->errorLabel->setText(message);
    ui_->errorLabel->setVisible(!message.isEmpty());
    if (valid_ != message.isEmpty()) {
        valid_ = message.isEmpty();
        emit validityChanged(valid_);
    }
}

void OptionGaussForm::readControls() {
    if (updating_ || !model_) return;
    refreshControls(*ui_);
    auto candidate = model_->settings();
    Read read;
    auto readActive = [&](auto* widget, auto& value) {
        if (widget->isEnabledTo(this) && !widget->isHidden()) read(widget, value);
    };
    visitControls(*ui_, candidate, readActive);
    if (read.invalid) {
        showError(tr("Проверьте поле «%1».").arg(read.invalid->accessibleName()));
        return;
    }
    const auto error = candidate.validationError();
    if (error.isEmpty()) {
        QScopedValueRollback<bool> guard(updating_, true);
        model_->setSettings(candidate);
    }
    showError(error);
}

} // namespace gaussian_surface::ui
