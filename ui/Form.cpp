#include <gaussian_surface/ui/Form.h>
#include "FormValidation.h"
#include "ui_Form.h"

#include <QLocale>
#include <QPushButton>
#include <QScopedValueRollback>
#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <type_traits>

namespace gaussian_surface::ui {
namespace {

// Keep enum values independent of their translated captions.
template<class E>
void setChoices(QComboBox* box, std::initializer_list<E> values) {
    Q_ASSERT(box->count() == static_cast<int>(values.size()));
    int index = 0;
    for (E value : values) box->setItemData(index++, static_cast<int>(value));
}

void initializeChoices(::Ui::GaussianSurfaceSettingsForm& f) {
    setChoices(f.apiMode, {SimulatorApi::Configured, SimulatorApi::Legacy});
    setChoices(f.method, {SimulationMethod::SequentialGaussian, SimulationMethod::Spectral});
    setChoices(f.inputMode, {InputMode::PointsOnly, InputMode::BaseResiduals});
    setChoices(f.kriging, {KrigingType::Simple, KrigingType::Ordinary});
    setChoices(f.searchMode, {SearchMode::Combined, SearchMode::Separate});
    setChoices(f.distributionType, {DistributionType::Empirical, DistributionType::Normal});
    for (auto* box : {f.variogramType, f.legacyType}) {
        setChoices(box, {VariogramType::Spherical, VariogramType::Exponential,
                         VariogramType::Gaussian, VariogramType::Matern32});
    }
}

// One mapping for both setSettings() and accept().
template<class Visitor>
void visitFields(::Ui::GaussianSurfaceSettingsForm& f, FormSettings& s, Visitor& field) {
    auto& simulation = s.simulation;
    auto& distribution = simulation.distribution;
    auto& search = simulation.search;
    field(f.apiMode, s.api);
    field(f.seed, simulation.seed);
    field(f.method, simulation.method);
    field(f.inputMode, simulation.input);
    field(f.kriging, simulation.kriging);
    field(f.distributionType, distribution.type);
    field(f.estimateNormal, distribution.estimateNormal);
    field(f.mean, distribution.mean);
    field(f.standardDeviation, distribution.standardDeviation);
    field(f.useMinimum, f.minimum, distribution.minimum);
    field(f.useMaximum, f.maximum, distribution.maximum);

    field(f.variogramType, s.variogram.type);
    field(f.totalSill, s.variogram.totalSill);
    field(f.nugget, s.variogram.nugget);
    field(f.majorRange, s.variogram.majorRange);
    field(f.minorRange, s.variogram.minorRange);
    field(f.azimuth, s.variogram.azimuthDegrees);

    field(f.searchMode, search.mode);
    field(f.radiusMultiplier, search.radiusMultiplier);
    field(f.minData, search.minData);
    field(f.maxData, search.maxData);
    field(f.maxSimulated, search.maxSimulated);
    field(f.maxCombined, search.maxCombined);
    field(f.multigrid, search.multigrid);
    field(f.refinements, search.refinements);

    field(f.legacyType, s.legacy.variogram);
    field(f.legacyDeviation, s.legacy.standardDeviation);
    field(f.legacyNugget, s.legacy.nugget);
    field(f.legacyRange, s.legacy.range);
    field(f.legacyRatio, s.legacy.anisotropyRatio);
    field(f.legacyAzimuth, s.legacy.azimuthDegrees);

    field(f.maxControlPoints, s.limits.maxControlPoints);
    field(f.maxGridNodes, s.limits.maxGridNodes);
    field(f.maxEmbeddingNodes, s.limits.maxEmbeddingNodes);
}

struct Load {
    template<class E> void operator()(QComboBox* box, E value) const {
        box->setCurrentIndex(box->findData(static_cast<int>(value)));
    }
    void operator()(QCheckBox* box, bool value) const { box->setChecked(value); }
    void operator()(QSpinBox* box, unsigned value) const {
        box->setValue(static_cast<int>(std::min<unsigned>(value, box->maximum())));
    }
    void operator()(QLineEdit* edit, double value) const {
        edit->setText(QString::number(value, 'g', QLocale::FloatingPointShortest));
    }
    template<class UInt> void operator()(QLineEdit* edit, UInt value) const {
        static_assert(std::is_unsigned_v<UInt>);
        edit->setText(QString::number(static_cast<qulonglong>(value)));
    }
    void operator()(QCheckBox* use, QLineEdit* edit, const std::optional<double>& value) const {
        use->setChecked(value.has_value());
        if (value) (*this)(edit, *value);
        else edit->clear();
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
    void operator()(QSpinBox* box, unsigned& value) const { value = static_cast<unsigned>(box->value()); }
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
    void operator()(QCheckBox* use, QLineEdit* edit, std::optional<double>& value) {
        if (!use->isChecked()) { value.reset(); return; }
        double parsed = value.value_or(0.0);
        (*this)(edit, parsed);
        value = parsed;
    }
};

template<class E> bool selected(const QComboBox* box, E value) {
    return box->currentIndex() >= 0 && box->currentData().toInt() == static_cast<int>(value);
}

} // namespace

Form::Form(QWidget* parent) : Form(FormSettings{}, parent) {}

Form::Form(const FormSettings& settings, QWidget* parent)
    : QDialog(parent), ui_(std::make_unique<::Ui::GaussianSurfaceSettingsForm>()) {
    ui_->setupUi(this);
    auto& f = *ui_;
    initializeChoices(f);
    f.buttonBox->button(QDialogButtonBox::Cancel)->setText(tr("Отмена"));
    for (QComboBox* box : {f.apiMode, f.searchMode, f.distributionType})
        connect(box, QOverload<int>::of(&QComboBox::currentIndexChanged), this, &Form::refreshControls);
    connect(f.method, QOverload<int>::of(&QComboBox::currentIndexChanged), this, [this] {
        if (loading_) return;
        if (selected(ui_->method, SimulationMethod::Spectral)) {
            sgsKriging_ = static_cast<KrigingType>(ui_->kriging->currentData().toInt());
            Load{}(ui_->kriging, KrigingType::Simple);
        } else {
            Load{}(ui_->kriging, sgsKriging_);
        }
        refreshControls();
    });
    for (QCheckBox* box : {f.estimateNormal, f.useMinimum, f.useMaximum, f.multigrid})
        connect(box, &QCheckBox::toggled, this, &Form::refreshControls);
    connect(f.buttonBox, &QDialogButtonBox::accepted, this, &Form::accept);
    connect(f.buttonBox, &QDialogButtonBox::rejected, this, &Form::reject);
    setSettings(settings);
}

Form::~Form() = default;

void Form::setSettings(const FormSettings& settings) {
    settings_ = settings;
    loadControls();
}

void Form::loadControls() {
    {
        QScopedValueRollback<bool> loading(loading_, true);
        Load load;
        visitFields(*ui_, settings_, load);
        sgsKriging_ = settings_.simulation.kriging;
    }
    refreshControls();
    ui_->errorLabel->clear();
    ui_->errorLabel->hide();
}

void Form::refreshControls() {
    if (loading_) return;
    auto& f = *ui_;
    const bool configured = selected(f.apiMode, SimulatorApi::Configured);
    const bool sequential = selected(f.method, SimulationMethod::SequentialGaussian);
    const bool normal = selected(f.distributionType, DistributionType::Normal);
    const bool combined = selected(f.searchMode, SearchMode::Combined);
    auto page = [&](QWidget* tab, bool enabled) {
        const int index = f.tabs->indexOf(tab);
        f.tabs->setTabEnabled(index, enabled);
#if QT_VERSION >= QT_VERSION_CHECK(5, 15, 0)
        f.tabs->setTabVisible(index, enabled);
#endif
    };
    auto* previous = f.tabs->currentWidget();
    page(f.modelTab, configured);
    page(f.distributionTab, configured);
    page(f.variogramTab, configured);
    page(f.searchTab, configured && sequential);
    page(f.legacyTab, !configured);
    if (previous && !previous->isEnabled())
        f.tabs->setCurrentWidget(configured ? f.modelTab : f.legacyTab);
    f.kriging->setEnabled(sequential);
    f.estimateNormal->setEnabled(normal);
    f.mean->setEnabled(normal && !f.estimateNormal->isChecked());
    f.standardDeviation->setEnabled(normal && !f.estimateNormal->isChecked());
    f.minimum->setEnabled(f.useMinimum->isChecked());
    f.maximum->setEnabled(f.useMaximum->isChecked());
    for (auto* edit : {f.minData, f.maxData, f.maxSimulated}) edit->setEnabled(!combined);
    f.maxCombined->setEnabled(combined);
    f.refinements->setEnabled(f.multigrid->isChecked());
    f.maxEmbeddingNodes->setEnabled(!configured || !sequential);
    f.maxGridNodes->setEnabled(configured);
}

void Form::accept() {
    FormSettings candidate = settings_;
    Read read;
    visitFields(*ui_, candidate, read);
    // Spectral validates the stored radius even though it does not use a search.
    // Discard an unfinished SGS radius edit when saving the spectral model.
    if (candidate.api == SimulatorApi::Configured && candidate.simulation.method == SimulationMethod::Spectral) {
        candidate.simulation.kriging = KrigingType::Simple;
        auto& radius = candidate.simulation.search.radiusMultiplier;
        const auto validRadius = [](double r) { return r > 0 && std::isfinite(r * r); };
        if (!validRadius(radius)) {
            const double previous = settings_.simulation.search.radiusMultiplier;
            radius = validRadius(previous) ? previous : SearchSettings{}.radiusMultiplier;
        }
    }
    QString error;
    if (read.invalid) {
        auto* field = read.invalid;
        for (int i = 0; i < ui_->tabs->count(); ++i)
            if (ui_->tabs->widget(i)->isAncestorOf(field)) ui_->tabs->setCurrentIndex(i);
        field->setFocus();
        const auto* label = findChild<QLabel*>(field->objectName() + QStringLiteral("Label"));
        QString caption = label ? label->text() : field->objectName();
        if (field == ui_->minimum) caption = ui_->useMinimum->text();
        if (field == ui_->maximum) caption = ui_->useMaximum->text();
        error = tr("Проверьте значение поля «%1».").arg(caption);
    } else {
        error = validationError(candidate);
    }
    if (!error.isEmpty()) {
        ui_->errorLabel->setText(error);
        ui_->errorLabel->show();
        return;
    }
    setSettings(candidate);
    QDialog::accept();
}

void Form::reject() {
    loadControls();
    QDialog::reject();
}

} // namespace gaussian_surface::ui
