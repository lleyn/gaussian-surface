#include <gaussian_surface/ui/Form.h>
#include <gaussian_surface/ui/OptionGaussForm.h>
#include <gaussian_surface/simulator.h>
#include "calcsurface/CalcSurface_MainForm.h"

#include <QApplication>
#include <QCheckBox>
#include <QComboBox>
#include <QDialogButtonBox>
#include <QDoubleSpinBox>
#include <QLabel>
#include <QLineEdit>
#include <QProgressBar>
#include <QPushButton>
#include <QSettings>
#include <QSpinBox>
#include <QTabWidget>
#include <QTemporaryDir>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>

namespace {
using namespace gaussian_surface;
using gaussian_surface::ui::Form;

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

template<class Widget>
Widget* control(QWidget& form, const char* name) {
    auto* widget = form.findChild<Widget*>(QString::fromLatin1(name));
    if (!widget) throw std::runtime_error(std::string("Missing form control: ") + name);
    return widget;
}

void click(Form& form, QDialogButtonBox::StandardButton action) {
    auto* button = control<QDialogButtonBox>(form, "buttonBox")->button(action);
    check(button != nullptr, "Missing dialog action");
    button->click();
}

bool same(const FormSettings& lhs, const FormSettings& rhs) {
    auto fields = [](const FormSettings& p) {
        const auto& v = p.variogram;
        const auto& d = p.simulation.distribution;
        const auto& s = p.simulation.search;
        const auto& c = p.legacy;
        return std::tie(p.api, v.type, v.totalSill, v.nugget, v.majorRange, v.minorRange,
                        v.azimuthDegrees, p.simulation.method, p.simulation.input,
                        p.simulation.kriging, p.simulation.seed, d.type, d.estimateNormal,
                        d.mean, d.standardDeviation, d.minimum, d.maximum, s.mode,
                        s.radiusMultiplier, s.minData, s.maxData, s.maxSimulated, s.maxCombined,
                        s.multigrid, s.refinements, c.variogram, c.standardDeviation, c.nugget,
                        c.range, c.anisotropyRatio, c.azimuthDegrees, p.limits.maxEmbeddingNodes,
                        p.limits.maxControlPoints, p.limits.maxGridNodes);
    };
    return fields(lhs) == fields(rhs);
}

FormSettings populatedSettings() {
    FormSettings p;
    p.variogram = {VariogramType::Matern32, std::nextafter(1.0, 2.0), 1.234567890123456e-11,
                   12345.678901234567, 987.6543210987654, -26.874920175};
    p.simulation.input = InputMode::BaseResiduals;
    p.simulation.distribution = {DistributionType::Normal, false, 1.2345678901234567,
                                 2.749381, -11.98765432123456, 45.12345678901234};
    p.simulation.kriging = KrigingType::Ordinary;
    p.simulation.search = {SearchMode::Separate, 2.375, 0, 40, 13, 9, true, 5};
    p.simulation.seed = std::numeric_limits<std::uint64_t>::max();
    p.legacy = {VariogramType::Exponential, 2.345678901234567, 1e-14, 1.5, 0.854612, 26.875};
    p.limits = {std::numeric_limits<std::size_t>::max(), 4141, 150001};
    return p;
}

void roundTrip() {
    for (auto api : {SimulatorApi::Configured, SimulatorApi::Legacy}) {
        auto p = populatedSettings();
        p.api = api;
        Form form(p);
        check(same(form.settings(), p), "Constructor failed to retain settings");
        click(form, QDialogButtonBox::Ok);
        check(form.result() == QDialog::Accepted, "Valid input was rejected");
        check(same(form.settings(), p), "Settings changed on a lossless dialog round trip");
    }

    Form form;
    const auto p = populatedSettings();
    form.setSettings(p);
    control<QLineEdit>(form, "azimuth")->setText(QStringLiteral("-12.625"));
    control<QLineEdit>(form, "seed")->setText(QStringLiteral("18446744073709551614"));
    control<QCheckBox>(form, "useMinimum")->setChecked(false);
    control<QSpinBox>(form, "refinements")->setValue(8);
    check(same(form.settings(), p), "Draft edits leaked into the stored settings");
    click(form, QDialogButtonBox::Ok);
    auto expected = p;
    expected.variogram.azimuthDegrees = -12.625;
    expected.simulation.seed -= 1;
    expected.simulation.distribution.minimum.reset();
    expected.simulation.search.refinements = 8;
    check(form.result() == QDialog::Accepted && same(form.settings(), expected),
          "Edited parameters or an absent optional bound were lost");
}

void cancelAndValidate() {
    Form form;
    const auto original = populatedSettings();
    form.setSettings(original);
    form.show();
    control<QLineEdit>(form, "totalSill")->setText(QStringLiteral("7"));
    click(form, QDialogButtonBox::Cancel);
    check(form.result() == QDialog::Rejected && same(form.settings(), original),
          "Cancel committed pending edits");

    form.show();
    click(form, QDialogButtonBox::Ok);
    check(form.result() == QDialog::Accepted && same(form.settings(), original),
          "Reopening after Cancel reused a rejected draft");

    auto rejects = [&](const char* name, const QString& text) {
        Form candidate(original);
        candidate.show();
        control<QLineEdit>(candidate, name)->setText(text);
        click(candidate, QDialogButtonBox::Ok);
        check(candidate.isVisible() && candidate.result() != QDialog::Accepted,
              "Invalid input closed the dialog");
        check(same(candidate.settings(), original), "Invalid input modified stored parameters");
        check(!control<QLabel>(candidate, "errorLabel")->text().isEmpty(),
              "Failed validation did not identify a problem");
    };
    rejects("minorRange", QStringLiteral("999999"));
    rejects("seed", QStringLiteral("18446744073709551616"));
    rejects("mean", QStringLiteral("NaN"));
    rejects("minimum", QStringLiteral("1000"));
    rejects("maxData", QStringLiteral("250")); // 250 data + 13 prior nodes exceeds 256.
}

void modes() {
    Form form(populatedSettings());
    auto* search = control<QComboBox>(form, "searchMode");
    check(control<QLineEdit>(form, "minData")->isEnabled()
              && !control<QLineEdit>(form, "maxCombined")->isEnabled(), "Separate search controls");
    search->setCurrentIndex(0); // Combined
    check(!control<QLineEdit>(form, "minData")->isEnabled()
              && control<QLineEdit>(form, "maxCombined")->isEnabled(), "Combined search controls");
    control<QCheckBox>(form, "multigrid")->setChecked(false);
    check(!control<QSpinBox>(form, "refinements")->isEnabled(), "Inactive refinements");
    control<QCheckBox>(form, "estimateNormal")->setChecked(true);
    check(!control<QLineEdit>(form, "mean")->isEnabled(), "Estimated distribution disables manual mean");
    control<QLineEdit>(form, "radiusMultiplier")->setText(QStringLiteral("-1"));
    control<QComboBox>(form, "method")->setCurrentIndex(1); // Spectral
    check(!search->isEnabled(), "Spectral disables neighborhood controls");
    click(form, QDialogButtonBox::Ok);
    check(form.result() == QDialog::Accepted
              && form.settings().simulation.method == SimulationMethod::Spectral
              && form.settings().simulation.kriging == KrigingType::Simple, "Valid spectral kriging");
    check(form.settings().simulation.search.radiusMultiplier == populatedSettings().simulation.search.radiusMultiplier,
          "An unfinished SGS search edit must not block spectral simulation");
}

void simulateFromDialog() {
    Surface grid;
    grid.nx = grid.ny = 3;
    grid.maxx = grid.maxy = 2;
    grid.grid.assign(9, 0);
    const std::vector<Point> points{{0, 0, 2690, 1}, {2, 2, 2710, 1}};
    for (auto api : {SimulatorApi::Configured, SimulatorApi::Legacy}) {
        Form form;
        auto input = FormSettings{};
        input.api = api;
        form.setSettings(input);
        click(form, QDialogButtonBox::Ok);
        check(form.result() == QDialog::Accepted, "Default configuration was rejected");
        const auto& p = form.settings();
        const Simulator simulator = p.api == SimulatorApi::Configured
            ? Simulator(grid, points, p.variogram, p.simulation, p.limits)
            : Simulator(grid, points, p.legacy, p.limits);
        const auto output = simulator.generate(p.simulation.seed);
        check(output.grid.size() == 9 && std::abs(output.grid.front() - 2690) < 1e-6
                  && std::abs(output.grid.back() - 2710) < 1e-6, "Simulator failed on dialog output");
    }
}

void stochasticEditors() {
    ui::OptionGaussForm form;
    auto* data = form.model();
    for (auto* widget : form.findChildren<QWidget*>())
        check(widget->toolTip().isEmpty() && !widget->objectName().endsWith("Hint"), "Unexpected hint");

    const auto count = [&](const char* name, int maximum) {
        auto* box = control<QSpinBox>(form, name);
        check(box->minimum() == 1 && box->maximum() == maximum && !box->keyboardTracking(),
              "Incorrect integer range");
        return box;
    };
    count("maxNeighborsEdit", 256);
    count("grfsMaxNeighborsEdit", 256);
    count("fftThreadsEdit", 256)->setValue(4);
    count("maxEmbeddingNodesEdit", 1 << 30)->setValue(1 << 28);
    count("maxControlPointsEdit", 1000000)->setValue(5000);
    check(data->settings().fftThreads == 4 && data->settings().maxEmbeddingNodes == (1 << 28) &&
          data->settings().maxControlPoints == 5000, "GRFS limits did not reach settings");

    for (const char* name : {"radiusInfluenceEdit", "searchRadiusEdit"}) {
        auto* radius = control<QDoubleSpinBox>(form, name);
        radius->setValue(0);
        check(radius->value() == .001 && radius->maximum() == 10000000 && form.isValid(),
              "Invalid radius accepted");
    }
    for (const char* name : {"nuggetEdit", "partialSillEdit", "standardDeviationEdit"})
        check(control<QDoubleSpinBox>(form, name)->minimum() == 0, "Expected a non-negative parameter");
    auto* factor = control<QDoubleSpinBox>(form, "simulationExtentFactorEdit");
    check(factor->minimum() == 0 && factor->maximum() == 16 && factor->singleStep() == .25, "FFT factor");
    data->setNormalMean(-1.23456789);
    control<QDoubleSpinBox>(form, "normalMeanEdit")->editingFinished();
    check(data->getNormalMean() == -1.23456789, "Displaying a rounded mean changed the model");

    data->setSeedEnable(true);
    auto* seed = control<QLineEdit>(form, "seedSpinBox");
    const auto saved = data->getSeed();
    seed->selectAll();
    seed->insert("18446744073709551616");
    check(seed->text() == QString::number(saved), "Seed overflow changed the input");
    seed->selectAll();
    seed->backspace();
    check(!form.isValid(), "Empty seed did not block the form");
    seed->insert("7");
    check(form.isValid(), "Correcting the seed did not clear the error");
    for (auto text : {"", "-1", "1.5", "1e2", "18446744073709551616", "100000000000000000000"}) {
        seed->setText(text);
        seed->editingFinished();
        check(!seed->hasAcceptableInput() && !form.isValid() && data->getSeed() == saved,
              "Invalid seed accepted");
    }
    seed->setText("0");
    seed->editingFinished();
    check(form.isValid() && data->getSeed() == 0, "Zero seed rejected");
}

void stochasticForm() {
    ui::OptionGaussForm form;
    form.show();
    auto select = [](QComboBox* box, int value) {
        const int index = box->findData(value);
        check(index >= 0, "Missing combo box item");
        box->setCurrentIndex(index);
        box->activated(index);
    };
    auto edit = [&](const char* name, double value) {
        auto* box = control<QDoubleSpinBox>(form, name);
        box->setValue(value);
        box->editingFinished();
    };
    auto* tabs = control<QTabWidget>(form, "settingsTabs");
    auto* variogram = control<QWidget>(form, "variogramTab");
    auto* settingsTab = control<QWidget>(form, "settingsTab");
    auto* advanced = control<QWidget>(form, "advancedTab");
    auto* resources = control<QWidget>(form, "resourcesBox");
    auto* algorithm = control<QComboBox>(form, "algorithmCombo");
    auto* sgsModel = control<QComboBox>(form, "variogrammSelectCombo");
    auto* grfsModel = control<QComboBox>(form, "grfsModelCombo");
    auto* seed = control<QLineEdit>(form, "seedSpinBox");
    auto* neighbors = control<QSpinBox>(form, "maxNeighborsEdit");
    check(tabs->count() == 3 && tabs->currentWidget() == variogram &&
          tabs->widget(1) == settingsTab && tabs->widget(2) == advanced &&
          tabs->tabText(2) == QStringLiteral("Продвинутые настройки"), "Unexpected simulation tabs");
    check(form.isValid() && algorithm->isVisible() && sgsModel->isVisible() && sgsModel->count() == 3 &&
          !grfsModel->isVisible() && !seed->isVisible() && !neighbors->isVisible(), "Wrong initial SGS controls");
    tabs->setCurrentWidget(settingsTab);
    check(algorithm->isVisible() && seed->isVisible() && !seed->isEnabled() &&
          !sgsModel->isVisible() && !neighbors->isVisible(), "Unexpected common settings");
    control<QCheckBox>(form, "seedCheckBox")->click();
    seed->setText("18446744073709551615");
    seed->editingFinished();
    tabs->setCurrentWidget(variogram);
    select(sgsModel, int(GeoOperations::CalcSurface::ModelFunction::EXPONENTIAL));
    edit("radiusInfluenceEdit", 30);
    edit("nuggetEdit", 0.25);
    edit("partialSillEdit", 3.75);
    tabs->setCurrentWidget(advanced);
    check(algorithm->isVisible() && neighbors->isVisible() && !resources->isVisible() &&
          control<QWidget>(form, "krigingCombo")->isVisible() &&
          control<QWidget>(form, "searchRadiusEdit")->isVisible() &&
          !seed->isVisible() && !sgsModel->isVisible(), "Wrong advanced SGS controls");
    edit("searchRadiusEdit", 40);
    neighbors->setValue(3);
    select(control<QComboBox>(form, "krigingCombo"), 1);
    check(form.isValid(), "Valid SGS settings rejected");

    const sgs::SurfaceCellGrid grid{4, 3, 0, 40, 0, 30};
    const std::vector<double> base(12, 100);
    const std::vector<sgs::SurfacePoint> points{{2, 3, 110, 1}, {6, 8, 102, 3}};
    const sgs::Covariance covariance{0.25, {{sgs::Kernel::exponential, 3.75, {{30, 30, 1}}}}};
    sgs::Options options;
    options.seed = std::numeric_limits<std::uint64_t>::max();
    options.search = {{40, 40, 1}};
    options.max_neighbors = 3;
    options.kriging = sgs::Kriging::ordinary;
    const auto& settings = form.model()->settings();
    check(settings.generateSgs(grid, base, points) ==
          sgs::simulate_surface_cells(grid, base, points, covariance, options),
          "SGS did not receive the selected parameters");
    neighbors->setValue(0);
    check(neighbors->value() == 1 && settings.maxNeighbors == 1, "SGS allowed zero neighbors");
    neighbors->setValue(3);
    form.model()->setMaxNeighbors(std::numeric_limits<quint64>::max());
    check(!form.isValid() && neighbors->value() == neighbors->maximum() &&
          form.model()->getMaxNeighbors() == std::numeric_limits<quint64>::max(),
          "Oversized external count was silently truncated");
    tabs->setCurrentWidget(settingsTab);
    check(!form.isValid() && control<QLabel>(form, "errorLabel")->isVisible(),
          "Changing tabs hid an invalid input");
    tabs->setCurrentWidget(advanced);
    neighbors->setValue(3);
    check(form.isValid() && settings.maxNeighbors == 3, "Correcting count did not clear the error");
    select(algorithm, 1);
    check(tabs->currentWidget() == advanced && resources->isVisible() && !neighbors->isVisible() &&
          control<QWidget>(form, "fftThreadsEdit")->isVisible() &&
          control<QWidget>(form, "grfsKrigingCombo")->isVisible() &&
          control<QWidget>(form, "simulationExtentFactorEdit")->isVisible(),
          "Switching methods lost the advanced GRFS page");
    tabs->setCurrentWidget(variogram);
    check(form.isValid() && grfsModel->isVisible() && !neighbors->isVisible() &&
          !sgsModel->isVisible() && !resources->isVisible(), "Inactive SGS controls blocked GRFS");
    select(grfsModel, int(ui::OptionGaussData::GrfsModel::MATERN32));
    tabs->setCurrentWidget(advanced);
    control<QCheckBox>(form, "meanCheckBox")->click();
    edit("meanEdit", 102);
    const surface_grfs::Grid nodes{4, 3, 0, 0, 10, 10};
    const std::vector<surface_grfs::Point> picks{{5, 5, 105}};
    const surface_grfs::Covariance grfsCov{0.25, {{surface_grfs::Kernel::matern32, 3.75, 30, 30, 0}}};
    surface_grfs::Options grfsOptions;
    grfsOptions.mean = 102;
    const surface_grfs::Simulator simulator(nodes, grfsCov, picks, {}, grfsOptions);
    check(settings.generateGrfs(nodes, picks) == simulator.generate(options.seed),
          "GRFS did not receive the selected parameters");

    auto* grfsKriging = control<QComboBox>(form, "grfsKrigingCombo");
    auto* search = control<QComboBox>(form, "searchModeCombo");
    auto* grfsNeighbors = control<QSpinBox>(form, "grfsMaxNeighborsEdit");
    auto* approx = control<QCheckBox>(form, "approximateSearchCheckBox");
    auto* extent = control<QDoubleSpinBox>(form, "simulationExtentFactorEdit");
    check(grfsKriging->currentData().toInt() == 0 && search->currentData().toInt() == 0 &&
          grfsNeighbors->value() == 12 && !grfsNeighbors->isEnabled() &&
          !approx->isEnabled() && extent->value() == 1, "Invalid GRFS defaults");
    select(grfsKriging, 1);
    select(search, 1);
    check(grfsNeighbors->isEnabled() && approx->isEnabled(), "Local search options disabled");
    grfsNeighbors->setValue(0);
    check(grfsNeighbors->value() == 1 && settings.grfsMaxNeighbors == 1, "GRFS allowed zero neighbors");
    approx->click();
    edit("simulationExtentFactorEdit", 0);
    grfsOptions.kriging = surface_grfs::Kriging::ordinary;
    grfsOptions.search_mode = surface_grfs::SearchMode::local;
    grfsOptions.max_neighbors = 1;
    grfsOptions.approximate_search = true;
    grfsOptions.simulation_extent_factor = 0;
    const std::vector<surface_grfs::Point> localPicks{{5,5,105},{30,20,99},{0,20,100}};
    check(form.isValid() && settings.approximateSearch &&
          settings.generateGrfs(nodes, localPicks) ==
              surface_grfs::Simulator(nodes, grfsCov, localPicks, {}, grfsOptions).generate(options.seed),
          "GRFS local parameters did not reach simulator");
    select(search, 0);
    check(!grfsNeighbors->isEnabled() && !approx->isEnabled(), "Global search controls");
    select(search, 1);
    check(approx->isChecked() && grfsNeighbors->value() == 1, "Lost local settings");
    edit("simulationExtentFactorEdit", 2.5);
    grfsOptions.simulation_extent_factor = 2.5;
    check(settings.generateGrfs(nodes, localPicks) ==
              surface_grfs::Simulator(nodes, grfsCov, localPicks, {}, grfsOptions).generate(options.seed),
          "GRFS fractional padding did not reach simulator");

    tabs->setCurrentWidget(settingsTab);
    check(!resources->isVisible() && !grfsKriging->isVisible() && !extent->isVisible() &&
          seed->isVisible() && seed->text() == "18446744073709551615", "Advanced GRFS controls leaked into settings");
    form.setDataRange(-100, 100);
    control<QCheckBox>(form, "minmaxCheckBox")->click();
    control<QPushButton>(form, "minmaxButton")->click();
    check(settings.minimum == -100 && settings.maximum == 100, "Data range was lost");
    const std::vector<surface_grfs::Point> rangePicks{{0, 0, -120}, {10, 0, 15}, {20, 0, 120}};
    const auto clipped = settings.generateGrfs(nodes, rangePicks);
    check(clipped[0] == -100 && clipped[1] == 15 && clipped[2] == 100,
          "GRFS did not clamp the final elevations");
    edit("minSpinBox", 110);
    check(!form.isValid() && settings.minimum == -100, "Inverted range committed");
    control<QCheckBox>(form, "minmaxCheckBox")->click();
    check(form.isValid(), "Unused bounds blocked calculation");
    const auto original = settings.generateGrfs(nodes, rangePicks);
    check(original[0] == -120 && original[2] == 120, "Disabled range changed GRFS elevations");

    QTemporaryDir directory;
    check(directory.isValid(), "Could not create settings directory");
    const auto file = directory.filePath("options.ini");
    {
        QSettings storage(file, QSettings::IniFormat);
        form.model()->saveSettings(storage);
    }
    QSettings storage(file, QSettings::IniFormat);
    for (auto key : {"minor_radius", "azimuth", "sgs/search_minor", "sgs/search_azimuth"}) {
        check(!storage.contains(key), "The widget persisted external anisotropy");
        storage.setValue(key, "external");
    }
    auto restored = form.createOption();
    check(restored->restoreSettings(storage) && algorithm->currentIndex() == 1 &&
          grfsModel->currentData().toInt() == int(ui::OptionGaussData::GrfsModel::MATERN32) &&
          seed->text() == "18446744073709551615" && seed->isEnabled(),
          "Restoring GRFS settings lost model or seed");
    check(grfsKriging->currentData().toInt() == 1 && search->currentData().toInt() == 1 &&
          grfsNeighbors->value() == 1 && approx->isChecked() && extent->value() == 2.5,
          "Restoring GRFS search and FFT settings");
    storage.setValue("grfs/simulation_extent_factor", -1.0);
    check(!restored->restoreSettings(storage) && restored->getSimulationExtentFactor() == 2.5,
          "Invalid extent was restored");
    storage.setValue("grfs/simulation_extent_factor", 2.5);
    tabs->setCurrentWidget(advanced);
    select(grfsKriging, 0);
    select(algorithm, 0);
    check(form.isValid() && neighbors->value() == 3 && restored->getKriging() == ui::OptionGaussData::Kriging::ORDINARY &&
          neighbors->isVisible() && !grfsKriging->isVisible() && !resources->isVisible() &&
          sgsModel->currentData().toInt() == int(GeoOperations::CalcSurface::ModelFunction::EXPONENTIAL),
          "Restoring settings lost the inactive SGS configuration");
    check(restored->getRadiusInfluence() == 30 && restored->getSearchRadius() == 40,
          "The two independent radii were not restored");

    auto external = restored->settings();
    external.searchMode = surface_grfs::SearchMode::global;
    external.grfsKriging = surface_grfs::Kriging::ordinary;
    external.grfsMaxNeighbors = 7;
    external.approximateSearch = false;
    external.simulationExtentFactor = 1.25;
    external.minorRange = 15;
    external.azimuth = 35;
    external.searchMinor = 10;
    external.searchAzimuth = 65;
    restored->setSettings(external);
    check(grfsKriging->currentData().toInt() == 1 && !approx->isChecked() &&
          search->currentData().toInt() == 0 && grfsNeighbors->value() == 7 && extent->value() == 1.25,
          "External GRFS settings did not populate controls");
    edit("radiusInfluenceEdit", 50);
    edit("searchRadiusEdit", 80);
    check(restored->settings().minorRange == 25 && restored->settings().azimuth == 35 &&
          restored->settings().searchMinor == 20 && restored->settings().searchAzimuth == 65,
          "Changing a radius lost the externally supplied anisotropy");
    storage.setValue("seed", "-1");
    check(!restored->restoreSettings(storage) && restored->settings().seed == options.seed,
          "Corrupt settings changed the model");
    restored.clear();
    check(!form.isEnabled() && !form.isValid(), "Editor used a destroyed model");

    QSettings singleRadius(directory.filePath("one-radius.ini"), QSettings::IniFormat);
    singleRadius.setValue("radius", 250.5);
    singleRadius.setValue("sgs/search_major", 125.5);
    singleRadius.setValue("sgs/search_minor", 10);
    singleRadius.setValue("sgs/search_azimuth", 45);
    ui::OptionGaussForm standalone;
    check(standalone.model()->restoreSettings(singleRadius) &&
          standalone.model()->settings().grfsKriging == surface_grfs::Kriging::simple &&
          standalone.model()->settings().searchMode == surface_grfs::SearchMode::global &&
          standalone.model()->settings().grfsMaxNeighbors == 12 &&
          standalone.model()->settings().simulationExtentFactor == 1. &&
          standalone.model()->settings().minorRange == 250.5 &&
          standalone.model()->settings().searchMajor == 125.5 &&
          standalone.model()->settings().searchMinor == 125.5 &&
          standalone.model()->settings().searchAzimuth == 0,
          "Legacy search radius was lost or loaded with obsolete anisotropy");
}

void grfsDistributionForm() {
    using namespace surface_grfs;
    using Data = ui::OptionGaussData;
    ui::OptionGaussForm form;
    form.show();
    control<QTabWidget>(form, "settingsTabs")->setCurrentWidget(control<QWidget>(form, "settingsTab"));
    const auto select = [&](const char* name, auto value) {
        auto* combo = control<QComboBox>(form, name);
        const int index = combo->findData(int(value));
        check(index >= 0, "Missing distribution setting");
        combo->setCurrentIndex(index);
        combo->activated(index);
    };
    const auto edit = [&](const char* name, double value) {
        auto* box = control<QDoubleSpinBox>(form, name);
        box->setValue(value);
        box->editingFinished();
    };
    auto* type = control<QComboBox>(form, "distributionCombo");
    auto* normal = control<QDoubleSpinBox>(form, "normalMeanEdit");
    auto* deviation = control<QDoubleSpinBox>(form, "standardDeviationEdit");
    auto* estimate = control<QCheckBox>(form, "estimateNormalCheckBox");
    auto* manual = control<QPushButton>(form, "estimateButton");
    check(type->isVisible(), "SGS distribution settings missing");
    select("algorithmCombo",Data::Method::GRFS);
    check(type->isVisible() && type->count()==3 && !normal->isVisible() &&
          type->currentData().toInt()==int(Data::Distribution::GAUSSIAN), "Default distribution");
    select("distributionCombo",Data::Distribution::NORMAL);
    check(normal->isVisible() && deviation->isEnabled() && !manual->isVisible() &&
          control<QCheckBox>(form,"meanCheckBox")->isHidden(), "Normal controls");
    form.model()->setSeedEnable(true);
    form.model()->setSeed(22);
    edit("radiusInfluenceEdit",1.);
    edit("normalMeanEdit",100.);
    edit("standardDeviationEdit",5.);
    select("minimumModeCombo",Data::BoundMode::ABSOLUTE);
    edit("distributionMinimumEdit",-3300.);
    select("minimumModeCombo",Data::BoundMode::RELATIVE);
    check(form.isValid() && form.model()->getDistributionMinimum() == 0,
          "Negative elevation was used as a percentage");
    select("minimumModeCombo",Data::BoundMode::ABSOLUTE);
    edit("distributionMinimumEdit",90.);
    select("maximumModeCombo",Data::BoundMode::ABSOLUTE);
    edit("distributionMaximumEdit",89.);
    check(!form.isValid(), "Inverted normal interval accepted");
    edit("distributionMaximumEdit",110.);
    const surface_grfs::Grid grid{8,5,0,0,1,1};
    const std::vector<surface_grfs::Point> points{{0,0,96},{3,0,104}};
    surface_grfs::Options o;
    o.mean = 100.;
    o.standard_deviation = 5.;
    o.distribution = Distribution::normal;
    o.minimum = 90.;
    o.maximum = 110.;
    const auto& settings = form.model()->settings();
    auto compare = [&]() {
        const surface_grfs::Simulator direct(grid,surface_grfs::Covariance{},points,{},o);
        check(form.isValid() && settings.generateGrfs(grid,points)==direct.generate(22),
              "GRFS distribution did not reach simulator");
    };
    compare();
    estimate->click();
    o.estimate_normal = true;
    compare();
    const auto stats = estimate_statistics(grid,points);
    form.setDistributionStatistics(stats.mean,stats.standard_deviation);
    check(!normal->isEnabled() && manual->isVisible() && deviation->value()==4., "Fitted statistics");
    manual->click();
    check(!estimate->isChecked() && normal->isEnabled() && settings.standardDeviation==4. &&
          settings.normalMean==100., "Manual estimate");
    select("distributionCombo",Data::Distribution::EMPIRICAL);
    check(!normal->isVisible() && !estimate->isVisible(), "Empirical controls");
    select("maximumModeCombo",Data::BoundMode::RELATIVE);
    edit("distributionMaximumEdit",25.);
    select("maximumModeCombo",Data::BoundMode::AUTOMATIC);
    auto* upper = control<QDoubleSpinBox>(form, "distributionMaximumEdit");
    check(!upper->isEnabled() && upper->text() == QStringLiteral("—"), "Auto displayed manual value");
    select("maximumModeCombo",Data::BoundMode::RELATIVE);
    check(upper->value() == 25. && upper->minimum() == 0 && upper->maximum() == 1000 &&
          upper->suffix().contains('%'), "Lost saved relative bound or percent limits");
    select("maximumModeCombo",Data::BoundMode::ABSOLUTE);
    check(upper->minimum() < 0 && upper->suffix().isEmpty(), "Absolute bounds cannot be negative");
    select("maximumModeCombo",Data::BoundMode::RELATIVE);
    o.distribution = Distribution::empirical;
    o.maximum = 25.;
    o.maximum_relative = true;
    compare();
    QTemporaryDir directory;
    check(directory.isValid(), "Cannot write distribution settings");
    QSettings storage(directory.filePath("distribution.ini"), QSettings::IniFormat);
    form.model()->saveSettings(storage);
    ui::OptionGaussForm restored;
    check(restored.model()->restoreSettings(storage) &&
          restored.model()->getDistribution()==Data::Distribution::EMPIRICAL &&
          restored.model()->getStandardDeviation()==4. && restored.model()->getNormalMean()==100. &&
          restored.model()->getMinimumMode()==Data::BoundMode::ABSOLUTE &&
          restored.model()->getMaximumMode()==Data::BoundMode::RELATIVE &&
          restored.model()->settings().generateGrfs(grid,points)==settings.generateGrfs(grid,points),
          "Restored distribution changed results");
    storage.setValue("grfs/distribution",999);
    check(!restored.model()->restoreSettings(storage) &&
          restored.model()->getDistribution()==Data::Distribution::EMPIRICAL, "Unknown distribution accepted");
    auto external = settings;
    external.distribution = Distribution::normal;
    external.estimateNormal = true;
    restored.model()->setSettings(external);
    check(restored.model()->getEstimateNormal() &&
          restored.model()->getDistribution()==Data::Distribution::NORMAL, "External distribution lost");
    select("distributionCombo",Data::Distribution::GAUSSIAN);
    check(!normal->isVisible() && !control<QWidget>(form,"boundsPanel")->isVisible(),
          "Gaussian mode retained the truncation UI");
}

void sharedDistribution() {
    using Data = ui::OptionGaussData;
    ui::OptionGaussForm form;
    form.show();
    control<QTabWidget>(form, "settingsTabs")->setCurrentWidget(control<QWidget>(form, "settingsTab"));
    auto* data = form.model();
    auto* fit = control<QPushButton>(form, "estimateButton");
    const sgs::SurfaceCellGrid grid{4,2,0,4,0,2};
    const std::vector<double> base(8,10);
    const std::vector<sgs::SurfacePoint> points{{.2,.5,10,1},{.4,.5,14,3},{1.5,.5,17,1}};
    const auto stats = sgs::estimate_statistics(grid,base,points);
    form.setDistributionStatistics(stats.mean,stats.standard_deviation,stats.minimum,stats.maximum);
    data->setSeedEnable(true);
    data->setSeed(18);
    data->setRadiusInfluence(1);
    data->setSearchRadius(8);
    data->setDistribution(Data::Distribution::NORMAL);
    check(fit->isVisible() && control<QWidget>(form,"residualMeanEdit")->isHidden(), "SGS normal mean controls");
    fit->click();
    check(data->getNormalMean()==5 && data->getStandardDeviation()==2, "SGS estimate button");
    control<QPushButton>(form,"estimateBoundsButton")->click();
    check(data->getMinimumMode()==Data::BoundMode::ABSOLUTE && data->getMaximumMode()==Data::BoundMode::ABSOLUTE &&
          data->getDistributionMinimum()==3 && data->getDistributionMaximum()==7, "SGS residual bounds estimate");
    data->setMinimumMode(Data::BoundMode::RELATIVE);
    data->setDistributionMinimum(25);
    data->setMaximumMode(Data::BoundMode::RELATIVE);
    data->setDistributionMaximum(-1);
    check(!form.isValid(), "SGS accepted negative relative expansion");
    data->setDistributionMaximum(25);
    sgs::Options o;
    o.seed = 18;
    o.distribution = sgs::Distribution::normal;
    o.mean = 5;
    o.standard_deviation = 2;
    o.minimum = o.maximum = 25;
    o.minimum_relative = o.maximum_relative = true;
    const auto& s = data->settings();
    check(form.isValid() && s.generateSgs(grid,base,points)==sgs::simulate_surface_cells(grid,base,points,{},o),
          "Manual normal distribution did not reach SGS");
    control<QCheckBox>(form,"estimateNormalCheckBox")->click();
    data->setNormalMean(80);
    o.estimate_normal = true;
    check(s.generateSgs(grid,base,points)==sgs::simulate_surface_cells(grid,base,points,{},o),
          "Automatic normal distribution did not reach SGS");
    data->setDistribution(Data::Distribution::EMPIRICAL);
    o.distribution = sgs::Distribution::empirical;
    const auto expectedSgs = sgs::simulate_surface_cells(grid,base,points,{},o);
    check(s.generateSgs(grid,base,points)==expectedSgs, "Empirical distribution did not reach SGS");
    data->setMinMax_Min(14);
    data->setMinMax_Max(16);
    data->setMinMax(true);
    const auto clippedSgs = s.generateSgs(grid, base, points);
    for (std::size_t i = 0; i < expectedSgs.size(); ++i)
        check(clippedSgs[i] == std::clamp(expectedSgs[i], 14., 16.), "SGS range applied before adding base");
    data->setMinMax(false);

    data->setMethod(Data::Method::GRFS);
    check(data->getDistribution()==Data::Distribution::EMPIRICAL, "Lost shared distribution");
    const surface_grfs::Grid nodes{4,2,0,0,1,1};
    const std::vector<surface_grfs::Point> observations{{0,0,13},{1,0,17}};
    surface_grfs::Options go;
    go.distribution = surface_grfs::Distribution::empirical;
    go.minimum = go.maximum = 25;
    go.minimum_relative = go.maximum_relative = true;
    const auto expectedGrfs = surface_grfs::Simulator(nodes,{},observations,base,go).generate(18);
    check(s.generateGrfs(nodes,observations,base)==expectedGrfs, "Empirical distribution with GRFS trend");

    QTemporaryDir directory;
    check(directory.isValid(), "Cannot write legacy settings");
    QSettings legacy(directory.filePath("legacy.ini"), QSettings::IniFormat);
    data->saveSettings(legacy);
    legacy.setValue("cokriging/colocated_cokriging", true);
    legacy.setValue("cokriging/secondary_variable", "missing map");
    legacy.setValue("cokriging/correlation_coefficient", -.6);
    legacy.setValue("cokriging/estimate_correlation", true);
    for (auto method : {Data::Method::SGS, Data::Method::GRFS}) {
        legacy.setValue("algorithm", int(method));
        ui::OptionGaussForm restored;
        check(restored.model()->restoreSettings(legacy) && restored.isValid(),
              "Obsolete secondary map blocked loading settings");
        for (auto name : {"cokrigingBox", "cokrigingLayout", "secondaryVariableLabel", "secondaryVariableCombo",
                          "correlationLabel", "correlationEdit", "estimateCorrelationCheckBox"})
            check(!restored.findChild<QObject*>(QString::fromLatin1(name)), "Obsolete cokriging control");
        const auto& loaded = restored.model()->settings();
        if (method == Data::Method::SGS)
            check(loaded.generateSgs(grid,base,points)==expectedSgs, "Legacy cokriging changed SGS");
        else
            check(loaded.generateGrfs(nodes,observations,base)==expectedGrfs, "Legacy cokriging changed GRFS");
        const auto output = directory.filePath(method == Data::Method::SGS ? "sgs.ini" : "grfs.ini");
        QSettings clean(output, QSettings::IniFormat);
        restored.model()->saveSettings(clean);
        check(clean.contains("algorithm") && !clean.childGroups().contains(QStringLiteral("cokriging")),
              "Saved settings retained obsolete cokriging keys");
    }
    legacy.setValue("cokriging/correlation_coefficient", "invalid");
    ui::OptionGaussForm restored;
    check(restored.model()->restoreSettings(legacy) && restored.isValid(),
          "Obsolete correlation was still validated");

    data->setDistribution(Data::Distribution::NORMAL);
    check(!fit->isVisible(), "SGS statistics leaked into GRFS");
    data->setMethod(Data::Method::SGS);
    check(fit->isVisible(), "SGS statistics lost on switch");
}

void externalCalcSurface() {
    using namespace GeoOperations::CalcSurface;
    using Data = OptionGaussData;
    OptionGaussForm form;
    auto* data = form.model();
    data->setSeedEnable(true);
    data->setSeed(0xfedcba9876543210ULL);
    data->setRadiusInfluence(70);
    data->setPartialSill(2.5);
    data->setNugget(.25);
    data->setSearchRadius(90);
    data->setResidualMean(1.);
    data->setMaxNeighbors(3);
    data->setModelFunction(ModelFunction::EXPONENTIAL);

    MathStructures::GeoSurface surf;
    GeoCalc::Solvers::ProgresSender pgp;
    QProgressBar bar;
    bar.setRange(0, 100);
    std::vector<int> history;
    int cancelAt = -1;
    QObject::connect(&pgp, &GeoCalc::Solvers::ProgresSender::progress, &bar, [&](bool& abort, int percent) {
        bar.setValue(percent);
        history.push_back(bar.value());
        abort = percent == cancelAt;
    });
    Anizotropy axes;
    SourceTableModel source;
    DataModel model{&source, &axes, data};
    // Четыре свободные ячейки. До завершения записи значение 100 недоступно.
    MathStructures::GeoSurface four{4, 1};
    model.calculateGauss(four, pgp);
    check(history == std::vector<int>({0, 24, 49, 74, 99, 100}), "Wrong SGS progress per cell");

    // Проверяем отмену в каждой реально достижимой точке, включая расчёт и запись.
    const auto runWithCancellation = [&] {
        history.clear();
        model.calculateGauss(surf, pgp);
        const auto ticks = history;
        check(ticks.size() >= 4 && ticks.front() == 0 && ticks[ticks.size() - 2] == 99 && ticks.back() == 100,
              "Wrong CalcSurface progress endpoints");
        for (std::size_t i = 1; i < ticks.size(); ++i)
            check(ticks[i] > ticks[i - 1], "CalcSurface progress repeated or went backwards");
        const auto hasTick = [&](int from, int to) {
            return std::any_of(ticks.begin(), ticks.end(), [&](int n) { return n > from && n < to; });
        };
        if (data->getMethod() == Data::Method::SGS)
            check(hasTick(0, 99), "No progress on the SGS path");
        else {
            check(hasTick(0, 20) && hasTick(20, 99), "No GRFS preparation or generation progress");
            // Конец подготовки и две отметки генерации (20% и 85%).
            for (int tick : {20, 35, 87})
                check(std::binary_search(ticks.begin(), ticks.end(), tick), "Wrong GRFS progress scale");
        }

        const auto expected = surf.values;
        bool written = false;
        const auto recording = QObject::connect(&pgp, &GeoCalc::Solvers::ProgresSender::progress, &bar,
            [&](bool&, int percent) {
                if (percent == 100) written = surf.values == expected;
            });
        std::fill(surf.values.begin(), surf.values.end(), -999.);
        const auto before = surf.values;
        for (int tick : ticks) {
            history.clear();
            cancelAt = tick;
            bool aborted = false;
            try { model.calculateGauss(surf, pgp); }
            catch (const std::runtime_error& e) { aborted = std::string(e.what()) == "aborted"; }
            check(bar.value() == tick && aborted == (tick < 100), "Wrong CalcSurface cancellation point");
            check(surf.values == (aborted ? before : expected), "CalcSurface changed the wrong surface");
        }
        QObject::disconnect(recording);
        check(written, "100% arrived before the surface was written");
        check(history == ticks, "CalcSurface progress changed on retry");
        cancelAt = -1;
    };

    source.points = {{115, 200, 10, 1}, {125, 200, 14, 3}, {200, 220, 19, 1},
                     {150, 210, 999, 0}, {99, 200, -999, 1}};
    runWithCancellation();
    check(surf.values[1] == 13 && surf.values[14] == 19,
          "CalcSurface SGS origin, edge, weight or storage order");
    auto settings = data->settings();
    settings.minorRange = 35.;
    settings.searchMinor = 45.;
    settings.azimuth = settings.searchAzimuth = 30.;
    check(surf.values == settings.generateSgs({5, 3, 87.5, 212.5, 195, 225}, std::vector<double>(15, 16.),
                                             {{115, 200, 10, 1}, {125, 200, 14, 3}, {200, 220, 19, 1}}),
          "CalcSurface did not propagate SGS settings or seed");

    data->setMethod(Data::Method::GRFS);
    data->setGrfsModel(Data::GrfsModel::MATERN32);
    data->setGrfsKriging(Data::Kriging::ORDINARY);
    data->setSimulationExtentFactor(2.);
    source.points = {{112.5, 205, 10, 1}, {std::nextafter(200., 201.), 220, 16, 1}, {175, 200, 12, 1}};
    data->setSearchMode(Data::SearchMode::GLOBAL);
    runWithCancellation();
    data->setSearchMode(Data::SearchMode::LOCAL);
    data->setGrfsMaxNeighbors(2);
    data->setApproximateSearch(true);
    runWithCancellation();
    settings = data->settings();
    settings.minorRange = 35.;
    settings.azimuth = 30.;
    check(surf.values == settings.generateGrfs({5, 3, 100, 200, 25, 10},
                                              {{112.5, 205, 10}, {200, 220, 16}, {175, 200, 12}}),
          "CalcSurface did not propagate GRFS model or neighborhood settings");
    const auto& z = surf.values;
    check(std::abs((z[0] + z[1] + z[5] + z[6]) / 4. - 10.) < 1.e-9, "Lost off-grid GRFS observation");

    const auto saved = surf.values;
    data->setMinMax_Min(11);
    data->setMinMax_Max(14);
    data->setMinMax(true);
    model.calculateGauss(surf, pgp);
    check(bar.value() == 100, "CalcSurface did not finish after clipping");
    for (std::size_t i = 0; i < saved.size(); ++i)
        check(surf.values[i] == std::clamp(saved[i], 11., 14.), "CalcSurface range changed the simulation");
    data->setMinMax(false);
    const auto clipped = surf.values;
    surf.writable = false;
    bool failed = false;
    try { model.calculateGauss(surf, pgp); }
    catch (const std::runtime_error&) { failed = true; }
    check(failed && bar.value() == 99 && surf.values == clipped, "CalcSurface reported a failed write as done");
    surf.writable = true;

    // Ошибка подготовки плана не означает успешного завершения расчёта.
    const auto limit = data->getMaxEmbeddingNodes();
    data->setMaxEmbeddingNodes(1);
    failed = false;
    try { model.calculateGauss(surf, pgp); }
    catch (const std::length_error&) { failed = true; }
    check(failed && bar.value() < 100 && surf.values == clipped, "CalcSurface committed a failed calculation");
    data->setMaxEmbeddingNodes(limit);
    // Один сигнал на процент даже при большом числе ячеек.
    MathStructures::GeoSurface large{128, 64};
    source.points.insert(source.points.end(), 4096, {99., 200., 0., 1.});
    data->setMinMax(true);
    for (auto method : {Data::Method::SGS, Data::Method::GRFS}) {
        data->setMethod(method);
        history.clear();
        cancelAt = 99;
        bool aborted = false;
        try { model.calculateGauss(large, pgp); } catch (const std::runtime_error& e) {
            aborted = std::string(e.what()) == "aborted";
        }
        check(aborted && bar.value() == 99 && large.values == std::vector<double>(8192, -999.),
              "CalcSurface committed a cancelled field");
        const auto& ticks = history;
        check(ticks.size() > 25 && ticks.size() <= 100 && ticks.front() == 0,
              "CalcSurface progress does not scale with the grid");
        for (std::size_t i = 1; i < ticks.size(); ++i)
            check(ticks[i] > ticks[i - 1], "Non-monotone progress on a large surface");
    }
    data->setMinMax(false);
    source.points.clear();
    data->setDistribution(Data::Distribution::NORMAL);
    data->setNormalMean(50.);
    data->setStandardDeviation(0.);
    for (auto method : {Data::Method::SGS, Data::Method::GRFS}) {
        data->setMethod(method);
        cancelAt = 99;
        const auto before = surf.values;
        bool aborted = false;
        try { model.calculateGauss(surf, pgp); } catch (const std::runtime_error& e) {
            aborted = std::string(e.what()) == "aborted";
        }
        check(aborted && surf.values == before, "CalcSurface wrote on cancellation");
        cancelAt = -1;
        model.calculateGauss(surf, pgp);
        check(surf.values == std::vector<double>(15, 50.), "Unconditional normal mean or deviation lost");
    }
}
} // namespace

int main(int argc, char** argv) {
    if (qgetenv("QT_QPA_PLATFORM").isEmpty()) qputenv("QT_QPA_PLATFORM", "offscreen");
    QApplication app(argc, argv);
    try {
        roundTrip();
        cancelAndValidate();
        modes();
        simulateFromDialog();
        stochasticEditors();
        stochasticForm();
        grfsDistributionForm();
        sharedDistribution();
        externalCalcSurface();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Form test failed: " << e.what() << '\n';
        return 1;
    }
}
