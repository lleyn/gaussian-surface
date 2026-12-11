#include <gaussian_surface/ui/Form.h>
#include <gaussian_surface/simulator.h>

#include <QApplication>
#include <QCheckBox>
#include <QComboBox>
#include <QDialogButtonBox>
#include <QLabel>
#include <QLineEdit>
#include <QPushButton>
#include <QSpinBox>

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
Widget* control(Form& form, const char* name) {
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
} // namespace

int main(int argc, char** argv) {
    if (qgetenv("QT_QPA_PLATFORM").isEmpty()) qputenv("QT_QPA_PLATFORM", "offscreen");
    QApplication app(argc, argv);
    try {
        roundTrip();
        cancelAndValidate();
        modes();
        simulateFromDialog();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Form test failed: " << e.what() << '\n';
        return 1;
    }
}
