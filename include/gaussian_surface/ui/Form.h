#pragma once

#include "../simulator_settings.h"

#include <QDialog>
#include <memory>

namespace Ui { class GaussianSurfaceSettingsForm; }

namespace gaussian_surface::ui {

// Edits a working copy. OK commits all fields together; Cancel discards edits.
class Form final : public QDialog {
    Q_OBJECT

public:
    explicit Form(QWidget* parent = nullptr);
    explicit Form(const FormSettings& settings, QWidget* parent = nullptr);
    ~Form() override;

    void setSettings(const FormSettings& settings);
    const FormSettings& settings() const noexcept { return settings_; }

    void accept() override;
    void reject() override;

private:
    void refreshControls();
    void loadControls();

    std::unique_ptr<::Ui::GaussianSurfaceSettingsForm> ui_;
    FormSettings settings_;
    bool loading_ = false;
    KrigingType sgsKriging_ = KrigingType::Simple;
};

} // namespace gaussian_surface::ui
