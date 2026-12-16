#pragma once

#include "../sgs.hpp"
#include "../surface_grfs.hpp"

#include <QPointer>
#include <QSharedPointer>
#include <QWidget>
#include <memory>

class QSettings;
namespace Ui { class OptionGaussForm; }

namespace gaussian_surface::ui {

enum class SurfaceAlgorithm { SGS, GRFS };

// A copyable snapshot for the calculation thread. Distances are in XY units,
// azimuths clockwise from north, variances in squared elevation units.
struct SurfaceSimulationSettings {
    SurfaceAlgorithm algorithm = SurfaceAlgorithm::SGS;
    sgs::Kernel sgsKernel = sgs::Kernel::spherical;
    surface_grfs::Kernel grfsKernel = surface_grfs::Kernel::spherical;
    double nugget = 0, partialSill = 1;
    double majorRange = 2000, minorRange = 2000, azimuth = 0;
    bool fixedSeed = false;
    std::uint64_t seed = 123456;
    bool checkRange = false;
    double minimum = 0, maximum = 0;

    sgs::Kriging kriging = sgs::Kriging::simple;
    double residualMean = 0;
    double searchMajor = 2000, searchMinor = 2000, searchAzimuth = 0;
    std::size_t maxNeighbors = 16;

    bool useMean = false;
    double mean = 0;
    std::size_t fftThreads = 1;
    std::size_t maxEmbeddingNodes = 16 * 1024 * 1024;
    std::size_t maxControlPoints = 2048;

    QString validationError() const;
    std::vector<double> generateSgs(const sgs::SurfaceCellGrid& grid, const std::vector<double>& base,
                                    const std::vector<sgs::SurfacePoint>& points,
                                    const std::vector<int>& regions = {}) const;
    std::vector<double> generateGrfs(const surface_grfs::Grid& grid,
                                     const std::vector<surface_grfs::Point>& points,
                                     std::vector<double> trend = {}) const;
};

class OptionGaussData final : public QObject {
    Q_OBJECT
public:
    using QObject::QObject;
    const SurfaceSimulationSettings& settings() const noexcept { return settings_; }
    void setSettings(const SurfaceSimulationSettings& settings);
    void saveSettings(QSettings& storage) const;
    bool restoreSettings(QSettings& storage);

signals:
    void modelDataChanged(bool changed);

private:
    SurfaceSimulationSettings settings_;
};

// Embeddable editor. Valid edits are applied immediately. The parent can
// disable its calculation button while a field is invalid.
class OptionGaussForm final : public QWidget {
    Q_OBJECT
public:
    explicit OptionGaussForm(QWidget* parent = nullptr);
    ~OptionGaussForm() override;

    OptionGaussData* model() const { return model_.data(); }
    void setModel(OptionGaussData* model);
    QSharedPointer<OptionGaussData> createOption(bool install = true);
    void updateWidget();
    bool isValid() const { return model_ && valid_; }
    void setDataRange(double minimum, double maximum);

signals:
    void validityChanged(bool valid);

private:
    void readControls();
    void showError(const QString& message);

    std::unique_ptr<::Ui::OptionGaussForm> ui_;
    QPointer<OptionGaussData> model_;
    bool updating_ = false, valid_ = false;
    double dataMin_ = 0, dataMax_ = 0;
};

} // namespace gaussian_surface::ui
