#ifndef CALCSURFACE_OPTIONGAUSSFORM_H
#define CALCSURFACE_OPTIONGAUSSFORM_H

#include "CalcSurface_OptionForm.h"
#include "ui_OptionGaussForm.h"

#include <QPointer>
#include <QSharedPointer>
#include <QStringList>

namespace GeoOperations { namespace CalcSurface
{
    class OptionGaussData : public OptionData
    {
        Q_OBJECT

        static constexpr int def_model_func = static_cast<int>(ModelFunction::SPHERICAL);
        static constexpr int def_radius = 2000;
        static constexpr int def_seed = 123456;

    public:
        enum class Method { SGS, GRFS };
        enum class Kriging { SIMPLE, ORDINARY };
        enum class SearchMode { GLOBAL, LOCAL };
        enum class Distribution { GAUSSIAN, EMPIRICAL, NORMAL };
        enum class BoundMode { AUTOMATIC, ABSOLUTE, RELATIVE };
        enum class GrfsModel { SPHERICAL, EXPONENTIAL, GAUSSIAN, MATERN32 };

    protected:
        Method m_method;
        ModelFunction m_model_func;
        GrfsModel m_grfs_model;
        qreal m_radius_influence;
        qreal m_partial_sill;
        qreal m_nugget;

        bool m_minmax;
        qreal m_min;
        qreal m_max;

        bool m_seed_enable;
        quint64 m_seed;

        Kriging m_kriging;
        qreal m_residual_mean;
        qreal m_search_radius;
        quint64 m_max_neighbors;

        Kriging m_grfs_kriging;
        SearchMode m_search_mode;
        quint64 m_grfs_max_neighbors;
        bool m_approximate_search;
        qreal m_simulation_extent_factor;

        bool m_colocated_cokriging;
        QString m_secondary_variable;
        qreal m_correlation_coefficient;
        bool m_estimate_correlation;
        Distribution m_distribution;
        bool m_estimate_normal;
        qreal m_normal_mean;
        qreal m_standard_deviation;
        BoundMode m_minimum_mode;
        BoundMode m_maximum_mode;
        qreal m_distribution_minimum;
        qreal m_distribution_maximum;
        bool m_mean_enable;
        qreal m_mean;
        quint64 m_fft_threads;
        quint64 m_max_embedding_nodes;
        quint64 m_max_control_points;

    public:
        explicit OptionGaussData(QObject *parent = nullptr);

        Method getMethod() const { return m_method; }
        void setMethod(Method value) { m_method = value; emit modelDataChanged(true); }

        ModelFunction getModelFunction() const { return m_model_func; }
        void setModelFunction(ModelFunction value) { m_model_func = value; emit modelDataChanged(true); }

        GrfsModel getGrfsModel() const { return m_grfs_model; }
        void setGrfsModel(GrfsModel value) { m_grfs_model = value; emit modelDataChanged(true); }

        qreal getRadiusInfluence() const { return m_radius_influence; }
        void setRadiusInfluence(qreal value) { m_radius_influence = value; emit modelDataChanged(true); }

        qreal getPartialSill() const { return m_partial_sill; }
        void setPartialSill(qreal value) { m_partial_sill = value; emit modelDataChanged(true); }

        qreal getNugget() const { return m_nugget; }
        void setNugget(qreal value) { m_nugget = value; emit modelDataChanged(true); }

        bool getMinMax() const { return m_minmax; }
        void setMinMax(bool value) { m_minmax = value; emit modelDataChanged(true); }

        qreal getMinMax_Min() const { return m_min; }
        void setMinMax_Min(qreal value) { m_min = value; emit modelDataChanged(true); }

        qreal getMinMax_Max() const { return m_max; }
        void setMinMax_Max(qreal value) { m_max = value; emit modelDataChanged(true); }

        bool getSeedEnable() const { return m_seed_enable; }
        void setSeedEnable(bool value) { m_seed_enable = value; emit modelDataChanged(true); }

        quint64 getSeed() const { return m_seed; }
        void setSeed(quint64 value) { m_seed = value; emit modelDataChanged(true); }

        Kriging getKriging() const { return m_kriging; }
        void setKriging(Kriging value) { m_kriging = value; emit modelDataChanged(true); }

        qreal getResidualMean() const { return m_residual_mean; }
        void setResidualMean(qreal value) { m_residual_mean = value; emit modelDataChanged(true); }

        qreal getSearchRadius() const { return m_search_radius; }
        void setSearchRadius(qreal value) { m_search_radius = value; emit modelDataChanged(true); }

        quint64 getMaxNeighbors() const { return m_max_neighbors; }
        void setMaxNeighbors(quint64 value) { m_max_neighbors = value; emit modelDataChanged(true); }

        Kriging getGrfsKriging() const { return m_grfs_kriging; }
        void setGrfsKriging(Kriging value) { m_grfs_kriging = value; emit modelDataChanged(true); }

        SearchMode getSearchMode() const { return m_search_mode; }
        void setSearchMode(SearchMode value) { m_search_mode = value; emit modelDataChanged(true); }

        quint64 getGrfsMaxNeighbors() const { return m_grfs_max_neighbors; }
        void setGrfsMaxNeighbors(quint64 value) { m_grfs_max_neighbors = value; emit modelDataChanged(true); }

        bool getApproximateSearch() const { return m_approximate_search; }
        void setApproximateSearch(bool value) { m_approximate_search = value; emit modelDataChanged(true); }

        qreal getSimulationExtentFactor() const { return m_simulation_extent_factor; }
        void setSimulationExtentFactor(qreal value) { m_simulation_extent_factor = value; emit modelDataChanged(true); }

        bool getColocatedCokriging() const { return m_colocated_cokriging; }
        void setColocatedCokriging(bool value) { m_colocated_cokriging = value; emit modelDataChanged(true); }

        QString getSecondaryVariable() const { return m_secondary_variable; }
        void setSecondaryVariable(const QString &value) { m_secondary_variable = value; emit modelDataChanged(true); }

        qreal getCorrelationCoefficient() const { return m_correlation_coefficient; }
        void setCorrelationCoefficient(qreal value) { m_correlation_coefficient = value; emit modelDataChanged(true); }

        bool getEstimateCorrelation() const { return m_estimate_correlation; }
        void setEstimateCorrelation(bool value) { m_estimate_correlation = value; emit modelDataChanged(true); }

        Distribution getDistribution() const { return m_distribution; }
        void setDistribution(Distribution value) { m_distribution = value; emit modelDataChanged(true); }

        bool getEstimateNormal() const { return m_estimate_normal; }
        void setEstimateNormal(bool value) { m_estimate_normal = value; emit modelDataChanged(true); }

        qreal getNormalMean() const { return m_normal_mean; }
        void setNormalMean(qreal value) { m_normal_mean = value; emit modelDataChanged(true); }

        qreal getStandardDeviation() const { return m_standard_deviation; }
        void setStandardDeviation(qreal value) { m_standard_deviation = value; emit modelDataChanged(true); }

        BoundMode getMinimumMode() const { return m_minimum_mode; }
        void setMinimumMode(BoundMode value) { m_minimum_mode = value; emit modelDataChanged(true); }

        BoundMode getMaximumMode() const { return m_maximum_mode; }
        void setMaximumMode(BoundMode value) { m_maximum_mode = value; emit modelDataChanged(true); }

        qreal getDistributionMinimum() const { return m_distribution_minimum; }
        void setDistributionMinimum(qreal value) { m_distribution_minimum = value; emit modelDataChanged(true); }

        qreal getDistributionMaximum() const { return m_distribution_maximum; }
        void setDistributionMaximum(qreal value) { m_distribution_maximum = value; emit modelDataChanged(true); }

        bool getMeanEnable() const { return m_mean_enable; }
        void setMeanEnable(bool value) { m_mean_enable = value; emit modelDataChanged(true); }

        qreal getMean() const { return m_mean; }
        void setMean(qreal value) { m_mean = value; emit modelDataChanged(true); }

        quint64 getFftThreads() const { return m_fft_threads; }
        void setFftThreads(quint64 value) { m_fft_threads = value; emit modelDataChanged(true); }

        quint64 getMaxEmbeddingNodes() const { return m_max_embedding_nodes; }
        void setMaxEmbeddingNodes(quint64 value) { m_max_embedding_nodes = value; emit modelDataChanged(true); }

        quint64 getMaxControlPoints() const { return m_max_control_points; }
        void setMaxControlPoints(quint64 value) { m_max_control_points = value; emit modelDataChanged(true); }

        int saveSettings(GeoSettingsWrapper &gsw) const override;
        void restoreSettings(GeoSettingsWrapper &gsw, int version) override;
        bool restoreSettings(GeoSettingsWrapper &gsw);
        QString validationError() const;

#ifdef GAUSSIAN_SURFACE_STANDALONE
        const gaussian_surface::ui::SurfaceSimulationSettings &settings() const { return m_settings; }
        void setSettings(const gaussian_surface::ui::SurfaceSimulationSettings &settings);
    private:
        void updateSettings();
        gaussian_surface::ui::SurfaceSimulationSettings m_settings;
#endif
    };

    class OptionGaussForm : public OptionForm, private Ui::OptionGaussForm
    {
        Q_OBJECT

    protected:
        QPointer<OptionGaussData> m_options;

    public:
        explicit OptionGaussForm(QWidget *parent = nullptr);
        ~OptionGaussForm() override;

        Algorithms::algorithm algorithm() const override { return Algorithms::algorithm::gauss; }
        SupportedFeatures supportedFeatures() const override { return SupportAnizotropy; }
        QSharedPointer<OptionData> createOption(bool doInstallOption) override;
        QSharedPointer<OptionGaussData> createOption();
        void setModel(OptionGaussData *options);
        OptionGaussData *model() const { return m_options.data(); }
        void updateWidget() override;
        void setDataRange(qreal min, qreal max);
        void setSecondaryVariables(const QStringList &names);
        void setDistributionStatistics(qreal mean, qreal deviation);
        void setDistributionStatistics(qreal mean, qreal deviation, qreal minimum, qreal maximum);
        bool isValid() const { return !m_options.isNull() && m_valid; }

    signals:
        void validityChanged(bool valid);

    private slots:
        void on_algorithmCombo_activated(int index);
        void on_variogrammSelectCombo_activated(int index);
        void on_grfsModelCombo_activated(int index);
        void on_radiusInfluenceEdit_editingFinished();
        void on_partialSillEdit_editingFinished();
        void on_nuggetEdit_editingFinished();

        void on_minmaxCheckBox_clicked(bool check);
        void on_minSpinBox_editingFinished();
        void on_maxSpinBox_editingFinished();
        void on_minmaxButton_clicked();

        void on_seedCheckBox_clicked(bool check);
        void on_seedSpinBox_editingFinished();

        void on_krigingCombo_activated(int index);
        void on_residualMeanEdit_editingFinished();
        void on_searchRadiusEdit_editingFinished();
        void on_maxNeighborsEdit_editingFinished();

        void on_grfsKrigingCombo_activated(int index);
        void on_searchModeCombo_activated(int index);
        void on_grfsMaxNeighborsEdit_editingFinished();
        void on_approximateSearchCheckBox_clicked(bool check);
        void on_simulationExtentFactorEdit_editingFinished();

        void on_cokrigingBox_clicked(bool check);
        void on_secondaryVariableCombo_activated(int index);
        void on_correlationEdit_editingFinished();
        void on_estimateCorrelationCheckBox_clicked(bool check);

        void on_distributionCombo_activated(int index);
        void on_estimateNormalCheckBox_clicked(bool check);
        void on_normalMeanEdit_editingFinished();
        void on_standardDeviationEdit_editingFinished();
        void on_minimumModeCombo_activated(int index);
        void on_maximumModeCombo_activated(int index);
        void on_distributionMinimumEdit_editingFinished();
        void on_distributionMaximumEdit_editingFinished();
        void on_estimateButton_clicked();
        void on_estimateBoundsButton_clicked();
        void on_meanCheckBox_clicked(bool check);
        void on_meanEdit_editingFinished();
        void on_fftThreadsEdit_editingFinished();
        void on_maxEmbeddingNodesEdit_editingFinished();
        void on_maxControlPointsEdit_editingFinished();

    private:
        void updateDistribution();
        void setBoundEdit(QDoubleSpinBox *edit, OptionGaussData::BoundMode mode, qreal value);
        OptionGaussData::Method m_statistics_method = OptionGaussData::Method::SGS;
        bool m_has_statistics = false;
        qreal m_data_mean = 0;
        qreal m_data_deviation = 0;
        qreal m_distribution_min = 0;
        qreal m_distribution_max = 0;
        bool m_has_bounds = false;

        void setMinMaxEnabled(bool enable);
        void setSeedEnabled(bool enable);
        void setMethodEnabled(OptionGaussData::Method method);
        void showError(const QString &message);

        bool m_valid = false;
        qreal m_data_min = 0;
        qreal m_data_max = 0;
    };
}}

#endif // CALCSURFACE_OPTIONGAUSSFORM_H
