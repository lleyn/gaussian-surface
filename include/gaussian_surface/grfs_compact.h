#pragma once

#include "grfs_core.h"

namespace surface_grfs {
inline namespace compact {

using surface_grfs::DefaultSearch;
using surface_grfs::Grid;
using surface_grfs::Point;
using surface_grfs::Kernel;
using surface_grfs::Structure;
using surface_grfs::Covariance;
using surface_grfs::Kriging;
using surface_grfs::SearchMode;
using surface_grfs::Distribution;
using surface_grfs::Statistics;
using surface_grfs::Options;
using surface_grfs::Correction;
using surface_grfs::Diagnostics;
using surface_grfs::Workspace;
using surface_grfs::PreparationInfo;
using surface_grfs::estimate_statistics;
using surface_grfs::cache_size_bytes;
using surface_grfs::snap_to_edge;

template<class Search = DefaultSearch>
class BasicSimulator {
    using Values = detail::Values;
    Grid grid_;
    Values trend_;
    detail::Observations points_;
    Values detrended_values_; // Остатки до перевода в нормальную шкалу, только при преобразовании.
    Values score_targets_;    // Наблюдения z в гауссовой шкале кригинга.
    std::optional<detail::ScoreTransform> transform_;
    detail::FieldPlan<Search> plan_;
    double mean_;

    void prepare_targets(const Options& opt) {
        if (!transform_ && trend_.empty() && !points_.empty() && (!opt.mean || opt.kriging == Kriging::ordinary))
            mean_ = detail::observation_mean(points_);
        score_targets_.reserve(points_.size());
        for (std::size_t i = 0; i < points_.size(); ++i) {
            const double z = transform_ ? transform_->forward(detrended_values_[i])
                                        : points_[i].residual(trend_, mean_) / plan_.scale();
            if (!std::isfinite(z)) throw std::overflow_error("GRFS: Переполнение при стандартизации отметки поверхности");
            score_targets_.push_back(z);
        }
    }

    void restore_values(Values& field, const Workspace& work) const {
        if (!transform_) {
            if (trend_.empty() && mean_ == 0. && plan_.scale() == 1.) return;
            auto values = detail::as_vector(field);
            if (trend_.empty()) values.array() = plan_.scale() * values.array() + mean_;
            else values = plan_.scale() * values + detail::as_vector(trend_);
            return;
        }
        detail::inverse_transform(field, *transform_, work);
        plan_.restore_observations(points_, detrended_values_, field, *transform_);
        if (!trend_.empty()) detail::as_vector(field) += detail::as_vector(trend_);
    }

public:
    BasicSimulator(Grid grid, const Covariance& covariance, const std::vector<Point>& points = {},
                   std::vector<double> trend = {}, Options options = {})
        : grid_(detail::validate_grid(grid, options, trend)), trend_(std::move(trend)),
          points_(detail::prepare_points(grid_, points, options.max_control_points)),
          detrended_values_(options.distribution == Distribution::gaussian ? Values{} : detail::quantities(points_, trend_)),
          transform_(options.distribution == Distribution::gaussian ? std::nullopt
                     : std::make_optional<detail::ScoreTransform>(options, detrended_values_)),
          plan_(grid_, covariance, points_, detrended_values_, transform_, options),
          mean_(options.mean.value_or(0.)) {
        if (!plan_.constant()) prepare_targets(options);
        detail::report_progress(options, 100);
    }

    PreparationInfo info() const { return plan_.info(points_.size()); }
    Diagnostics diagnostics() const { return plan_.diagnostics(); }

    // Буфер out можно использовать повторно. При исключении он может быть заполнен частично.
    void generate(std::uint64_t seed, Values& out, Workspace& work) const {
        plan_.generate(grid_, points_, score_targets_, seed, out, work);
        if (!plan_.constant()) restore_values(out, work);
        else if (!trend_.empty()) detail::as_vector(out) += detail::as_vector(trend_);
        detail::finalize(points_, out, plan_.constant() && trend_.empty(), work);
    }

    void generate(std::uint64_t seed, Values& out) const {
        Workspace work;
        generate(seed, out, work);
    }

    Values generate(std::uint64_t seed) const {
        Workspace work;
        return generate(seed, work);
    }

    Values generate(std::uint64_t seed, Workspace& work) const {
        Values field;
        generate(seed, field, work);
        return field;
    }
};

using Simulator = BasicSimulator<>;

} // namespace compact
} // namespace surface_grfs
