#pragma once

#include "grfs_core.h"

namespace surface_grfs {

// Пошаговый интерфейс GRFS. Численные методы общие с компактной версией.
template<class Search = DefaultSearch>
class BasicSimulator {
public:
    // Сетка, спектр и система кригинга сохраняются для следующих вызовов generate.
    BasicSimulator(Grid grid, const Covariance& covariance, const std::vector<Point>& points = {},
                   std::vector<double> trend = {}, Options options = {})
        : grid_(detail::validate_grid(grid, options, trend)), trend_(std::move(trend)),
          points_(detail::prepare_points(grid_, points, options.max_control_points)),
          detrended_values_(observation_values(options)),
          transform_(make_transform(options)),
          plan_(grid_, covariance, points_, detrended_values_, transform_, options),
          mean_(choose_mean(options)) {
        if (!plan_.constant()) prepare_targets();
        detail::report_progress(options, 100);
    }

    PreparationInfo info() const { return plan_.info(points_.size()); }
    Diagnostics diagnostics() const { return plan_.diagnostics(); }

    // Результат идёт по строкам слева направо, снизу вверх. Буфер out можно
    // использовать повторно. При исключении он может быть заполнен частично.
    void generate(std::uint64_t seed, std::vector<double>& out, Workspace& work) const {
        plan_.generate(grid_, points_, score_targets_, seed, out, work);
        if (!plan_.constant()) restore_values(out, work);
        else if (!trend_.empty())
            for (std::size_t i = 0; i < out.size(); ++i) out[i] += trend_[i];
        detail::finalize(points_, out, plan_.constant() && trend_.empty(), work);
    }

    void generate(std::uint64_t seed, std::vector<double>& out) const {
        Workspace work;
        generate(seed, out, work);
    }

    std::vector<double> generate(std::uint64_t seed) const {
        Workspace work;
        return generate(seed, work);
    }

    std::vector<double> generate(std::uint64_t seed, Workspace& work) const {
        std::vector<double> field;
        generate(seed, field, work);
        return field;
    }

private:
    Grid grid_;
    std::vector<double> trend_;
    std::vector<detail::Constraint> points_;
    std::vector<double> detrended_values_;  // Наблюдения после вычитания тренда.
    std::optional<detail::ScoreTransform> transform_;
    detail::FieldPlan<Search> plan_;
    double mean_;
    std::vector<double> score_targets_;

    // 1. Переводим наблюдения в ту же шкалу, в которой генерируется поле.
    std::vector<double> observation_values(const Options& options) const {
        if (options.distribution == Distribution::gaussian) return {};
        return detail::quantities(points_, trend_);
    }

    std::optional<detail::ScoreTransform> make_transform(const Options& options) const {
        if (options.distribution == Distribution::gaussian) return std::nullopt;
        return std::make_optional<detail::ScoreTransform>(options, detrended_values_);
    }

    double choose_mean(const Options& options) const {
        const bool estimate = !options.mean || options.kriging == Kriging::ordinary;
        if (!estimate || transform_ || !trend_.empty() || points_.empty())
            return options.mean.value_or(0.);
        return detail::observation_mean(points_);
    }

    double standardized_target(std::size_t i) const {
        if (transform_) return transform_->forward(detrended_values_[i]);
        const auto& point = points_[i];
        const double base = trend_.empty() ? mean_ : point.evaluate(trend_);
        return (point.target - base) / plan_.scale();
    }

    void prepare_targets() {
        score_targets_.reserve(points_.size());
        for (std::size_t i = 0; i < points_.size(); ++i) {
            const double value = standardized_target(i);
            if (!std::isfinite(value))
                throw std::overflow_error("GRFS: Переполнение при стандартизации отметки поверхности");
            score_targets_.push_back(value);
        }
    }

    // 2. Возвращаем значения в исходные единицы и восстанавливаем тренд.
    void restore_values(std::vector<double>& field, const Workspace& work) const {
        if (!transform_) {
            for (std::size_t i = 0; i < field.size(); ++i)
                field[i] = field[i] * plan_.scale() + (trend_.empty() ? mean_ : trend_[i]);
            return;
        }
        detail::inverse_transform(field, *transform_, work);
        restore_observations(field);
        if (!trend_.empty()) {
            for (std::size_t i = 0; i < field.size(); ++i)
                field[i] += trend_[i];
        }
    }

    void restore_observations(std::vector<double>& field) const {
        plan_.restore_observations(points_, detrended_values_, field, *transform_);
    }
};

// Прежний вызов Simulator(...) использует встроенный поиск.
using Simulator = BasicSimulator<>;

} // namespace surface_grfs
