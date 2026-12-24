#ifndef GAUSSIAN_SURFACE_DISTRIBUTION_H
#define GAUSSIAN_SURFACE_DISTRIBUTION_H

// Статистика и преобразование значений для SGS и GRFS. Требуются C++17 и Eigen 3.4.
// Прежнее имя защиты от повторного включения сохраняет совместимость
// с заголовками, в которых этот код был встроен.

#include <unsupported/Eigen/SpecialFunctions>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

namespace gaussian_surface::marginal {

// ────────────────────────────────────────────────────────────────────────
// 1. Тип распределения и проверка настроек
// ────────────────────────────────────────────────────────────────────────

// gaussian — масштаб задаётся ковариацией, normal — средним и стандартным отклонением.
// При наличии тренда распределение и границы относятся к отклонениям от него.
enum class Distribution { gaussian, empirical, normal };

struct Statistics {
    double mean, standard_deviation, minimum, maximum;
};

inline void require(bool valid, const char* message) {
    if (!valid) throw std::invalid_argument(message);
}

template<class Options>
inline void validate(const Options& options) {
    require(options.distribution == Distribution::gaussian ||
            options.distribution == Distribution::normal || options.distribution == Distribution::empirical,
            "Неверно задан тип распределения");
    require(options.distribution != Distribution::gaussian || (!options.minimum && !options.maximum),
            "Границы можно задать только для нормального или эмпирического распределения");
}

// ────────────────────────────────────────────────────────────────────────
// 2. Среднее, разброс, границы выборки и корреляция
// ────────────────────────────────────────────────────────────────────────

// Считаем отклонения от первого значения, чтобы сохранить точность при больших отметках.
inline long double mean_offset(const std::vector<double>& data) {
    long double sum = 0;
    for (double value : data)
        sum += static_cast<long double>(value) - data.front();
    return sum / data.size();
}

inline double standard_deviation(const std::vector<double>& data, long double mean) {
    long double norm = 0;
    for (double value : data)
        norm = std::hypot(norm, value - mean);
    return static_cast<double>(norm / std::sqrt(static_cast<long double>(data.size())));
}

inline Statistics statistics(const std::vector<double>& data) {
    require(!data.empty(), "Для оценки распределения нужны контрольные точки");
    const auto ends = std::minmax_element(data.begin(), data.end());
    const long double mean = data.front() + mean_offset(data);
    const double sd = standard_deviation(data, mean);
    require(std::isfinite(mean) && std::isfinite(sd),
            "Переполнение при расчёте среднего или стандартного отклонения");
    return {static_cast<double>(mean), sd, *ends.first, *ends.second};
}

// Сравниваем значения двух свойств в одних и тех же точках.
inline double correlation(const std::vector<double>& x, const std::vector<double>& y) {
    require(x.size() == y.size() && x.size() >= 2,
            "Для расчёта корреляции нужны хотя бы две пары наблюдений");
    const auto mx = mean_offset(x);
    const auto my = mean_offset(y);
    long double xx = 0., yy = 0., xy = 0.;
    for (std::size_t i = 0; i < x.size(); ++i) {
        const auto dx = static_cast<long double>(x[i]) - x.front() - mx;
        const auto dy = static_cast<long double>(y[i]) - y.front() - my;
        xx += dx * dx;
        yy += dy * dy;
        xy += dx * dy;
    }
    require(xx > 0. && yy > 0., "Для расчёта корреляции значения каждой из двух переменных должны различаться");
    const double rho = static_cast<double>(xy / (std::sqrt(xx) * std::sqrt(yy)));
    require(std::isfinite(rho), "Переполнение при расчёте корреляции");
    return std::clamp(rho, -1., 1.);
}

// ────────────────────────────────────────────────────────────────────────
// 3. Перевод значений в стандартную нормальную шкалу и обратно
// ────────────────────────────────────────────────────────────────────────

class ScoreTransform {
    std::vector<double> values_, ranks_;
    double mean_ = 0., sd_ = 1.;
    double a_ = 0., b_ = 0., left_ = 0., right_ = 0., mass_ = 1., log_mass_ = 0.;
    bool truncated_ = false;

public:
    double lower = -std::numeric_limits<double>::infinity();
    double upper = std::numeric_limits<double>::infinity();

    template<class Options>
    ScoreTransform(const Options& opt, std::vector<double> data) {
        const bool empirical = opt.distribution == Distribution::empirical;
        const bool relative = (opt.minimum && opt.minimum_relative) || (opt.maximum && opt.maximum_relative);
        Statistics stats{};
        if (empirical || relative || opt.estimate_normal) stats = statistics(data);

        set_bounds(opt, stats, empirical);
        check_bounds(data);
        if (empirical) prepare_ranks(data);
        else prepare_normal(opt, stats, data);
    }

    std::optional<double> constant() const {
        if (values_.size() == 1) return values_.front();
        if (sd_ == 0.) return mean_;
        return std::nullopt;
    }

    double forward(double value) const {
        if (!values_.empty()) return empirical_score(value);
        if (sd_ == 0.) return 0.;
        const double z = (value - mean_) / sd_;
        if (!truncated_) return z;

        // Ограничиваем баллы со стороны конечных границ. Это сохраняет порядок
        // значений, даже когда наблюдение и граница неразличимы по вероятности.
        const double low_score = (std::min)(-8., a_ - 1.);
        const double high_score = (std::max)(8., b_ + 1.);
        if (value == lower || z <= a_) return low_score;
        if (value == upper || z >= b_) return high_score;

        // Берём меньшую из двух вероятностей, не вычитая близкие к единице числа.
        const double left = probability(a_, z), right = probability(z, b_);
        double result;
        if ((std::min)(left, right) > 1.e-290) {
            const double q = quantile((std::min)(left, right) / mass_);
            result = left < right ? q : -q;
        } else {
            const double l = log_probability(a_, z), r = log_probability(z, b_);
            if (l == -std::numeric_limits<double>::infinity()) return low_score;
            if (r == -std::numeric_limits<double>::infinity()) return high_score;
            const double q = log_quantile((std::min)(l, r) - log_mass_);
            result = l < r ? q : -q;
        }
        return std::clamp(result, low_score, high_score);
    }

    double inverse(double score) const {
        if (!values_.empty()) return empirical_value(score);
        if (!truncated_) return mean_ + sd_ * score;

        // У правой границы работаем с вероятностью превышения, у левой — с обычной.
        const bool right = a_ >= 0. || (b_ > 0. && score > 0.);
        const double u = right ? -score : score;
        const double p = (right ? right_ : left_) + mass_ * cdf(u);
        const double q = p > 1.e-290 ? quantile(p)
            : log_quantile(log_sum(log_cdf(right ? -b_ : a_), log_mass_ + log_cdf(u)));
        return std::clamp(mean_ + sd_ * (right ? -q : q), lower, upper);
    }

private:
    static double cdf(double z) { return 0.5 * std::erfc(-z / std::sqrt(2.)); }
    static double quantile(double p) { return Eigen::numext::ndtri(p); }

    static double probability(double lo, double hi) {
        return lo >= 0. ? cdf(-lo) - cdf(-hi) : cdf(hi) - cdf(lo);
    }

    // За пределами double храним логарифм вероятности. Для z < -35 используем
    // асимптотическое разложение интеграла нормальной плотности.
    static double log_cdf(double z) {
        if (z >= -35.) return std::log(cdf(z));
        const double t = 1. / (z * z);
        const double correction = t * (-1. + t * (3. + t * (-15. + t * (105. - 945. * t))));
        return -.5 * z * z - std::log(-z) - 0.9189385332046727 + std::log1p(correction);
    }

    static double log_probability(double lo, double hi) {
        if (lo >= 0.) return log_probability(-hi, -lo);
        const double high = log_cdf(hi);
        return high + std::log(-std::expm1(log_cdf(lo) - high));
    }

    static double log_sum(double x, double y) {
        if (x < y) std::swap(x, y);
        return std::isinf(x) ? x : x + std::log1p(std::exp(y - x));
    }

    static double log_quantile(double log_p) {
        if (log_p > -680.) return quantile(std::exp(log_p));
        double z = -std::sqrt(-2. * log_p);
        for (int i = 0; i < 4; ++i)
            z -= (log_cdf(z) - log_p) / (-z - 1. / z);
        return z;
    }

    // Относительная граница расширяет весь исходный диапазон на заданный процент.
    static double bound(double value, bool percent, bool low, const Statistics& stats) {
        if (percent) {
            require(value >= 0., "Процент расширения диапазона не может быть отрицательным");
            const double margin = (stats.maximum - stats.minimum) * (value / 100.);
            value = low ? stats.minimum - margin : stats.maximum + margin;
        }
        require(std::isfinite(value), "Неверно задана граница распределения");
        return value;
    }

    template<class Options>
    void set_bounds(const Options& opt, const Statistics& stats, bool empirical) {
        if (opt.minimum) lower = bound(*opt.minimum, opt.minimum_relative, true, stats);
        else if (empirical) lower = stats.minimum;
        if (opt.maximum) upper = bound(*opt.maximum, opt.maximum_relative, false, stats);
        else if (empirical) upper = stats.maximum;
    }

    void check_bounds(const std::vector<double>& data) const {
        require(lower <= upper, "Нижняя граница распределения выше верхней");
        for (double z : data)
            require(z >= lower && z <= upper, "Значение наблюдения выходит за границы распределения");
    }

    // Для одинаковых значений берём середину занятого ими интервала вероятностей.
    void prepare_ranks(std::vector<double>& data) {
        std::sort(data.begin(), data.end());
        for (std::size_t first = 0; first < data.size();) {
            std::size_t end = first + 1;
            while (end < data.size() && data[end] == data[first]) ++end;
            values_.push_back(data[first]);
            ranks_.push_back((static_cast<double>(first) + static_cast<double>(end)) / (2. * data.size()));
            first = end;
        }
    }

    double empirical_score(double value) const {
        const auto it = std::lower_bound(values_.begin(), values_.end(), value);
        require(it != values_.end() && *it == value, "Для эмпирического преобразования нужно значение из выборки");
        return quantile(ranks_[static_cast<std::size_t>(it - values_.begin())]);
    }

    double empirical_value(double score) const {
        if (values_.size() == 1) return values_.front();
        const double p = cdf(score);
        const auto it = std::lower_bound(ranks_.begin(), ranks_.end(), p);
        const auto i = static_cast<std::size_t>(it - ranks_.begin());
        const double start = i ? ranks_[i - 1] : 0.;
        const double end = i < ranks_.size() ? ranks_[i] : 1.;
        const double left = i ? values_[i - 1] : lower;
        const double right = i < values_.size() ? values_[i] : upper;
        const double fraction = (p - start) / (end - start);
        return std::clamp((1. - fraction) * left + fraction * right, lower, upper);
    }

    template<class Options>
    void prepare_normal(const Options& opt, const Statistics& stats, const std::vector<double>& data) {
        mean_ = opt.estimate_normal ? stats.mean : std::optional<double>(opt.mean).value_or(0.);
        sd_ = opt.estimate_normal ? stats.standard_deviation : opt.standard_deviation;
        require(std::isfinite(sd_) && sd_ >= 0., "Неверно задано стандартное отклонение");
        if (sd_ == 0.) check_constant(data);
        else if (opt.minimum || opt.maximum) prepare_truncation();
    }

    void check_constant(const std::vector<double>& data) const {
        require(mean_ >= lower && mean_ <= upper, "При нулевом разбросе среднее выходит за заданные границы");
        for (double z : data)
            require(z == mean_,
                    "При нулевом стандартном отклонении значения контрольных точек должны совпадать со средним");
    }

    void prepare_truncation() {
        truncated_ = true;
        require(lower < upper, "Для усечённого нормального распределения нижняя граница должна быть меньше верхней");
        a_ = (lower - mean_) / sd_;
        b_ = (upper - mean_) / sd_;
        left_ = cdf(a_);
        right_ = cdf(-b_);
        mass_ = probability(a_, b_);
        log_mass_ = mass_ > 1.e-290 ? std::log(mass_) : log_probability(a_, b_);
        require(std::isfinite(log_mass_),
                "Не хватает точности для расчёта вероятности в заданном интервале нормального распределения");
    }
};

} // namespace gaussian_surface::marginal

#endif // GAUSSIAN_SURFACE_DISTRIBUTION_H
