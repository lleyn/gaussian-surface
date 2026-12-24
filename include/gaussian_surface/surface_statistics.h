#ifndef GAUSSIAN_SURFACE_DISTRIBUTION_H
#define GAUSSIAN_SURFACE_DISTRIBUTION_H

// Статистика и преобразование значений для SGS и GRFS. Достаточно C++17.
// Прежнее имя защиты от повторного включения сохраняет совместимость
// с заголовками, в которых этот код был встроен.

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
    double cdf_start_ = 0., mass_ = 1.;
    bool reflected_ = false, truncated_ = false;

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

    double forward(double value) const {
        if (!values_.empty()) return empirical_score(value);
        if (sd_ == 0.) return 0.;
        const double score = (value - mean_) / sd_;
        if (!truncated_) return score;

        const double p = (cdf(reflected_ ? -score : score) - cdf_start_) / mass_;
        const double q = quantile(std::clamp(p, 1.e-15, 1. - 1.e-15));
        return reflected_ ? -q : q;
    }

    double inverse(double score) const {
        if (!values_.empty()) return empirical_value(score);
        if (!truncated_) return mean_ + sd_ * score;

        const double p = cdf_start_ + mass_ * cdf(reflected_ ? -score : score);
        const double q = quantile(p);
        return std::clamp(mean_ + sd_ * (reflected_ ? -q : q), lower, upper);
    }

private:
    // Вероятность получить значение не выше z и обратный поиск по вероятности.
    static double cdf(double z) { return 0.5 * std::erfc(-z / std::sqrt(2.)); }

    static double quantile(double p) {
        if (p == 0.5) return 0.;
        const double tail = p < 0.5 ? p : 1. - p;
        double left = -39., right = 0.;
        for (int i = 0; i < 56; ++i) {
            const double mid = (left + right) * 0.5;
            if (cdf(mid) < tail) left = mid;
            else right = mid;
        }
        return p < 0.5 ? left : -left;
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

    // Для далёкого правого хвоста считаем зеркальный левый, чтобы не вычитать два числа около 1.
    void prepare_truncation() {
        truncated_ = true;
        require(lower < upper, "Для усечённого нормального распределения нижняя граница должна быть меньше верхней");
        reflected_ = lower > mean_;
        const double a = (lower - mean_) / sd_;
        const double b = (upper - mean_) / sd_;
        cdf_start_ = cdf(reflected_ ? -b : a);
        mass_ = cdf(reflected_ ? -a : b) - cdf_start_;
        require(mass_ > 0.,
                "Не хватает точности для расчёта вероятности в заданном интервале нормального распределения");
    }
};

} // namespace gaussian_surface::marginal

#endif // GAUSSIAN_SURFACE_DISTRIBUTION_H
