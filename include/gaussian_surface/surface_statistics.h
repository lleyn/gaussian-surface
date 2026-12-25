#ifndef GAUSSIAN_SURFACE_DISTRIBUTION_H
#define GAUSSIAN_SURFACE_DISTRIBUTION_H

// Статистика и преобразование значений для SGS и GRFS. Достаточно стандартной библиотеки C++17.
// Прежнее имя защиты от повторного включения сохраняет совместимость
// с заголовками, в которых этот код был встроен.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace gaussian_surface::constants {

inline constexpr double pi = 3.141592653589793;
inline constexpr double radians_per_degree = pi / 180.;
inline constexpr double inverse_sqrt_two = 0.7071067811865476; // 1 / √2

// На практической дальности (r = 1) остаётся 5 % структурной корреляции.
// Для экспоненциальной и гауссовской моделей exp(−a) = 0.05.
inline constexpr double range_factor = 2.995732273553991; // −ln(0.05)
// Для модели Матерна 3/2 коэффициент a решает (1 + a) exp(−a) = 0.05.
inline constexpr double matern32_range_factor = 4.743864518390578;

} // namespace gaussian_surface::constants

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

    // Схема Горнера. Коэффициенты идут от старшей степени к свободному члену.
    template<std::size_t N>
    static double polynomial(double x, const double (&coefficients)[N]) {
        double value = coefficients[0];
        for (std::size_t i = 1; i < N; ++i)
            value = value * x + coefficients[i];
        return value;
    }

    // Квантиль стандартной нормали. Коэффициенты приближений Стивена Мошье
    // (Cephes, ndtri, https://netlib.org/cephes/doubldoc.html#ndtri).
    static double quantile(double p) {
        if (p == 0.) return -std::numeric_limits<double>::infinity();
        if (p == 1.) return std::numeric_limits<double>::infinity();

        // Вблизи медианы используем нечётную функцию от смещения p − 1/2.
        constexpr double central_probability_cutoff = 0.1353352832366127;  // exp(−2)
        if (p > central_probability_cutoff && p <= 1. - central_probability_cutoff) {
            constexpr double numerator[] = {
                -59.96335010141079, 98.00107541859997, -56.67628574690703,
                13.931260938727968, -1.2391658386738125};
            constexpr double denominator[] = {
                1., 1.9544885833814176, 4.676279128988815, 86.36024213908905,
                -225.46268785411937, 200.26021238006066, -82.03722561683334,
                15.90562251262117, -1.1833162112133};
            constexpr double sqrt_two_pi = 2.5066282746310005;
            const double t = p - 0.5;
            const double t2 = t * t;
            const double ratio = polynomial(t2, numerator) / polynomial(t2, denominator);
            return sqrt_two_pi * (t + t * (t2 * ratio));
        }

        // Для обоих хвостов считаем расстояние до центра по меньшей вероятности.
        const double x = std::sqrt(-2. * std::log(p < 0.5 ? p : 1. - p));
        const double z = 1. / x;
        const double distance = x - std::log(x) / x - z * tail_correction(z);
        return std::copysign(distance, p - 0.5);
    }

    static double tail_correction(double z) {
        // Для 2 ≤ x < 8 и x ≥ 8 используются разные коэффициенты.
        if (z > 1. / 8.) {
            constexpr double numerator[] = {
                4.0554489230596245, 31.525109459989388, 57.16281922464213,
                44.08050738932008, 14.684956192885803, 2.1866330685079025,
                -0.1402560791713545, -0.03504246268278482, -0.0008574567851546854};
            constexpr double denominator[] = {
                1., 15.779988325646675, 45.39076351288792, 41.317203825467204,
                15.04253856929075, 2.504649462083094, -0.14218292285478779,
                -0.03808064076915783, -0.0009332594808954574};
            return polynomial(z, numerator) / polynomial(z, denominator);
        }

        constexpr double numerator[] = {
            3.2377489177694603, 6.915228890689842, 3.9388102529247444, 1.3330346081580755,
            0.20148538954917908, 0.012371663481782003, 0.00030158155350823543,
            2.6580697468673755e-6, 6.239745391849833e-9};
        constexpr double denominator[] = {
            1., 6.02427039364742, 3.6798356385616087, 1.3770209948908133,
            0.21623699359449663, 0.013420400608854318, 0.00032801446468212774,
            2.8924786474538068e-06, 6.790194080099813e-9};
        return polynomial(z, numerator) / polynomial(z, denominator);
    }

    static double probability(double lo, double hi) {
        return lo >= 0. ? cdf(-lo) - cdf(-hi) : cdf(hi) - cdf(lo);
    }

    // За пределами double храним логарифм вероятности. Для z < -35 используем
    // асимптотическое разложение интеграла нормальной плотности.
    static double log_cdf(double z) {
        if (z >= -35.) return std::log(cdf(z));
        const double t = 1. / (z * z);
        const double correction = t * (-1. + t * (3. + t * (-15. + t * (105. - 945. * t))));
        constexpr double log_sqrt_two_pi = 0.9189385332046727; // ln(√(2π))
        return -.5 * z * z - std::log(-z) - log_sqrt_two_pi + std::log1p(correction);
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
