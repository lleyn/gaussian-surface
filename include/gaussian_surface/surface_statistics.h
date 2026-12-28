#ifndef GAUSSIAN_SURFACE_DISTRIBUTION_H
#define GAUSSIAN_SURFACE_DISTRIBUTION_H

// Статистика и преобразование значений для SGS и GRFS. Достаточно стандартной библиотеки C++17.
// Прежнее имя защиты от повторного включения сохраняет совместимость
// с заголовками, в которых этот код был встроен.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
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

namespace gaussian_surface::precision {

// Несколько единиц округления для коротких цепочек операций с double.
inline constexpr double roundoff = 4. * std::numeric_limits<double>::epsilon();

// Начиная с 2⁵² индекс double уже не отличает узел от середины следующего шага.
inline constexpr double half_step_limit = 1. / std::numeric_limits<double>::epsilon();

// Абсолютный допуск после вычитания базы зависит от масштаба исходных отметок.
// Без базы сохраняем различия и у свойств с очень маленькими значениями.
inline bool almost_equal(double a, double b, double absolute_tolerance = 0.) {
    if (!std::isfinite(a) || !std::isfinite(b)) return false;
    const double scale = (std::max)(std::abs(a), std::abs(b));
    return std::abs(a - b) <= (std::max)(absolute_tolerance, roundoff * scale);
}

// При больших координатах допуск всё равно ограничен малой долей шага.
inline double coordinate_tolerance(double first, double last, double step) {
    constexpr double max_step_fraction = 1.e-7;
    const double scale = (std::max)({std::abs(first), std::abs(last), step});
    return (std::min)(step * max_step_fraction, roundoff * scale);
}

} // namespace gaussian_surface::precision

namespace gaussian_surface::marginal {

// ────────────────────────────────────────────────────────────────────────
// 1. Тип распределения и проверка настроек
// ────────────────────────────────────────────────────────────────────────

// gaussian — масштаб задаётся ковариацией, normal — средним и стандартным отклонением.
// При наличии тренда распределение и границы относятся к отклонениям от него.
enum class Distribution {
    gaussian,
    empirical,
    normal
};

struct Statistics {
    double mean = 0.;
    double standard_deviation = 0.;
    double minimum = 0.;
    double maximum = 0.;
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

// Компенсация Неймайера сохраняет малое слагаемое при сложении больших чисел разных знаков.
namespace detail {
class CompensatedSum {
    long double sum_ = 0.;
    long double correction_ = 0.;

public:
    void add(long double value) {
        const auto next = sum_ + value;
        correction_ += std::abs(sum_) >= std::abs(value) ? (sum_ - next) + value : (value - next) + sum_;
        sum_ = next;
    }

    long double value() const { return sum_ + correction_; }
};
} // namespace detail

template<class Range, class ValueOf>
inline long double compensated_mean(const Range& data, ValueOf value_of) {
    require(!data.empty(), "Для расчёта среднего нужны наблюдения");
    const auto count = static_cast<long double>(data.size());
    // Если диапазон long double мал, масштабируем всю выборку при угрозе переполнения.
    int shift = 0;
    if constexpr (std::numeric_limits<long double>::max_exponent <=
                  std::numeric_limits<double>::max_exponent + std::numeric_limits<std::size_t>::digits) {
        const auto limit = (std::numeric_limits<long double>::max)() / count;
        for (const auto& item : data)
            if (std::abs(value_of(item)) >= limit) {
                std::frexp(count, &shift);
                break;
            }
    }
    const auto scale = std::ldexp(1.L, -shift);
    detail::CompensatedSum sum;
    for (const auto& item : data) sum.add(value_of(item) * scale);
    return (sum.value() / count) / scale;
}

// Считаем отклонения от первого значения, чтобы сохранить точность при больших отметках.
inline long double mean_offset(const std::vector<double>& data) {
    return compensated_mean(data, [&](long double value) { return value - data.front(); });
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
    const long double mean = compensated_mean(data, [](double value) { return value; });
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
    long double xx = 0.;
    long double yy = 0.;
    long double xy = 0.;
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
// 3. Стандартное нормальное распределение (среднее 0, разброс 1)
// ────────────────────────────────────────────────────────────────────────

class StandardNormal {
    static constexpr double log_sqrt_two_pi = 0.9189385332046727; // ln(√(2π))

public:
    // На таком интервале можно разложить плотность около середины до второй степени.
    static bool narrow(double lo, double width) {
        constexpr double max_variation = 1.e-5;
        return width >= 0. && width <= max_variation && std::isfinite(lo) &&
               width * std::abs(lo + width / 2.) <= max_variation;
    }

    // Вероятность того, что случайное значение не превысит z.
    static double cdf(double z) {
        return 0.5 * std::erfc(-z / std::sqrt(2.));
    }

    // Квантиль — значение z для заданной вероятности p.
    // Приближения и коэффициенты Стивена Мошье (Cephes, ndtri).
    // https://netlib.org/cephes/doubldoc.html#ndtri
    static double quantile(double p) {
        // Только точные концы интервала дают бесконечный квантиль.
        if (p == 0.) return -std::numeric_limits<double>::infinity();
        if (p == 1.) return std::numeric_limits<double>::infinity();

        constexpr double central_probability_cutoff = 0.1353352832366127; // exp(−2)
        if (p > central_probability_cutoff && p <= 1. - central_probability_cutoff)
            return central_quantile(p);

        // Оба хвоста симметричны. Расстояние до центра зависит от меньшей вероятности.
        const double x = std::sqrt(-2. * std::log(p < 0.5 ? p : 1. - p));
        const double z = 1. / x;
        const double distance = x - std::log(x) / x - z * tail_correction(z);
        return std::copysign(distance, p - 0.5);
    }

    static double logCdf(double z) {
        // Справа от центра вероятность может округлиться до единицы.
        if (z > 0.) return std::log1p(-cdf(-z));

        // При z = −35 вероятность ещё порядка 10⁻²⁶⁸. Дальше считаем логарифм по ряду.
        constexpr double series_cutoff = -35.;
        if (z >= series_cutoff) return std::log(cdf(z));

        // Коэффициенты ряда по 1/z² — произведения нечётных чисел с чередованием знака.
        constexpr double tail_coefficients[] = {-945., 105., -15., 3., -1.};
        const double t = 1. / (z * z);
        const double correction = t * polynomial(t, tail_coefficients);
        return -.5 * z * z - std::log(-z) - log_sqrt_two_pi + std::log1p(correction);
    }

    // Обратная функция для logCdf. На входе ln(p), на выходе обычный квантиль.
    static double logQuantile(double log_p) {
        // Для p около единицы сохраняем малую разность 1 − p.
        const double log_half = std::log(0.5);
        if (log_p > log_half) return -quantile(-std::expm1(log_p));

        // exp(−680) ≈ 4,8 × 10⁻²⁹⁶. Оставляем запас до потери точности exp.
        constexpr double direct_exp_cutoff = -680.;
        if (log_p > direct_exp_cutoff) return quantile(std::exp(log_p));

        // Если удвоение переполнит double, поправка уже меньше точности самого z.
        if (log_p < -(std::numeric_limits<double>::max)() / 2.)
            return -std::sqrt(-log_p) * std::sqrt(2.);

        // Уточняем оценку методом Ньютона. В хвосте производная ln(Φ(z)) близка к −z − 1/z.
        constexpr int newton_steps = 4;
        double z = -std::sqrt(-2. * log_p);
        for (int i = 0; i < newton_steps; ++i)
            z -= (logCdf(z) - log_p) / (-z - 1. / z);
        return z;
    }

    // Для положительных границ используем симметрию, чтобы не вычитать два числа около 1.
    static double probability(double lo, double hi) {
        if (hi > lo && narrow(lo, hi - lo)) return std::exp(logProbability(lo, hi));
        return lo >= 0. ? cdf(-lo) - cdf(-hi) : cdf(hi) - cdf(lo);
    }

    static double logProbability(double lo, double hi) {
        if (lo == hi) return -std::numeric_limits<double>::infinity();
        const double width = hi - lo;
        if (narrow(lo, width)) {
            const double mid = lo + width / 2.;
            const double slope = mid * width;
            return std::log(width) - log_sqrt_two_pi - .5 * mid * mid
                 + std::log1p((slope * slope - width * width) / 24.);
        }
        const bool reflect = lo >= 0.;
        const double high = logCdf(reflect ? -lo : hi);
        const double low = logCdf(reflect ? -hi : lo);
        return high + std::log(-std::expm1(low - high));
    }

private:
    // Схема Горнера. Коэффициенты идут от старшей степени к свободному члену.
    template<std::size_t N>
    static double polynomial(double x, const double (&coefficients)[N]) {
        double value = coefficients[0];
        for (std::size_t i = 1; i < N; ++i)
            value = value * x + coefficients[i];
        return value;
    }

    // В центре распределения считаем поправку к линейной функции от p − 1/2.
    static double central_quantile(double p) {
        constexpr double central_numerator[] = {
            -59.96335010141079, 98.00107541859997, -56.67628574690703,
            13.931260938727968, -1.2391658386738125};
        constexpr double central_denominator[] = {
            1., 1.9544885833814176, 4.676279128988815, 86.36024213908905,
            -225.46268785411937, 200.26021238006066, -82.03722561683334,
            15.90562251262117, -1.1833162112133};
        constexpr double sqrt_two_pi = 2.5066282746310005; // √(2π)
        const double t = p - 0.5;
        const double t2 = t * t;
        const double ratio = polynomial(t2, central_numerator) / polynomial(t2, central_denominator);
        return sqrt_two_pi * (t + t * (t2 * ratio));
    }

    static double tail_correction(double z) {
        // Здесь z = 1/x. Первый набор коэффициентов работает при 2 ≤ x < 8.
        constexpr double far_tail_cutoff = 1. / 8.;
        if (z > far_tail_cutoff) {
            constexpr double tail_numerator[] = {
                4.0554489230596245, 31.525109459989388, 57.16281922464213,
                44.08050738932008, 14.684956192885803, 2.1866330685079025,
                -0.1402560791713545, -0.03504246268278482, -0.0008574567851546854};
            constexpr double tail_denominator[] = {
                1., 15.779988325646675, 45.39076351288792, 41.317203825467204,
                15.04253856929075, 2.504649462083094, -0.14218292285478779,
                -0.03808064076915783, -0.0009332594808954574};
            return polynomial(z, tail_numerator) / polynomial(z, tail_denominator);
        }

        // Дальний хвост, x ≥ 8.
        constexpr double far_tail_numerator[] = {
            3.2377489177694603, 6.915228890689842, 3.9388102529247444, 1.3330346081580755,
            0.20148538954917908, 0.012371663481782003, 0.00030158155350823543,
            2.6580697468673755e-6, 6.239745391849833e-9};
        constexpr double far_tail_denominator[] = {
            1., 6.02427039364742, 3.6798356385616087, 1.3770209948908133,
            0.21623699359449663, 0.013420400608854318, 0.00032801446468212774,
            2.8924786474538068e-06, 6.790194080099813e-9};
        return polynomial(z, far_tail_numerator) / polynomial(z, far_tail_denominator);
    }
};

// ────────────────────────────────────────────────────────────────────────
// 4. Перевод значений в стандартную нормальную шкалу и обратно
// ────────────────────────────────────────────────────────────────────────

class ScoreTransform {
    // ln(10⁻²⁹⁰) ≈ −668. Переходим к логарифмам до порога −680 в logQuantile,
    // чтобы сохранить точность при умножении малых вероятностей.
    static constexpr double direct_probability_cutoff = 1.e-290;

    std::vector<double> values_;
    std::vector<double> ranks_;
    double mean_ = 0.;
    double sd_ = 1.;
    // Границы в стандартной шкале.
    double lower_z_ = 0.;
    double upper_z_ = 0.;
    // Вероятности за границами.
    double lower_tail_ = 0.;
    double upper_tail_ = 0.;
    // Вероятность внутри границ и её логарифм.
    double mass_ = 1.;
    double log_mass_ = 0.;
    bool truncated_ = false;
    bool narrow_ = false;
    double slope_ = 0.;
    double curvature_ = 0.;

public:
    double lower = -std::numeric_limits<double>::infinity();
    double upper = std::numeric_limits<double>::infinity();

    template<class Options>
    ScoreTransform(const Options& opt, std::vector<double> data)
        : ScoreTransform(opt, data, {}) {}

    // Возвращаем уточнённые остатки в исходном порядке для кригинга и привязки точек.
    template<class Options>
    ScoreTransform(const Options& opt, std::vector<double>& data, const std::vector<double>& errors) {
        require(errors.empty() || errors.size() == data.size(), "Число допусков не совпадает с числом наблюдений");
        const bool empirical = opt.distribution == Distribution::empirical;
        const bool relative = (opt.minimum && opt.minimum_relative) || (opt.maximum && opt.maximum_relative);
        // Сначала уточняем остатки по известным ограничениям. От них зависят и проценты, и ранги.
        if (opt.minimum && !opt.minimum_relative) lower = finite_bound(*opt.minimum);
        if (opt.maximum && !opt.maximum_relative) upper = finite_bound(*opt.maximum);
        require(lower <= upper, "Нижняя граница распределения выше верхней");
        if (!empirical && !opt.estimate_normal) {
            mean_ = std::optional<double>(opt.mean).value_or(0.);
            sd_ = opt.standard_deviation;
            require(std::isfinite(sd_) && sd_ >= 0., "Неверно задано стандартное отклонение");
        }
        normalize_samples(data, errors);

        if (empirical || relative || opt.estimate_normal) {
            const auto stats = statistics(data);
            if (opt.minimum && opt.minimum_relative) lower = relative_bound(*opt.minimum, true, stats);
            else if (empirical && !opt.minimum) lower = stats.minimum;
            if (opt.maximum && opt.maximum_relative) upper = relative_bound(*opt.maximum, false, stats);
            else if (empirical && !opt.maximum) upper = stats.maximum;
            if (!empirical && opt.estimate_normal) {
                mean_ = stats.mean;
                sd_ = stats.standard_deviation;
            }
        }
        if (empirical) prepare_ranks(data, errors);
        else if (sd_ > 0. && (opt.minimum || opt.maximum)) prepare_truncation();
    }

    std::optional<double> constant() const {
        if (values_.size() == 1) return values_.front();
        if (sd_ == 0.) return mean_;
        return std::nullopt;
    }

    double forward(double value) const {
        if (!values_.empty()) return empirical_score(value);
        if (sd_ == 0.) return 0.;
        if (!truncated_) return (value - mean_) / sd_;
        return truncated_score(value);
    }

    double inverse(double score) const {
        if (!values_.empty()) return empirical_value(score);
        if (!truncated_) return mean_ + sd_ * score;
        if (narrow_) {
            const bool right = score > 0.;
            const double p = StandardNormal::cdf(-std::abs(score));
            // Обращаем почти линейную функцию распределения от ближайшего края.
            double t = p;
            constexpr int refinement_steps = 3;
            for (int i = 0; i < refinement_steps; ++i) t = p - probability_offset(t, right);
            return right ? std::fma(t, lower - upper, upper) : std::fma(t, upper - lower, lower);
        }

        // У правой границы работаем с вероятностью превышения, у левой — с обычной.
        const bool right = lower_z_ >= 0. || (upper_z_ > 0. && score > 0.);
        const double u = right ? -score : score;
        const double p = (right ? upper_tail_ : lower_tail_) + mass_ * StandardNormal::cdf(u);
        double q;
        if (p > direct_probability_cutoff) {
            q = StandardNormal::quantile(p);
        } else {
            const double log_tail = StandardNormal::logCdf(right ? -upper_z_ : lower_z_);
            const double log_offset = log_mass_ + StandardNormal::logCdf(u);
            q = StandardNormal::logQuantile(log_sum(log_tail, log_offset));
        }
        return std::clamp(mean_ + sd_ * (right ? -q : q), lower, upper);
    }

private:
    // На узком интервале считаем долю t от ширины, чтобы не вычитать почти равные вероятности.
    // Интеграл квадратичного приближения плотности даёт P(t) = t + поправка.
    double probability_offset(double t, bool right) const {
        const double slope = right ? -slope_ : slope_;
        return t * (1. - t) * (slope / 2. + curvature_ * (1. - 2. * t) / 12.) / (1. + curvature_ / 24.);
    }

    double truncated_score(double value) const {
        // Конечной границе даём конечный балл с запасом. Свободный хвост не ограничиваем.
        constexpr double min_boundary_magnitude = 8.;
        constexpr double boundary_margin = 1.;
        const double low_score = (std::min)(-min_boundary_magnitude, lower_z_ - boundary_margin);
        const double high_score = (std::max)(min_boundary_magnitude, upper_z_ + boundary_margin);
        if (value <= lower) return low_score;
        if (value >= upper) return high_score;
        if (narrow_) {
            const bool right = upper - value < value - lower;
            const double t = (right ? upper - value : value - lower) / (upper - lower);
            const double q = StandardNormal::quantile(t + probability_offset(t, right));
            return std::clamp(right ? -q : q, low_score, high_score);
        }
        const double z = (value - mean_) / sd_;
        if (z <= lower_z_) return low_score;
        if (z >= upper_z_) return high_score;

        // Выбираем меньшую вероятность, чтобы сохранить точность возле обеих границ.
        const double left = StandardNormal::probability(lower_z_, z);
        const double right = StandardNormal::probability(z, upper_z_);
        double result;
        if ((std::min)(left, right) > direct_probability_cutoff) {
            const double q = StandardNormal::quantile((std::min)(left, right) / mass_);
            result = left < right ? q : -q;
        } else {
            const double log_left = StandardNormal::logProbability(lower_z_, z);
            const double log_right = StandardNormal::logProbability(z, upper_z_);
            if (std::isinf(log_left) && log_left < 0.) return low_score;
            if (std::isinf(log_right) && log_right < 0.) return high_score;
            const double q = StandardNormal::logQuantile((std::min)(log_left, log_right) - log_mass_);
            result = log_left < log_right ? q : -q;
        }
        return std::clamp(result, low_score, high_score);
    }

    // ln(exp(x) + exp(y)) без потери обеих малых вероятностей.
    static double log_sum(double x, double y) {
        if (x < y) std::swap(x, y);
        return std::isinf(x) ? x : x + std::log1p(std::exp(y - x));
    }

    static double finite_bound(double value) {
        require(std::isfinite(value), "Неверно задана граница распределения");
        return value;
    }

    // Относительная граница расширяет весь исходный диапазон на заданный процент.
    static double relative_bound(double percent, bool low, const Statistics& stats) {
        require(percent >= 0., "Процент расширения диапазона не может быть отрицательным");
        const double margin = (stats.maximum - stats.minimum) * (percent / 100.);
        return finite_bound(low ? stats.minimum - margin : stats.maximum + margin);
    }

    void normalize_samples(std::vector<double>& data, const std::vector<double>& errors) {
        if (sd_ == 0.) {
            const double bounded = std::clamp(mean_, lower, upper);
            require(precision::almost_equal(mean_, bounded), "При нулевом разбросе среднее выходит за заданные границы");
            mean_ = bounded;
        }
        for (std::size_t i = 0; i < data.size(); ++i) {
            double& value = data[i];
            const double tolerance = errors.empty() ? 0. : errors[i];
            if (sd_ == 0.) {
                require(precision::almost_equal(value, mean_, tolerance),
                        "При нулевом стандартном отклонении значения контрольных точек должны совпадать со средним");
                value = mean_;
                continue;
            }
            // Внутри интервала сохраняем исходное значение, даже если оно близко к границе.
            if (value < lower && precision::almost_equal(value, lower, tolerance))
                value = lower;
            else if (value > upper && precision::almost_equal(value, upper, tolerance))
                value = upper;
            require(std::isfinite(value) && value >= lower && value <= upper,
                    "Значение наблюдения выходит за границы распределения");
        }
    }

    // Для одинаковых значений берём середину занятого ими интервала вероятностей.
    void prepare_ranks(std::vector<double>& data, const std::vector<double>& errors) {
        std::vector<std::size_t> order(data.size());
        std::iota(order.begin(), order.end(), std::size_t{0});
        // При полном совпадении первым идёт наблюдение с меньшим допуском.
        std::sort(order.begin(), order.end(), [&](auto i, auto j) {
            if (data[i] == data[j] && !errors.empty()) return errors[i] < errors[j];
            return data[i] < data[j];
        });
        for (std::size_t first = 0; first < data.size();) {
            // Сравниваем с началом группы, чтобы цепочка близких значений не слила разные отметки.
            const auto anchor = order[first];
            std::size_t end = first + 1;
            while (end < data.size()) {
                const auto i = order[end];
                const double tolerance = errors.empty() ? 0. : (std::max)(errors[anchor], errors[i]);
                if (!precision::almost_equal(data[i], data[anchor], tolerance)) break;
                data[i] = data[anchor];
                ++end;
            }
            values_.push_back(data[anchor]);
            ranks_.push_back((static_cast<double>(first) + static_cast<double>(end)) / (2. * static_cast<double>(data.size())));
            first = end;
        }
    }

    double empirical_score(double value) const {
        auto it = std::lower_bound(values_.begin(), values_.end(), value);
        if (it != values_.begin() && precision::almost_equal(*(it - 1), value)) --it;
        require(it != values_.end() && precision::almost_equal(*it, value),
                "Для эмпирического преобразования нужно значение из выборки");
        return StandardNormal::quantile(ranks_[static_cast<std::size_t>(it - values_.begin())]);
    }

    double empirical_value(double score) const {
        if (values_.size() == 1) return values_.front();
        const double p = StandardNormal::cdf(score);
        const auto it = std::lower_bound(ranks_.begin(), ranks_.end(), p);
        const auto i = static_cast<std::size_t>(it - ranks_.begin());
        const double start = i ? ranks_[i - 1] : 0.;
        const double end = i < ranks_.size() ? ranks_[i] : 1.;
        const double left = i ? values_[i - 1] : lower;
        const double right = i < values_.size() ? values_[i] : upper;
        const double fraction = (p - start) / (end - start);
        return std::clamp((1. - fraction) * left + fraction * right, lower, upper);
    }

    void prepare_truncation() {
        truncated_ = true;
        require(lower < upper, "Для усечённого нормального распределения нижняя граница должна быть меньше верхней");
        lower_z_ = (lower - mean_) / sd_;
        upper_z_ = (upper - mean_) / sd_;
        const double width = (upper - lower) / sd_;
        if (StandardNormal::narrow(lower_z_, width)) {
            narrow_ = true;
            slope_ = (lower_z_ + width / 2.) * width;
            curvature_ = slope_ * slope_ - width * width;
            return;
        }
        lower_tail_ = StandardNormal::cdf(lower_z_);
        upper_tail_ = StandardNormal::cdf(-upper_z_);
        mass_ = StandardNormal::probability(lower_z_, upper_z_);
        log_mass_ = mass_ > direct_probability_cutoff
            ? std::log(mass_) : StandardNormal::logProbability(lower_z_, upper_z_);
        require(std::isfinite(log_mass_),
                "Не хватает точности для расчёта вероятности в заданном интервале нормального распределения");
    }
};

} // namespace gaussian_surface::marginal

#endif // GAUSSIAN_SURFACE_DISTRIBUTION_H
