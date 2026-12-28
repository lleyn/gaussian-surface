#include <gaussian_surface/surface_statistics.h>

#include <numeric>
#include <string>
#include <utility>

namespace gaussian_surface::marginal {
namespace detail {

// Масштабируем двоичной степенью. Даже для denorm_min получаем модуль ≥ 2⁻⁵¹,
// поэтому произведения двух отклонений не теряются при малом разбросе данных.
inline double sample_scale(double magnitude) noexcept {
    int exponent = 0;
    std::frexp(magnitude, &exponent);
    return std::ldexp(1., (std::min)(-exponent, std::numeric_limits<double>::max_exponent - 1));
}

// Вблизи больших отметок среднее может лежать строго между соседними double.
// Для дисперсии и корреляции представляем центр парой «опора + смещение».
// В разных выборках масштаб независим, в коэффициенте корреляции он сокращается.
struct SampleCenter {
    double minimum;
    double maximum;
    double scale;
    double origin;
    long double offset;
    long double scaled_offset;

    explicit SampleCenter(const std::vector<double>& data) {
        require(!data.empty(), "Статистика: для оценки распределения нужны наблюдения");
        minimum = data.front();
        maximum = data.front();
        for (double value : data) {
            require(std::isfinite(value), "Статистика: значение наблюдения должно быть конечным");
            minimum = (std::min)(minimum, value);
            maximum = (std::max)(maximum, value);
        }
        scale = sample_scale((std::max)(std::abs(minimum), std::abs(maximum)));
        origin = std::clamp(0., minimum, maximum);
        // Для больших чисел сначала компенсируем взаимное сокращение слагаемых
        // в исходных единицах. Для малых масштабируем до усреднения.
        const double factor = (std::max)(1., scale);
        const auto average =
            compensated_mean(data, [&](long double value) { return (value - origin) * factor; });
        // Малый остаток после взаимной компенсации может исчезнуть, если
        // сначала привести его к масштабу максимума, а затем вернуть обратно.
        offset = average / factor;
        scaled_offset = scale < 1. ? average * scale : average;
    }

    long double centered(double value) const noexcept {
        return (static_cast<long double>(value) - origin) * scale - scaled_offset;
    }
};

// Используем sqrt той же точности, что и аккумулятор.
inline long double root(long double value) noexcept {
    if constexpr (sizeof(long double) == sizeof(double)) {
        return std::sqrt(static_cast<double>(value));
    }
    return std::sqrt(value);
}

// Дисперсия генеральной совокупности с делителем N.
// Масштабирование до возведения в квадрат защищает от переполнения.
inline Statistics summarize(const std::vector<double>& data, const SampleCenter& center) {
    CompensatedSum squares;
    for (double value : data) {
        const long double delta = center.centered(value);
        squares.add(delta * delta);
    }
    const auto variance = squares.value() / static_cast<long double>(data.size());
    const auto sd = root(variance) / center.scale;
    if (!(sd <= (std::numeric_limits<double>::max)())) {
        throw std::overflow_error("Статистика: переполнение стандартного отклонения");
    }
    const auto mean = center.origin + center.offset;
    return {static_cast<double>(mean), static_cast<double>(sd), center.minimum, center.maximum};
}

} // namespace detail

// Два прохода для выбора опоры и среднего, третий для разброса. O(N) времени, O(1) памяти.
Statistics statistics(const std::vector<double>& data) {
    return detail::summarize(data, detail::SampleCenter(data));
}

namespace detail {
inline auto correlation_center(const std::vector<double>& data) {
    // Если диапазона long double хватает для произведения двух сумм квадратов,
    // отдельный проход для выбора масштаба и масштабирование каждой пары не нужны.
    constexpr int count_bits = std::numeric_limits<std::size_t>::digits;
    using Input = std::numeric_limits<double>;
    using Work = std::numeric_limits<long double>;
    if constexpr (Work::max_exponent > 4 * (Input::max_exponent + count_bits) &&
                  Work::min_exponent < 4 * (Input::min_exponent - Input::digits)) {
        const double origin = data.front();
        const auto offset = compensated_mean(data, [origin](long double value) { return value - origin; });
        require(std::isfinite(offset), "Статистика: значение наблюдения должно быть конечным");
        return [origin, offset](long double value) { return value - origin - offset; };
    } else {
        return [sample = detail::SampleCenter(data)](double value) { return sample.centered(value); };
    }
}
} // namespace detail

// Коэффициент Пирсона для двух свойств в одних точках. На константах он не определён.
double correlation(const std::vector<double>& x, const std::vector<double>& y) {
    require(x.size() == y.size() && x.size() >= 2,
            "Статистика: для корреляции нужны хотя бы две пары наблюдений");
    const auto cx = detail::correlation_center(x);
    const auto cy = detail::correlation_center(y);
    long double xx = 0.;
    long double yy = 0.;
    detail::CompensatedSum xy;
    for (std::size_t i = 0; i < x.size(); ++i) {
        const long double dx = cx(x[i]);
        const long double dy = cy(y[i]);
        xx += dx * dx;
        yy += dy * dy;
        xy.add(dx * dy);
    }
    require(xx > 0. && yy > 0., "Статистика: значения каждой из переменных должны различаться");
    const double rho = static_cast<double>(xy.value() / detail::root(xx * yy));
    if (!std::isfinite(rho)) {
        throw std::overflow_error("Статистика: переполнение при расчёте корреляции");
    }
    return std::clamp(rho, -1., 1.);
}

// Схема Горнера. Коэффициенты идут от старшей степени к свободному члену.
template <std::size_t N> double StandardNormal::polynomial(double x, const double (&coefficients)[N]) {
    double value = coefficients[0];
    for (std::size_t i = 1; i < N; ++i) {
        value = value * x + coefficients[i];
    }
    return value;
}

bool StandardNormal::narrow(double lo, double width) noexcept {
    // При такой вариации первая отброшенная чётная степень ≤ 10⁻²⁰.
    constexpr double max_variation = 1.e-5;
    return width >= 0. && width <= max_variation && std::isfinite(lo) &&
           width * std::abs(lo + width / 2.) <= max_variation;
}

double StandardNormal::cdf(double z) {
    require(!std::isnan(z), "Стандартное нормальное распределение: аргумент CDF равен NaN");
    return 0.5 * std::erfc(-z / std::sqrt(2.));
}

double StandardNormal::quantile(double p) {
    require(p >= 0. && p <= 1., "Стандартное нормальное распределение: вероятность вне [0, 1]");
    // Только точные концы интервала дают бесконечный квантиль.
    if (p == 0.) {
        return -std::numeric_limits<double>::infinity();
    }
    if (p == 1.) {
        return std::numeric_limits<double>::infinity();
    }

    constexpr double central_probability_cutoff = 0.1353352832366127; // exp(−2)
    if (p > central_probability_cutoff && p <= 1. - central_probability_cutoff) {
        return central_quantile(p);
    }

    // Оба хвоста симметричны. Расстояние до центра зависит от меньшей вероятности.
    const double x = std::sqrt(-2. * std::log(p < 0.5 ? p : 1. - p));
    const double z = 1. / x;
    const double distance = x - std::log(x) / x - z * tail_correction(z);
    return std::copysign(distance, p - 0.5);
}

double StandardNormal::log_cdf(double z) {
    require(!std::isnan(z), "Стандартное нормальное распределение: аргумент log_cdf равен NaN");
    // Справа от центра вероятность может округлиться до единицы.
    if (z > 0.) {
        return std::log1p(-cdf(-z));
    }

    // При z = −35 вероятность ещё порядка 10⁻²⁶⁸. Дальше считаем логарифм по ряду.
    if (z >= -tail_cutoff) {
        return std::log(cdf(z));
    }

    return -.5 * z * z - std::log(-z) - log_sqrt_two_pi + log_tail_factor(-z);
}

double StandardNormal::log_quantile(double log_p) {
    require(log_p <= 0., "Стандартное нормальное распределение: требуется ln(p) ≤ 0");
    // Для p около единицы сохраняем малую разность 1 − p.
    const double log_half = std::log(0.5);
    if (log_p > log_half) {
        return -quantile(-std::expm1(log_p));
    }

    // exp(−680) ≈ 4,8 × 10⁻²⁹⁶. Оставляем запас до потери точности exp.
    constexpr double direct_exp_cutoff = -680.;
    if (log_p > direct_exp_cutoff) {
        return quantile(std::exp(log_p));
    }

    // Если удвоение переполнит double, поправка уже меньше точности самого z.
    if (log_p < -(std::numeric_limits<double>::max)() / 2.) {
        return -std::sqrt(-log_p) * std::sqrt(2.);
    }

    // Уточняем оценку методом Ньютона. В хвосте производная ln(Φ(z)) близка к −z − 1/z.
    constexpr int newton_steps = 4;
    double z = -std::sqrt(-2. * log_p);
    for (int i = 0; i < newton_steps; ++i) {
        z -= (log_cdf(z) - log_p) / (-z - 1. / z);
    }
    return z;
}

double StandardNormal::probability(double lo, double hi) {
    require(lo <= hi, "Стандартное нормальное распределение: требуется нижняя граница ≤ верхней");
    if (hi > lo && narrow(lo, hi - lo)) {
        return std::exp(log_probability(lo, hi));
    }
    return lo >= 0. ? cdf(-lo) - cdf(-hi) : cdf(hi) - cdf(lo);
}

double StandardNormal::log_probability(double lo, double hi) {
    require(lo <= hi, "Стандартное нормальное распределение: требуется нижняя граница ≤ верхней");
    if (lo == hi) {
        return -std::numeric_limits<double>::infinity();
    }
    const double width = hi - lo;
    if (narrow(lo, width)) {
        const double mid = lo + width / 2.;
        const double slope = mid * width;
        return std::log(width) - log_sqrt_two_pi - .5 * mid * mid +
               std::log1p((slope * slope - width * width) / 24.);
    }
    const bool reflect = lo >= 0.;
    const double high = log_cdf(reflect ? -lo : hi);
    if (std::isinf(high)) {
        return high;
    }
    const double low = log_cdf(reflect ? -hi : lo);
    return high + std::log(-std::expm1(low - high));
}

double StandardNormal::log_tail_factor(double x) {
    constexpr double coefficients[] = {10395., -945., 105., -15., 3., -1.};
    const double t = 1. / x / x;
    return std::log1p(t * polynomial(t, coefficients));
}

double StandardNormal::central_quantile(double p) {
    constexpr double central_numerator[] = {-59.96335010141079, 98.00107541859997, -56.67628574690703,
                                            13.931260938727968, -1.2391658386738125};
    constexpr double central_denominator[] = {1.,
                                              1.9544885833814176,
                                              4.676279128988815,
                                              86.36024213908905,
                                              -225.46268785411937,
                                              200.26021238006066,
                                              -82.03722561683334,
                                              15.90562251262117,
                                              -1.1833162112133};
    constexpr double sqrt_two_pi = 2.5066282746310005; // √(2π)
    const double t = p - 0.5;
    const double t2 = t * t;
    const double ratio = polynomial(t2, central_numerator) / polynomial(t2, central_denominator);
    return sqrt_two_pi * (t + t * (t2 * ratio));
}

double StandardNormal::tail_correction(double z) {
    // Здесь z = 1/x. Первый набор коэффициентов работает при 2 ≤ x < 8.
    constexpr double far_tail_cutoff = 1. / 8.;
    if (z > far_tail_cutoff) {
        constexpr double tail_numerator[] = {
            4.0554489230596245,  31.525109459989388,   57.16281922464213,
            44.08050738932008,   14.684956192885803,   2.1866330685079025,
            -0.1402560791713545, -0.03504246268278482, -0.0008574567851546854};
        constexpr double tail_denominator[] = {1.,
                                               15.779988325646675,
                                               45.39076351288792,
                                               41.317203825467204,
                                               15.04253856929075,
                                               2.504649462083094,
                                               -0.14218292285478779,
                                               -0.03808064076915783,
                                               -0.0009332594808954574};
        return polynomial(z, tail_numerator) / polynomial(z, tail_denominator);
    }

    // Дальний хвост, x ≥ 8.
    constexpr double far_tail_numerator[] = {
        3.2377489177694603,     6.915228890689842,     3.9388102529247444,
        1.3330346081580755,     0.20148538954917908,   0.012371663481782003,
        0.00030158155350823543, 2.6580697468673755e-6, 6.239745391849833e-9};
    constexpr double far_tail_denominator[] = {1.,
                                               6.02427039364742,
                                               3.6798356385616087,
                                               1.3770209948908133,
                                               0.21623699359449663,
                                               0.013420400608854318,
                                               0.00032801446468212774,
                                               2.8924786474538068e-06,
                                               6.790194080099813e-9};
    return polynomial(z, far_tail_numerator) / polynomial(z, far_tail_denominator);
}

void ScoreTransform::prepare(const Settings& opt, const std::vector<double>& input,
                             const std::vector<double>& errors, std::vector<double>& adjusted) {
    validate(opt);
    require(errors.empty() || errors.size() == input.size(),
            "Распределение: число допусков не совпадает с числом наблюдений");
    const bool empirical = opt.distribution == Distribution::empirical;
    const bool relative = (opt.minimum && opt.minimum_relative) || (opt.maximum && opt.maximum_relative);
    // Сначала уточняем остатки по известным ограничениям. От них зависят и проценты, и ранги.
    if (opt.minimum && !opt.minimum_relative) {
        lower = finite_bound(*opt.minimum);
    }
    if (opt.maximum && !opt.maximum_relative) {
        upper = finite_bound(*opt.maximum);
    }
    require(lower <= upper, "Распределение: нижняя граница minimum выше верхней maximum");
    if (!empirical && !opt.estimate_normal) {
        mean_ = opt.mean.value_or(0.);
        require(std::isfinite(mean_), "Нормальное распределение: среднее должно быть конечным");
        sd_ = opt.standard_deviation;
        require(std::isfinite(sd_) && sd_ >= 0.,
                "Нормальное распределение: standard_deviation должно быть конечным и неотрицательным");
    }
    Statistics stats = normalize_samples(input, errors, adjusted);
    const auto& data = adjusted.empty() ? input : adjusted;
    if (empirical || relative || opt.estimate_normal) {
        require(!data.empty(), "Распределение: для оценки по выборке нужны контрольные точки");
        if (!empirical && opt.estimate_normal) {
            const detail::SampleCenter center(data);
            stats = detail::summarize(data, center);
            mean_ = stats.mean;
            mean_correction_ =
                static_cast<double>((static_cast<long double>(center.origin) - mean_) + center.offset);
            sd_ = stats.standard_deviation;
            if (sd_ == 0. && center.minimum != center.maximum) {
                throw std::runtime_error("Нормальное распределение: разброс выборки меньше точности double");
            }
        }
        if (opt.minimum && opt.minimum_relative) {
            lower = relative_bound(*opt.minimum, true, stats);
        } else if (empirical && !opt.minimum) {
            lower = stats.minimum;
        }
        if (opt.maximum && opt.maximum_relative) {
            upper = relative_bound(*opt.maximum, false, stats);
        } else if (empirical && !opt.maximum) {
            upper = stats.maximum;
        }
    }
    if (empirical) {
        prepare_ranks(data, errors, adjusted);
    } else if (sd_ > 0. && (opt.minimum || opt.maximum)) {
        prepare_truncation();
    }
}

std::optional<double> ScoreTransform::constant() const noexcept {
    if (values_.size() == 1) {
        return values_.front();
    }
    if (sd_ == 0.) {
        return mean_;
    }
    return std::nullopt;
}

double ScoreTransform::forward(double value) const {
    require(std::isfinite(value), "Распределение: преобразуемое значение должно быть конечным");
    if (!values_.empty()) {
        return empirical_score(value);
    }
    if (sd_ == 0.) {
        return 0.;
    }
    if (!truncated_) {
        return standardize(value);
    }
    return truncated_score(value);
}

double ScoreTransform::inverse(double score) const {
    require(!std::isnan(score), "Распределение: нормальный балл равен NaN");
    if (!values_.empty()) {
        return empirical_value(score);
    }
    if (!truncated_) {
        return restore(score);
    }
    if (std::isinf(score)) {
        return score > 0. ? upper : lower;
    }
    if (narrow_) {
        const bool right = score > 0.;
        const double p = StandardNormal::cdf(-std::abs(score));
        // Обращаем почти линейную функцию распределения от ближайшего края.
        double t = p;
        constexpr int refinement_steps = 3;
        for (int i = 0; i < refinement_steps; ++i) {
            t = p - probability_offset(t, right);
        }
        return right ? std::fma(t, lower - upper, upper) : std::fma(t, upper - lower, lower);
    }

    if (tail_start_ > 0.) {
        return tail_value(score);
    }

    // У правой границы работаем с вероятностью превышения, у левой — с обычной.
    const bool right = lower_z_ >= 0. || (upper_z_ > 0. && score > 0.);
    const double u = right ? -score : score;
    const double p = (right ? upper_tail_ : lower_tail_) + mass_ * StandardNormal::cdf(u);
    double q;
    if (p > direct_probability_cutoff) {
        q = StandardNormal::quantile(p);
    } else {
        const double log_tail = StandardNormal::log_cdf(right ? -upper_z_ : lower_z_);
        const double log_offset = log_mass_ + StandardNormal::log_cdf(u);
        q = StandardNormal::log_quantile(log_sum(log_tail, log_offset));
    }
    return std::clamp(restore(right ? -q : q), lower, upper);
}

double ScoreTransform::standardize(double value) const noexcept {
    if (std::isinf(value)) {
        return value;
    }
    const double delta = value - mean_;
    if (std::isfinite(delta)) {
        return (delta - mean_correction_) / sd_;
    }
    return value / sd_ - mean_ / sd_ - mean_correction_ / sd_;
}

double ScoreTransform::restore(double score) const noexcept {
    if (sd_ == 0.) {
        return mean_;
    }
    const double delta = sd_ * score;
    if (!std::isfinite(delta)) {
        return std::fma(sd_, score, mean_) + mean_correction_;
    }
    return mean_ + (delta + mean_correction_);
}

double ScoreTransform::probability_offset(double t, bool right) const {
    const double slope = right ? -slope_ : slope_;
    return t * (1. - t) * (slope / 2. + curvature_ * (1. - 2. * t) / 12.) / (1. + curvature_ / 24.);
}

double ScoreTransform::log_tail_ratio(double a, double v) {
    return -v * (a + .5 * v) - std::log1p(v / a) +
           (StandardNormal::log_tail_factor(a + v) - StandardNormal::log_tail_factor(a));
}

double ScoreTransform::tail_value(double score) const {
    const bool right = lower_z_ > 0.;
    const double u = right ? score : -score;
    // R(v) = 1 − Φ(u) (1 − R(width)). Справа сохраняем малый остаток Φ(−u).
    const double target = u <= 0. ? std::log1p(-StandardNormal::cdf(u) * mass_)
                                  : log_sum(log_tail_end_, log_mass_ + StandardNormal::log_cdf(-u));
    if (!std::isfinite(target)) {
        return right ? upper : lower;
    }
    // Начинаем с решения a v + v²/2 = −target и уточняем по логарифму
    // отношения хвостов. Производная равна −φ(a+v)/Φ(−a−v).
    const double a = tail_start_;
    double v = -target / (.5 * a + std::hypot(.5 * a, std::sqrt(-.5 * target)));
    constexpr int refinement_steps = 3;
    for (int i = 0; i < refinement_steps; ++i) {
        const double x = a + v;
        v += (log_tail_ratio(a, v) - target) * std::exp(StandardNormal::log_tail_factor(x)) / x;
    }
    const double value = right ? std::fma(sd_, v, lower) : std::fma(-sd_, v, upper);
    return std::clamp(value, lower, upper);
}

double ScoreTransform::tail_score(double value) const {
    const bool right = lower_z_ > 0.;
    const double v = (right ? value - lower : upper - value) / sd_;
    const double log_r = log_tail_ratio(tail_start_, v);
    const double p = -std::expm1(log_r) / mass_;
    double q;
    if (p <= .5) {
        q = StandardNormal::quantile(p);
    } else if (std::isinf(log_r)) {
        q = std::numeric_limits<double>::infinity();
    } else {
        // Отсчитываем остаток от самой точки, чтобы не вычитать близкие массы.
        const double w = (right ? upper - value : value - lower) / sd_;
        const double rest = -std::expm1(log_tail_ratio(tail_start_ + v, w));
        q = -StandardNormal::log_quantile(log_r + std::log(rest) - log_mass_);
    }
    return right ? q : -q;
}

double ScoreTransform::truncated_score(double value) const {
    // Конечной границе даём конечный балл с запасом. Свободный хвост не ограничиваем.
    constexpr double min_boundary_magnitude = 8.;
    constexpr double boundary_margin = 1.;
    const double low_score = (std::min)(-min_boundary_magnitude, lower_z_ - boundary_margin);
    const double high_score = (std::max)(min_boundary_magnitude, upper_z_ + boundary_margin);
    if (value <= lower) {
        return low_score;
    }
    if (value >= upper) {
        return high_score;
    }
    if (narrow_) {
        const bool right = upper - value < value - lower;
        const double t = (right ? upper - value : value - lower) / (upper - lower);
        const double q = StandardNormal::quantile(t + probability_offset(t, right));
        return std::clamp(right ? -q : q, low_score, high_score);
    }
    if (tail_start_ > 0.) {
        return std::clamp(tail_score(value), low_score, high_score);
    }
    const double z = standardize(value);
    if (z <= lower_z_) {
        return low_score;
    }
    if (z >= upper_z_) {
        return high_score;
    }

    // Выбираем меньшую вероятность, чтобы сохранить точность возле обеих границ.
    const double left = StandardNormal::probability(lower_z_, z);
    const double right = StandardNormal::probability(z, upper_z_);
    double result;
    if ((std::min)(left, right) > direct_probability_cutoff) {
        const double q = StandardNormal::quantile((std::min)(left, right) / mass_);
        result = left < right ? q : -q;
    } else {
        const double log_left = StandardNormal::log_probability(lower_z_, z);
        const double log_right = StandardNormal::log_probability(z, upper_z_);
        if (std::isinf(log_left) && log_left < 0.) {
            return low_score;
        }
        if (std::isinf(log_right) && log_right < 0.) {
            return high_score;
        }
        const double q = StandardNormal::log_quantile((std::min)(log_left, log_right) - log_mass_);
        result = log_left < log_right ? q : -q;
    }
    return std::clamp(result, low_score, high_score);
}

double ScoreTransform::log_sum(double x, double y) {
    if (x < y) {
        std::swap(x, y);
    }
    return std::isinf(x) ? x : x + std::log1p(std::exp(y - x));
}

double ScoreTransform::finite_bound(double value) {
    require(std::isfinite(value), "Распределение: граница должна быть конечной");
    return value;
}

double ScoreTransform::relative_bound(double percent, bool low, const Statistics& stats) {
    require(std::isfinite(percent) && percent >= 0., "Распределение: неверный процент расширения диапазона");
    const double endpoint = low ? stats.minimum : stats.maximum;
    if (percent == 0.) {
        return endpoint;
    }
    const double range = stats.maximum - stats.minimum;
    // Деление субнормального процента на 100 может обнулить представимый
    // отступ. Умножаем мантиссы, затем восстанавливаем общий порядок.
    const bool halved = !std::isfinite(range);
    const double span = halved ? stats.maximum * .5 - stats.minimum * .5 : range;
    int span_exp = 0;
    int percent_exp = 0;
    const double product = std::frexp(span, &span_exp) * std::frexp(percent, &percent_exp);
    const double margin = std::ldexp(product / 100., span_exp + percent_exp + (halved ? 1 : 0));
    const double bound = low ? endpoint - margin : endpoint + margin;
    if (!std::isfinite(bound)) {
        throw std::overflow_error("Распределение: переполнение относительной границы");
    }
    return bound;
}

Statistics ScoreTransform::normalize_samples(const std::vector<double>& data,
                                             const std::vector<double>& errors,
                                             std::vector<double>& adjusted) {
    if (sd_ == 0.) {
        const double bounded = std::clamp(mean_, lower, upper);
        require(precision::almost_equal(mean_, bounded),
                "Нормальное распределение: при нулевом разбросе среднее выходит за заданные границы");
        mean_ = bounded;
    }
    Statistics stats;
    stats.minimum = std::numeric_limits<double>::infinity();
    stats.maximum = -stats.minimum;
    for (std::size_t i = 0; i < data.size(); ++i) {
        const double tolerance = errors.empty() ? 0. : errors[i];
        require(std::isfinite(tolerance) && tolerance >= 0., "Распределение: неверный допуск наблюдения");
        require(std::isfinite(data[i]), "Распределение: наблюдение должно быть конечным");
        const double value = sd_ == 0. ? mean_ : std::clamp(data[i], lower, upper);
        if (value != data[i]) {
            if (!precision::almost_equal(data[i], value, tolerance)) {
                throw std::invalid_argument("Распределение: недопустимое наблюдение " + std::to_string(i));
            }
            // При привязке запись идёт в исходную выборку. Для const-входа
            // рабочая копия нужна лишь при фактической коррекции границ.
            if (adjusted.empty()) {
                adjusted = data;
            }
            adjusted[i] = value;
        }
        stats.minimum = (std::min)(stats.minimum, value);
        stats.maximum = (std::max)(stats.maximum, value);
    }
    return stats;
}

void ScoreTransform::prepare_ranks(const std::vector<double>& data, const std::vector<double>& errors,
                                   std::vector<double>& adjusted) {
    std::vector<std::size_t> order(data.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    // При полном совпадении первым идёт наблюдение с меньшим допуском.
    std::sort(order.begin(), order.end(), [&](auto i, auto j) {
        if (data[i] == data[j] && !errors.empty()) {
            return errors[i] < errors[j];
        }
        return data[i] < data[j];
    });
    for (std::size_t first = 0; first < data.size();) {
        // Сравниваем с началом группы, чтобы цепочка близких значений не слила разные отметки.
        const auto anchor = order[first];
        std::size_t end = first + 1;
        while (end < data.size()) {
            const auto i = order[end];
            const double tolerance = errors.empty() ? 0. : (std::max)(errors[anchor], errors[i]);
            if (!precision::almost_equal(data[i], data[anchor], tolerance)) {
                break;
            }
            if (!adjusted.empty()) {
                adjusted[i] = data[anchor];
            }
            ++end;
        }
        values_.push_back(data[anchor]);
        ranks_.push_back((static_cast<double>(first) + static_cast<double>(end)) /
                         (2. * static_cast<double>(data.size())));
        first = end;
    }
}

double ScoreTransform::empirical_score(double value) const {
    auto it = std::lower_bound(values_.begin(), values_.end(), value);
    if (it != values_.begin() && precision::almost_equal(*(it - 1), value)) {
        --it;
    }
    require(it != values_.end() && precision::almost_equal(*it, value),
            "Эмпирическое распределение: для преобразования нужно значение из выборки");
    return StandardNormal::quantile(ranks_[static_cast<std::size_t>(it - values_.begin())]);
}

double ScoreTransform::empirical_value(double score) const {
    if (values_.size() == 1) {
        return values_.front();
    }
    const double p = StandardNormal::cdf(score);
    const auto it = std::lower_bound(ranks_.begin(), ranks_.end(), p);
    const auto i = static_cast<std::size_t>(it - ranks_.begin());
    const double start = i ? ranks_[i - 1] : 0.;
    const double end = i < ranks_.size() ? ranks_[i] : 1.;
    const double left = i ? values_[i - 1] : lower;
    const double right = i < values_.size() ? values_[i] : upper;
    // Φ(Φ⁻¹(p)) может отличаться от ранга на несколько единиц округления.
    // Вблизи узла проверяем сам балл, чтобы не переносить эту ошибку на
    // интервал между сильно различающимися значениями выборки.
    const auto at_rank = [p, score](double rank) {
        constexpr double margin = 64. * std::numeric_limits<double>::epsilon();
        return std::abs(p - rank) <= margin && score == StandardNormal::quantile(rank);
    };
    if (i && at_rank(start)) {
        return left;
    }
    if (i < ranks_.size() && at_rank(end)) {
        return right;
    }
    const double fraction = (p - start) / (end - start);
    return std::clamp((1. - fraction) * left + fraction * right, lower, upper);
}

void ScoreTransform::prepare_truncation() {
    truncated_ = true;
    require(lower < upper, "Усечённое нормальное распределение: нижняя граница должна быть меньше верхней");
    lower_z_ = standardize(lower);
    upper_z_ = standardize(upper);
    const double width = (upper - lower) / sd_;
    if (StandardNormal::narrow(lower_z_, width)) {
        narrow_ = true;
        slope_ = (lower_z_ + width / 2.) * width;
        curvature_ = slope_ * slope_ - width * width;
        return;
    }
    const double near_z = (std::max)(lower_z_, -upper_z_);
    if (near_z >= StandardNormal::tail_cutoff && std::isfinite(near_z)) {
        tail_start_ = near_z;
        log_tail_end_ = log_tail_ratio(near_z, width);
        mass_ = -std::expm1(log_tail_end_);
        log_mass_ = std::log(mass_);
        return;
    }
    lower_tail_ = StandardNormal::cdf(lower_z_);
    upper_tail_ = StandardNormal::cdf(-upper_z_);
    mass_ = StandardNormal::probability(lower_z_, upper_z_);
    log_mass_ = mass_ > direct_probability_cutoff ? std::log(mass_)
                                                  : StandardNormal::log_probability(lower_z_, upper_z_);
    require(std::isfinite(log_mass_),
            "Нормальное распределение: не хватает точности для расчёта вероятности в заданном интервале");
}

} // namespace gaussian_surface::marginal
