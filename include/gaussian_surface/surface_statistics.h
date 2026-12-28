#pragma once

// Статистика и преобразование значений для SGS и GRFS. Достаточно стандартной библиотеки C++17.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <stdexcept>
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
constexpr double tolerance(double scale, double absolute_tolerance = 0.,
                           double relative_tolerance = roundoff) noexcept {
    return (std::max)(absolute_tolerance, relative_tolerance * scale);
}

inline bool almost_equal(double a, double b, double absolute_tolerance = 0.) noexcept {
    if (!std::isfinite(a) || !std::isfinite(b) || !std::isfinite(absolute_tolerance) ||
        absolute_tolerance < 0.) {
        return false;
    }
    const double scale = (std::max)(std::abs(a), std::abs(b));
    return std::abs(a - b) <= tolerance(scale, absolute_tolerance);
}

// При больших координатах допуск всё равно ограничен малой долей шага.
inline double coordinate_tolerance(double first, double last, double step) noexcept {
    constexpr double max_step_fraction = 1.e-7;
    const double scale = (std::max)({std::abs(first), std::abs(last), step});
    return (std::min)(step * max_step_fraction, tolerance(scale));
}

} // namespace gaussian_surface::precision

namespace gaussian_surface::marginal {

// ────────────────────────────────────────────────────────────────────────
// 1. Тип распределения и проверка настроек
// ────────────────────────────────────────────────────────────────────────

// В режиме gaussian масштаб задаётся ковариацией. В normal среднее и стандартное
// отклонение заданы или оценены по данным. В empirical используем ранги наблюдений.
// При наличии тренда распределение и границы относятся к отклонениям от него.
enum class Distribution { gaussian, empirical, normal };

// Все величины в единицах свойства. Разброс рассчитан с делителем N.
struct Statistics {
    double mean = 0.;
    double standard_deviation = 0.;
    double minimum = 0.;
    double maximum = 0.;
};

inline void require(bool valid, const char* message) {
    if (!valid) {
        throw std::invalid_argument(message);
    }
}

template <class Options> inline void validate(const Options& options) {
    require(options.distribution == Distribution::gaussian || options.distribution == Distribution::normal ||
                options.distribution == Distribution::empirical,
            "Распределение: неизвестный режим distribution");
    require(options.distribution != Distribution::gaussian || (!options.minimum && !options.maximum),
            "Распределение: границы minimum и maximum требуют режима normal или empirical");
}

template <class Options> inline void validate_simulation_options(const Options& options) {
    validate(options);
    require(!options.minimum_relative || options.minimum,
            "Распределение: для minimum_relative требуется граница minimum");
    require(!options.maximum_relative || options.maximum,
            "Распределение: для maximum_relative требуется граница maximum");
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
    void add(long double value) noexcept {
        const auto next = sum_ + value;
        correction_ += std::abs(sum_) >= std::abs(value) ? (sum_ - next) + value : (value - next) + sum_;
        sum_ = next;
    }

    long double value() const noexcept { return sum_ + correction_; }
};
} // namespace detail

template <class Range, class ValueOf>
inline long double compensated_mean(const Range& data, ValueOf value_of) {
    require(!data.empty(), "Статистика: для расчёта среднего нужны наблюдения");
    const auto count = static_cast<long double>(data.size());
    // Если диапазон long double мал, масштабируем всю выборку при угрозе переполнения.
    int shift = 0;
    if constexpr (std::numeric_limits<long double>::max_exponent <=
                  std::numeric_limits<double>::max_exponent + std::numeric_limits<std::size_t>::digits) {
        const auto limit = (std::numeric_limits<long double>::max)() / count;
        for (const auto& item : data) {
            if (std::abs(value_of(item)) >= limit) {
                std::frexp(static_cast<double>(count), &shift);
                break;
            }
        }
    }
    const auto scale = std::ldexp(1., -shift);
    detail::CompensatedSum sum;
    for (const auto& item : data) {
        sum.add(static_cast<long double>(value_of(item)) * scale);
    }
    return (sum.value() / count) / scale;
}

// Два прохода для выбора опоры и среднего, третий для разброса. O(N) времени, O(1) памяти.
Statistics statistics(const std::vector<double>& data);

// Коэффициент Пирсона для двух свойств в одних точках. На константах он не определён.
double correlation(const std::vector<double>& x, const std::vector<double>& y);

// ────────────────────────────────────────────────────────────────────────
// 3. Стандартное нормальное распределение (среднее 0, разброс 1)
// ────────────────────────────────────────────────────────────────────────

class StandardNormal {
    static constexpr double log_sqrt_two_pi = 0.9189385332046727; // ln(√(2π))

public:
    // На таком интервале можно разложить плотность около середины до второй степени.
    static bool narrow(double lo, double width) noexcept;

    // Вероятность того, что случайное значение не превысит z.
    static double cdf(double z);

    // Квантиль — значение z для заданной вероятности p.
    // Приближения и коэффициенты Стивена Мошье (Cephes, ndtri).
    // https://netlib.org/cephes/doubldoc.html#ndtri
    static double quantile(double p);
    static double log_cdf(double z);

    // Обратная функция для log_cdf. На входе ln(p), на выходе обычный квантиль.
    static double log_quantile(double log_p);

    // Для положительных границ используем симметрию, чтобы не вычитать два числа около 1.
    static double probability(double lo, double hi);
    static double log_probability(double lo, double hi);

private:
    friend class ScoreTransform;
    static constexpr double tail_cutoff = 35.;

    // ln(x Φ(−x) / φ(x)) для x ≥ 35. Первый отброшенный член ≤ 4 × 10⁻¹⁷.
    static double log_tail_factor(double x);

    template <std::size_t N> static double polynomial(double x, const double (&coefficients)[N]);

    // В центре распределения считаем поправку к линейной функции от p − 1/2.
    static double central_quantile(double p);
    static double tail_correction(double z);
};

// ────────────────────────────────────────────────────────────────────────
// 4. Перевод значений в стандартную нормальную шкалу и обратно
// ────────────────────────────────────────────────────────────────────────

// После подготовки forward и inverse не меняют состояние. Ими можно пользоваться
// одновременно в нескольких потоках, если границы lower и upper не изменяются.
class ScoreTransform {
    // ln(10⁻²⁹⁰) ≈ −668. Переходим к логарифмам до порога −680 в log_quantile,
    // чтобы сохранить точность при умножении малых вероятностей.
    static constexpr double direct_probability_cutoff = 1.e-290;

    std::vector<double> values_;
    std::vector<double> ranks_;
    double mean_ = 0.;
    double mean_correction_ = 0.;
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
    // В далёком хвосте масса нормирована на вероятность за ближней границей.
    double tail_start_ = 0.;
    double log_tail_end_ = 0.;
    double slope_ = 0.;
    double curvature_ = 0.;

public:
    double lower = -std::numeric_limits<double>::infinity();
    double upper = std::numeric_limits<double>::infinity();

    template <class Options> ScoreTransform(const Options& opt, const std::vector<double>& data) {
        std::vector<double> adjusted;
        prepare(Settings(opt), data, {}, adjusted);
    }

    // Возвращаем уточнённые остатки в исходном порядке для кригинга и привязки точек.
    template <class Options>
    ScoreTransform(const Options& opt, std::vector<double>& data, const std::vector<double>& errors) {
        prepare(Settings(opt), data, errors, data);
    }

    std::optional<double> constant() const noexcept;
    double forward(double value) const;
    double inverse(double score) const;

private:
    // SGS задаёт среднее числом, GRFS допускает отсутствие среднего.
    struct Settings {
        Distribution distribution;
        std::optional<double> mean;
        double standard_deviation;
        bool estimate_normal;
        std::optional<double> minimum, maximum;
        bool minimum_relative, maximum_relative;

        template <class Options>
        explicit Settings(const Options& opt)
            : distribution(opt.distribution), mean(opt.mean), standard_deviation(opt.standard_deviation),
              estimate_normal(opt.estimate_normal), minimum(opt.minimum), maximum(opt.maximum),
              minimum_relative(opt.minimum_relative), maximum_relative(opt.maximum_relative) {}
    };
    void prepare(const Settings& opt, const std::vector<double>& input, const std::vector<double>& errors,
                 std::vector<double>& adjusted);

    // Если |x - μ| не помещается в double, противоположные знаки исключают
    // потерю значащих цифр при делении каждого слагаемого на σ отдельно.
    double standardize(double value) const noexcept;
    double restore(double score) const noexcept;

    // На узком интервале считаем долю t от ширины, чтобы не вычитать почти равные вероятности.
    // Интеграл квадратичного приближения плотности даёт P(t) = t + поправка.
    double probability_offset(double t, bool right) const;

    // ln(Φ(−a−v) / Φ(−a)), a ≥ 35. Храним расстояние v от ближнего
    // края отдельно. Сами числа a и a+v могут совпасть после округления.
    static double log_tail_ratio(double a, double v);
    double tail_value(double score) const;
    double tail_score(double value) const;
    double truncated_score(double value) const;

    // ln(exp(x) + exp(y)) без потери обеих малых вероятностей.
    static double log_sum(double x, double y);
    static double finite_bound(double value);

    // Относительная граница расширяет весь исходный диапазон на заданный процент.
    static double relative_bound(double percent, bool low, const Statistics& stats);

    Statistics normalize_samples(const std::vector<double>& data, const std::vector<double>& errors,
                                 std::vector<double>& adjusted);

    // Для одинаковых значений берём середину занятого ими интервала вероятностей.
    void prepare_ranks(const std::vector<double>& data, const std::vector<double>& errors,
                       std::vector<double>& adjusted);
    double empirical_score(double value) const;
    double empirical_value(double score) const;
    void prepare_truncation();
};

} // namespace gaussian_surface::marginal
