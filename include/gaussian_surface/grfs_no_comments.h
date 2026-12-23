#ifndef GAUSSIAN_SURFACE_SURFACE_GRFS_H
#define GAUSSIAN_SURFACE_SURFACE_GRFS_H

// Моделирование поверхности на прямоугольной сетке.
// Сначала строим случайное поле, затем подгоняем карту к контрольным точкам.
// Для повторного расчёта вызовите generate с другим начальным числом.

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

// Этот блок общий с sgs_no_comments.h. Сохраняйте одинаковый код в обоих заголовках.
#ifndef GAUSSIAN_SURFACE_DISTRIBUTION_H
#define GAUSSIAN_SURFACE_DISTRIBUTION_H

namespace gaussian_surface::marginal {

// Способ задать распределение значений.
// По порядку — исходная шкала, распределение по данным, заданная нормальная кривая.
enum class Distribution { gaussian, empirical, normal };

// Сводка по известным значениям.
struct Statistics {
    double mean, standard_deviation, minimum, maximum; // Среднее, стандартное отклонение и границы выборки.
};

// Если условие valid нарушено, сообщаем причину из message.
inline void require(bool valid, const char* message) {
    if (!valid) throw std::invalid_argument(message);
}

// Проверяет выбранный в options режим и допустимость границ.
template<class Options>
inline void validate(const Options& options) {
    require(options.distribution == Distribution::gaussian ||
            options.distribution == Distribution::normal || options.distribution == Distribution::empirical,
            "Distribution: invalid distribution");
    require(options.distribution != Distribution::gaussian || (!options.minimum && !options.maximum),
            "Distribution: distribution bounds require normal or empirical mode");
}

// Считает среднее и разброс по выборке data.
inline Statistics statistics(const std::vector<double>& data) {
    require(!data.empty(), "Distribution: estimating a distribution requires control points");
    const auto ends = std::minmax_element(data.begin(), data.end()); // Крайние значения выборки.
    // Отклонения от первого значения складываем так, чтобы сохранить мелкие различия.
    long double sum = 0;
    // Каждое z — одно наблюдение.
    for (double z : data)
        sum += static_cast<long double>(z) - data.front();
    const long double mean = data.front() + sum / data.size(); // Среднее в исходной шкале.
    long double norm = 0;                                      // Корень из суммы квадратов отклонений.
    // Добавляем отклонение каждого значения z без возведения больших чисел в квадрат.
    for (double z : data)
        norm = std::hypot(norm, z - mean);
    // Стандартное отклонение по всей выборке.
    const double sd = static_cast<double>(norm / std::sqrt(static_cast<long double>(data.size())));
    require(std::isfinite(mean) && std::isfinite(sd), "Distribution: statistics overflow");
    return {static_cast<double>(mean), sd, *ends.first, *ends.second};
}

// По парам значений x и y оценивает, насколько согласованно меняются две карты.
inline double correlation(const std::vector<double>& x, const std::vector<double>& y) {
    require(x.size() == y.size() && x.size() >= 2, "Correlation requires at least two paired observations");
    long double mx = 0., my = 0.; // Средние по двум картам со сдвигом от первой пары.
    // Индекс i связывает измерения в одной ячейке.
    for (std::size_t i = 0; i < x.size(); ++i) {
        mx += static_cast<long double>(x[i]) - x.front();
        my += static_cast<long double>(y[i]) - y.front();
    }
    mx /= x.size();
    my /= x.size();
    long double xx = 0., yy = 0., xy = 0.; // Суммы квадратов по каждой карте и сумма произведений.
    // Для каждой пары i находим отклонения от средних.
    for (std::size_t i = 0; i < x.size(); ++i) {
        const auto dx = static_cast<long double>(x[i]) - x.front() - mx; // Отклонение на первой карте.
        const auto dy = static_cast<long double>(y[i]) - y.front() - my; // Отклонение на второй карте.
        xx += dx*dx;
        yy += dy*dy;
        xy += dx*dy;
    }
    require(xx > 0. && yy > 0., "Correlation requires variation in both paired variables");
    // Коэффициент связи карт от −1 до 1.
    const double rho = static_cast<double>(xy / (std::sqrt(xx) * std::sqrt(yy)));
    require(std::isfinite(rho), "Correlation overflow");
    return std::clamp(rho, -1., 1.);
}

// Переводит данные в шкалу со средним 0 и разбросом 1, а затем обратно.
class ScoreTransform {
    std::vector<double> values_, ranks_;         // Различные значения и их доли на накопленной шкале.
    double mean_ = 0., sd_ = 1.;                 // Среднее и стандартное отклонение исходных данных.
    double cdf_start_ = 0., mass_ = 1.;          // Вероятность ниже границы и доля внутри границ.
    bool reflected_ = false, truncated_ = false; // Отражаем ли шкалу и ограничен ли диапазон.

    // Вероятность получить значение не выше z при стандартном нормальном распределении.
    static double cdf(double z) { return 0.5 * std::erfc(-z / std::sqrt(2.)); }

    // Находит значение, ниже которого лежит доля p распределения.
    static double quantile(double p) {
        if (p == 0.5) return 0.;
        const double tail = p < 0.5 ? p : 1. - p; // Меньшая доля с края кривой для точного расчёта.
        double a = -39., b = 0.; // Границы поиска в левой половине кривой.
        // На каждом шаге i вдвое сужаем диапазон.
        for (int i = 0; i < 56; ++i) {
            const double mid = (a+b)*0.5; // Середина текущего интервала.
            if (cdf(mid) < tail) a = mid;
            else b = mid;
        }
        return p < 0.5 ? a : -a;
    }

    // Возвращает значение между a и b на доле пути t.
    static double blend(double a, double b, double t) {
        return (1.-t)*a + t*b;
    }

public:
    double lower = -std::numeric_limits<double>::infinity(); // Нижний предел результата.
    double upper = std::numeric_limits<double>::infinity();  // Верхний предел результата.

    // По настройкам opt и наблюдениям data готовит преобразование для всей карты.
    template<class Options>
    ScoreTransform(const Options& opt, std::vector<double> data) {
        const bool empirical = opt.distribution == Distribution::empirical; // Строим кривую по данным.
        // Хотя бы один предел задан в процентах от размаха данных.
        const bool relative = (opt.minimum && opt.minimum_relative) || (opt.maximum && opt.maximum_relative);
        Statistics stats{}; // Характеристики выборки для расчёта границ и разброса.
        if (empirical || relative || opt.estimate_normal) stats = statistics(data);
        // Переводит границу value в единицы данных. Флаг percent задаёт проценты, low выбирает нижний край.
        const auto bound = [&](double value, bool percent, bool low) {
            if (percent) {
                require(value >= 0., "Distribution: relative expansion must be nonnegative");
                // На сколько расширить диапазон.
                const double margin = (stats.maximum - stats.minimum) * (value / 100.);
                value = low ? stats.minimum - margin : stats.maximum + margin;
            }
            require(std::isfinite(value), "Distribution: invalid distribution bound");
            return value;
        };
        if (opt.minimum) lower = bound(*opt.minimum, opt.minimum_relative, true);
        else if (empirical) lower = stats.minimum;
        if (opt.maximum) upper = bound(*opt.maximum, opt.maximum_relative, false);
        else if (empirical) upper = stats.maximum;
        require(lower <= upper, "Distribution: reversed distribution bounds");
        // Каждое наблюдение z должно помещаться в выбранный диапазон.
        for (double z : data)
            require(z >= lower && z <= upper, "Distribution: observation outside distribution bounds");

        if (empirical) {
            std::sort(data.begin(), data.end());
            // Индекс i указывает на первое из одинаковых значений.
            for (std::size_t i = 0; i < data.size();) {
                std::size_t j = i+1; // Конец группы одинаковых значений, не включая j.
                while (j < data.size() && data[j] == data[i]) ++j;
                values_.push_back(data[i]);
                // Всем повторам даём одно место в середине группы.
                ranks_.push_back((static_cast<double>(i) + static_cast<double>(j)) / (2.*data.size()));
                i = j;
            }
            return;
        }

        mean_ = opt.estimate_normal ? stats.mean : std::optional<double>(opt.mean).value_or(0.);
        sd_ = opt.estimate_normal ? stats.standard_deviation : opt.standard_deviation;
        require(std::isfinite(sd_) && sd_ >= 0., "Distribution: invalid standard deviation");
        if (sd_ == 0.) {
            require(mean_ >= lower && mean_ <= upper, "Distribution: constant mean outside bounds");
            // При нулевом разбросе каждое наблюдение z должно совпадать со средним.
            for (double z : data)
                require(z == mean_, "Distribution: zero deviation conflicts with controls");
            return;
        }
        truncated_ = opt.minimum || opt.maximum;
        if (!truncated_) return;
        require(lower < upper, "Distribution: truncated normal requires a nonempty interval");
        // Правую часть кривой отражаем влево, чтобы сохранить точность при вычитании.
        reflected_ = lower > mean_;
        const double a = (lower-mean_)/sd_, b = (upper-mean_)/sd_; // Границы в единицах стандартного отклонения.
        cdf_start_ = cdf(reflected_ ? -b : a);
        mass_ = cdf(reflected_ ? -a : b) - cdf_start_;
        require(mass_ > 0., "Distribution: unresolved truncated normal probability");
    }

    // Переводит наблюдение z в рабочую шкалу для расчёта.
    double forward(double z) const {
        if (!values_.empty()) {
            // Строка таблицы с этим наблюдением.
            const auto it = std::lower_bound(values_.begin(), values_.end(), z);
            require(it != values_.end() && *it == z, "Distribution: empirical score requires a sample value");
            return quantile(ranks_[static_cast<std::size_t>(it - values_.begin())]);
        }
        if (sd_ == 0.) return 0.;
        const double score = (z - mean_) / sd_; // Расстояние от среднего в единицах разброса.
        if (!truncated_) return score;
        // Доля выбранного интервала до наблюдения.
        const double p = (cdf(reflected_ ? -score : score) - cdf_start_) / mass_;
        const double q = quantile(std::clamp(p, 1.e-15, 1.-1.e-15)); // Конечная оценка даже на краю интервала.
        return reflected_ ? -q : q;
    }

    // Возвращает рассчитанное значение score в исходную шкалу данных.
    double inverse(double score) const {
        if (!values_.empty()) {
            if (values_.size() == 1) return values_.front();
            const double p = cdf(score); // Доля значений ниже расчётного.
            // Индекс правой границы интервала в таблице.
            const auto i = static_cast<std::size_t>(std::lower_bound(ranks_.begin(), ranks_.end(), p) - ranks_.begin());
            const double a = i ? ranks_[i-1] : 0.; // Левая граница доли.
            const double b = i < ranks_.size() ? ranks_[i] : 1.; // Правая граница доли.
            return std::clamp(blend(i ? values_[i-1] : lower, i < values_.size() ? values_[i] : upper,
                                    (p-a)/(b-a)), lower, upper);
        }
        if (!truncated_) return mean_ + sd_*score;
        // Доля под полной кривой с учётом отсечения.
        const double p = cdf_start_ + mass_*cdf(reflected_ ? -score : score);
        const double q = quantile(p); // Положение на полной кривой.
        return std::clamp(mean_ + sd_*(reflected_ ? -q : q), lower, upper);
    }
};

}

#endif

namespace surface_grfs {

// Прямоугольная сетка. Значения идут слева направо, начиная с нижнего ряда.
struct Grid {
    std::size_t nx, ny;    // Число узлов по осям X и Y.
    double x0, y0, dx, dy; // Координаты первого узла и шаги по двум осям.
};

// Контрольная точка с известной отметкой.
struct Point {
    double x, y;  // Координаты места измерения.
    double value; // Измеренная отметка.
};

// Форма кривой связи — сферическая, экспоненциальная, гауссовская или Матерна с параметром 3/2.
enum class Kernel { spherical, exponential, gaussian, matern32 };

// Одна составляющая пространственной связи.
struct Structure {
    Kernel kernel;                   // Как убывает связь при удалении от точки.
    double partial_sill;             // Вклад кривой в общую дисперсию.
    double major_range, minor_range; // Дальности по двум осям в единицах карты.
    double azimuth_deg = 0;          // Угол главной оси от севера по часовой стрелке, в градусах.
};

// Модель связи между узлами.
struct Covariance {
    double nugget = 0; // Независимая часть дисперсии в каждом узле.
    std::vector<Structure> structures{{Kernel::spherical, 1, 1, 1, 0}}; // Кривые, вклады которых складываются.
};

// Простой кригинг использует заданное среднее, обычный оценивает его по данным.
enum class Kriging { simple, ordinary };

// Учитывать все точки сразу или выбирать ближайшие для каждого узла.
enum class SearchMode { global, local };

using gaussian_surface::marginal::Distribution;
using gaussian_surface::marginal::Statistics;

// Настройки построения поверхности.
struct Options {
    // Без базы в исходной шкале берём среднее опор. Если их нет, используем ноль.
    std::optional<double> mean; // Заданное среднее поля или нормального распределения.

    std::size_t fft_threads = 1;                        // Сколько потоков можно занять преобразованием Фурье.
    std::size_t max_embedding_nodes = 16 * 1024 * 1024; // Предел числа узлов с учётом расширения сетки.
    std::size_t max_control_points = 2048;              // Предел числа разных мест измерения.
    Kriging kriging = Kriging::simple;                  // Как оценивать поправку по точкам.
    SearchMode search_mode = SearchMode::global;        // Где искать точки для поправки.
    std::size_t max_neighbors = 12;                     // Сколько ближайших точек взять при местном поиске.
    bool approximate_search = false;                   // Допустить до 10 % погрешности по расстоянию.

    // Множитель отступа для преобразования Фурье. Ноль оставляет исходный размер, единица включает автоподбор.
    double simulation_extent_factor = 1.;

    Distribution distribution = Distribution::gaussian;      // Как задать распределение данных.
    double standard_deviation = 1.;                          // Стандартное отклонение для нормальной кривой.
    bool estimate_normal = false;                            // Оценить среднее и разброс по точкам.
    std::optional<double> minimum, maximum;                  // Нижняя и верхняя границы распределения.
    bool minimum_relative = false, maximum_relative = false; // Заданы ли границы в процентах от размаха.

    bool colocated_cokriging = false;     // Учитывать вторую карту в тех же узлах.
    double correlation_coefficient = 0.8; // Сила и знак связи двух карт.
    bool estimate_correlation = false;    // Оценить связь по общим точкам.
};

// Сведения о подготовленной сетке и способе внесения поправок.
struct PreparationInfo {
    std::size_t embedding_nx, embedding_ny, control_points; // Размеры рабочей сетки и число разных опор.
    bool compact_correction; // Поправка по таблице вокруг опор вместо повторного преобразования Фурье.
};

namespace detail {

using gaussian_surface::marginal::ScoreTransform;
using gaussian_surface::marginal::statistics;

// Общая проверка входных данных с сообщением о причине ошибки.
using gaussian_surface::marginal::require;

// Проверяет сетку grid и настройки options до выделения памяти.
inline Grid validate_grid(Grid grid, const Options& options) {
    require(options.fft_threads > 0 && options.max_embedding_nodes > 0,
            "GRFS FFT thread count and embedding limit must be positive");
    gaussian_surface::marginal::validate(options);
    require(!options.mean || std::isfinite(*options.mean), "GRFS invalid mean");
    require(options.kriging == Kriging::simple || options.kriging == Kriging::ordinary,
            "GRFS invalid kriging type");
    require(options.search_mode == SearchMode::global || options.search_mode == SearchMode::local,
            "GRFS invalid search mode");
    require(options.max_neighbors > 0, "GRFS max_neighbors must be positive");
    require(std::isfinite(options.simulation_extent_factor) && options.simulation_extent_factor >= 0,
            "GRFS simulation_extent_factor must be finite and nonnegative");
    // Проверяет ось по числу узлов n, первой координате first и шагу step.
    auto check_axis = [](std::size_t n, double first, double step) {
        require(n > 0 && n < static_cast<std::size_t>((std::numeric_limits<std::ptrdiff_t>::max)()) / 4 &&
                static_cast<double>(n - 1) < 0x1p52, "GRFS invalid grid dimensions");
        require(std::isfinite(first) && std::isfinite(step) && step > 0, "GRFS invalid grid geometry");
        const double extent = static_cast<double>(n - 1) * step; // Расстояние между крайними узлами.
        const double last = std::fma(static_cast<double>(n - 1), step, first); // Координата последнего узла.
        require(std::isfinite(extent) && std::isfinite(last), "GRFS grid extent overflow");
        if (n > 1) {
            // Крупнейшая по модулю координата определяет точность, с которой различимы узлы.
            const double magnitude = (std::max)(std::abs(first), std::abs(last));
            require(last > first && step >= magnitude - std::nextafter(magnitude, 0.),
                    "GRFS adjacent nodes are unresolved in world coordinates");
        }
    };
    check_axis(grid.nx, grid.x0, grid.dx);
    check_axis(grid.ny, grid.y0, grid.dy);
    if (grid.nx > options.max_embedding_nodes / grid.ny)
        throw std::length_error("GRFS grid exceeds embedding limit");
    return grid;
}

// Подготовленная модель. Внутри расчёта полная дисперсия принята за единицу.
class Model {
    // Одна кривая с заранее вычисленным поворотом осей.
    struct Term {
        Structure spec; // Форма, доля дисперсии и дальности кривой.
        double sine, cosine; // Синус и косинус азимута для поворота смещения.
    };
    double dx_, dy_, sill_;                   // Два шага сетки и полная дисперсия в исходной шкале.
    std::vector<Term> terms_;                 // Кривые с ненулевым вкладом.
    std::size_t radius_x_ = 0, radius_y_ = 0; // Радиусы влияния в шагах по X и Y.
    bool compact_ = true;                     // За пределами радиусов связь точно равна нулю.

    // Переводит длину extent в целое число шагов spacing с округлением вверх.
    static std::size_t support_steps(double extent, double spacing) {
        const double steps = std::ceil(extent / spacing); // Число шагов до проверки предела.
        // Безопасный предел для дальнейшего расширения сетки.
        constexpr auto cap = (std::numeric_limits<std::ptrdiff_t>::max)() / 4;
        if (!(steps < static_cast<double>(cap))) return static_cast<std::size_t>(cap);
        return static_cast<std::size_t>(steps);
    }
public:
    // Готовит модель covariance для расстояний между узлами grid.
    Model(const Grid& grid, const Covariance& covariance)
        : dx_(grid.dx), dy_(grid.dy), sill_(covariance.nugget) {
        require(std::isfinite(sill_) && sill_ >= 0, "GRFS invalid nugget");
        // Проверяем параметры каждой кривой s, включая кривые с нулевым вкладом.
        for (const auto& s : covariance.structures) {
            require(std::isfinite(s.partial_sill) && s.partial_sill >= 0 &&
                    std::isfinite(s.major_range) && s.major_range > 0 &&
                    std::isfinite(s.minor_range) && s.minor_range > 0 &&
                    std::isfinite(s.azimuth_deg), "GRFS invalid covariance structure");
            require(s.kernel == Kernel::spherical || s.kernel == Kernel::exponential ||
                    s.kernel == Kernel::gaussian || s.kernel == Kernel::matern32, "GRFS unknown kernel");
            if (s.partial_sill == 0) continue;
            // Азимут в радианах в пределах одного оборота.
            const double angle = std::remainder(s.azimuth_deg, 360.) * 0.01745329251994329577;
            // Синус и косинус для проекции на оси сетки.
            const double sine = std::sin(angle), cosine = std::cos(angle);
            terms_.push_back({s, sine, cosine});
            sill_ += s.partial_sill;
            // Находим, как далеко влияет повёрнутая кривая по горизонтали и вертикали.
            radius_x_ = (std::max)(radius_x_, support_steps(
                std::hypot(s.major_range * sine, s.minor_range * cosine), dx_));
            radius_y_ = (std::max)(radius_y_, support_steps(
                std::hypot(s.major_range * cosine, s.minor_range * sine), dy_));
            if (s.kernel != Kernel::spherical) compact_ = false;
        }
        require(std::isfinite(sill_) && sill_ > 0, "GRFS total sill must be finite and positive");
        // Для каждой кривой t переводим вклад в долю общей дисперсии.
        for (auto& t : terms_)
            t.spec.partial_sill /= sill_;
    }

    // Возвращает полную дисперсию в квадрате единиц высоты.
    double sill() const { return sill_; }

    // Показывает, можно ли ограничить поправку окрестностью опор.
    bool compact() const { return compact_; }

    // Радиус влияния в столбцах сетки.
    std::size_t radius_x() const { return radius_x_; }

    // Радиус влияния в рядах сетки.
    std::size_t radius_y() const { return radius_y_; }

    // Считает корреляцию для сдвигов hx и hy в шагах сетки.
    double correlation(std::ptrdiff_t hx, std::ptrdiff_t hy) const {
        if (hx == 0 && hy == 0) return 1.;
        // Смещения по X и Y в единицах карты.
        const double x = static_cast<double>(hx) * dx_, y = static_cast<double>(hy) * dy_;
        if (!std::isfinite(x) || !std::isfinite(y))
            throw std::overflow_error("GRFS embedding lag overflow");
        double result = 0.; // Сумма вкладов всех кривых.
        // Для каждой кривой t переводим смещение в её собственные оси.
        for (const auto& t : terms_) {
            // Смещение вдоль главной оси в долях дальности.
            const double a = (t.sine * x + t.cosine * y) / t.spec.major_range;
            // Смещение поперёк главной оси в долях дальности.
            const double b = (t.cosine * x - t.sine * y) / t.spec.minor_range;
            const double r2 = a*a + b*b; // Квадрат расстояния после поворота и изменения масштаба.
            if (std::isnan(r2)) throw std::overflow_error("GRFS rotated lag overflow");
            // Множитель для снижения связи до 5 % на заданной дальности.
            constexpr double log20 = 2.9957322735539909934;
            double rho; // Связь по одной кривой до умножения на её долю.
            switch (t.spec.kernel) {
                case Kernel::spherical: {
                    if (r2 >= 1.) continue;
                    const double r = std::sqrt(r2); // Расстояние внутри сферической модели.
                    rho = (1.-r) * (1.-r) * (1.+0.5*r);
                    break;
                }
                case Kernel::exponential: rho = std::exp(-log20 * std::sqrt(r2)); break;
                case Kernel::gaussian: rho = std::exp(-log20 * r2); break;
                case Kernel::matern32: {
                    // Расстояние в масштабе кривой Матерна. При единичной дальности связь равна 5 %.
                    const double v = 4.743864518390578 * std::sqrt(r2);
                    rho = std::isfinite(v) ? (1.+v) * std::exp(-v) : 0.;
                    break;
                }
                default: throw std::logic_error("GRFS unknown kernel");
            }
            result += t.spec.partial_sill * rho;
        }
        return result;
    }
};

// Узел, участвующий в вычислении отметки между узлами.
struct SupportNode {
    std::size_t x, y;  // Столбец и ряд узла.
    std::size_t index; // Позиция в плоском массиве карты.
    double weight;     // Доля узла в отметке контрольной точки.
};

// Связь измерения с узлами сетки. В точке между узлами участвуют до четырёх отметок.
struct Constraint {
    double target, x, y;                // Измеренная отметка и координаты точки на карте.
    std::array<SupportNode, 4> nodes{}; // Соседние узлы и их веса.
    std::size_t count = 0;              // Сколько узлов имеют ненулевой вес.
    // Вычисляет отметку карты field в координатах измерения.
    double evaluate(const std::vector<double>& field) const {
        double z = 0; // Взвешенная сумма отметок узлов.
        // Индекс i перебирает только узлы, влияющие на точку.
        for (std::size_t i = 0; i < count; ++i)
            z += nodes[i].weight * field[nodes[i].index];
        return z;
    }
};

// Положение точки между двумя узлами одной оси.
struct AxisLocation {
    std::size_t lo, hi; // Номера двух соседних узлов.
    double fraction;    // Доля пути от первого узла ко второму.
};

// Находит положение координаты value на оси из n узлов с началом first и шагом step.
inline AxisLocation locate(double value, double first, double step, std::size_t n) {
    const double last = std::fma(static_cast<double>(n - 1), step, first); // Координата последнего узла оси.
    require(value >= first && value <= last, "GRFS point outside grid");
    if (value == last) return {n-1, n-1, 0};
    const double pos = (value - first) / step; // Расстояние от начала в шагах сетки.
    // Ближайший узел. Сравнение в координатах карты сохраняет точное попадание в узел.
    const auto nearest = (std::min)(static_cast<std::size_t>(std::round(pos)), n-1);
    if (value == std::fma(static_cast<double>(nearest), step, first))
        return {nearest, nearest, 0};
    const auto lo = (std::min)(static_cast<std::size_t>(pos), n-2); // Индекс начала отрезка, содержащего точку.
    return {lo, lo+1, std::clamp(pos-static_cast<double>(lo), 0., 1.)};
}

// Привязывает точки points к сетке g. Предел limit относится к разным координатам.
inline std::vector<Constraint> prepare_points(const Grid& g, const std::vector<Point>& points,
                                              std::size_t limit) {
    std::map<std::pair<double,double>, double> unique; // По одной отметке для каждой пары координат.
    // Для точки p проверяем данные до поиска совпадений по координатам.
    for (const auto& p : points) {
        require(std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.value), "GRFS nonfinite observation");
        // Результат вставки показывает, встречалось ли это место раньше.
        const auto item = unique.emplace(std::make_pair(p.x,p.y), p.value);
        require(item.second || item.first->second == p.value, "GRFS conflicting colocated observations");
        if (unique.size() > limit) throw std::length_error("GRFS control point limit exceeded");
    }
    std::vector<Constraint> result; // Опоры с рассчитанными весами.
    result.reserve(unique.size());
    // Каждая запись p содержит координаты и единственную отметку.
    for (const auto& p : unique) {
        const auto x = locate(p.first.first, g.x0, g.dx, g.nx); // Положение между столбцами.
        const auto y = locate(p.first.second, g.y0, g.dy, g.ny); // Положение между рядами.
        Constraint c{p.second, p.first.first, p.first.second}; // Опора, которую дополним соседними узлами.
        // Добавляет узел из столбца i и ряда j с долей влияния weight.
        auto add = [&](std::size_t i, std::size_t j, double weight) {
            if (weight > 0) c.nodes[c.count++] = {i,j,i + j*g.nx,weight};
        };
        add(x.lo, y.lo, (1.-x.fraction)*(1.-y.fraction));
        add(x.hi, y.lo, x.fraction*(1.-y.fraction));
        add(x.lo, y.hi, (1.-x.fraction)*y.fraction);
        add(x.hi, y.hi, x.fraction*y.fraction);
        result.push_back(c);
    }
    return result;
}

// Собирает отметки точек points или их отклонения от базовой карты trend.
inline std::vector<double> quantities(const std::vector<Constraint>& points,
                                      const std::vector<double>& trend) {
    std::vector<double> data; // Выборка для оценки распределения.
    data.reserve(points.size());
    // Каждая опора p даёт одно значение независимо от числа повторов.
    for (const auto& p : points) {
        // Отметка или разность с базой в той же точке.
        const double z = trend.empty() ? p.target : p.target - p.evaluate(trend);
        require(std::isfinite(z), "GRFS nonfinite trend residual");
        data.push_back(z);
    }
    return data;
}

// План преобразования Фурье для одной строки. Таблицы можно использовать многократно.
class SurfaceFftPlan {
    // Комплексное число хранит две составляющие одной частоты.
    using Complex = std::complex<double>;
    std::vector<std::size_t> reverse_;         // Порядок перестановки элементов перед расчётом.
    std::vector<Complex> forward_roots_;       // Множители для прямого преобразования.
    std::vector<Complex> chirp_, convolution_; // Фазы и готовый спектр для строк произвольной длины.

    // Преобразует строку row на месте. Параметр Inverse выбирает обратное направление.
    template<bool Inverse>
    void apply(Complex* row) const {
        const std::size_t n = reverse_.size(); // Длина рабочей строки, равная степени двойки.
        // Позицию j меняем с парной позицией только один раз.
        for (std::size_t j = 1; j < n; ++j)
            if (j < reverse_[j]) std::swap(row[j], row[reverse_[j]]);
        // Индекс j указывает на начало очередной пары.
        for (std::size_t j = 0; j + 1 < n; j += 2) {
            const Complex a = row[j], b = row[j + 1]; // Два исходных значения для суммы и разности.
            row[j] = a + b;
            row[j + 1] = a - b;
        }
        // На каждом шаге объединяем две части длиной half.
        for (std::size_t half = 2; half < n; half *= 2) {
            const std::size_t width = 2 * half; // Длина объединённого блока.
            const std::size_t stride = n / width; // Шаг по таблице множителей.
            // Индекс block указывает на начало блока в строке.
            for (std::size_t block = 0; block < n; block += width) {
                // Позиция k одинакова для двух половин блока.
                for (std::size_t k = 0; k < half; ++k) {
                    // Множитель для данной частоты и направления преобразования.
                    const Complex w = Inverse ? std::conj(forward_roots_[k * stride])
                                              : forward_roots_[k * stride];
                    const Complex u = row[block + k]; // Значение из первой половины.
                    // Значение из второй половины после поворота фазы.
                    const Complex v = row[block + half + k] * w;
                    row[block + k] = u + v;
                    row[block + half + k] = u - v;
                }
            }
        }
    }

public:
    // Готовит таблицы для строки длиной length.
    void reset(std::size_t length) {
        chirp_.clear();
        convolution_.clear();
        std::size_t n = length; // Длина рабочего буфера для быстрого преобразования.
        // Для длины, отличной от степени двойки, используем свёртку без изменения периода карты.
        if (length & (length - 1)) {
            n = 1;
            while (n < 2 * length - 1) {
                if (n > convolution_.max_size() / 2)
                    throw std::length_error("GRFS FFT work buffer overflow");
                n *= 2;
            }
        }
        reverse_.resize(n);
        reverse_[0] = 0;
        // Для позиции i заранее вычисляем индекс с обратным порядком битов.
        for (std::size_t i = 1; i < n; ++i)
            reverse_[i] = (reverse_[i / 2] >> 1) + ((i & 1) ? n / 2 : 0);
        forward_roots_.resize(n / 2);
        constexpr double tau = 6.283185307179586476925286766559; // Полный оборот в радианах.
        // Индекс i задаёт частоту в первой половине спектра.
        for (std::size_t i = 0; i < n / 2; ++i) {
            // Угол поворота для этой частоты.
            const double phase = -tau * static_cast<double>(i) / static_cast<double>(n);
            forward_roots_[i] = {std::cos(phase), std::sin(phase)};
        }
        if (n == length) return;
        chirp_.resize(length);
        convolution_.resize(n);
        std::size_t square = 0; // Квадрат индекса по модулю удвоенной длины.
        // По номеру i вычисляем поворот до и после свёртки.
        for (std::size_t i = 0; i < length; ++i) {
            // Угол поворота для текущего элемента строки.
            const double phase = -0.5 * tau * static_cast<double>(square) / static_cast<double>(length);
            chirp_[i] = {std::cos(phase), std::sin(phase)};
            convolution_[i] = std::conj(chirp_[i]);
            if (i) convolution_[n-i] = convolution_[i];
            square = (square + 2*i + 1) % (2*length);
        }
        apply<false>(convolution_.data());
        // Заранее делим каждый коэффициент v на длину, чтобы не повторять деление для каждой строки.
        for (auto& v : convolution_)
            v /= static_cast<double>(n);
    }

    // Возвращает размер временного буфера для одной строки.
    std::size_t workspace() const { return convolution_.size(); }

    // Преобразует строку row с буфером scratch. Флаг inverse задаёт обратный ход.
    void transform(Complex* row, bool inverse, std::vector<Complex>& scratch) const {
        if (chirp_.empty()) {
            if (inverse) apply<true>(row);
            else apply<false>(row);
            return;
        }
        std::fill(scratch.begin(), scratch.end(), Complex{});
        // Умножаем элемент i на его фазовый множитель перед свёрткой.
        for (std::size_t i = 0; i < chirp_.size(); ++i)
            scratch[i] = chirp_[i] * (inverse ? std::conj(row[i]) : row[i]);
        apply<false>(scratch.data());
        // Для каждой частоты i умножаем спектры двух последовательностей.
        for (std::size_t i = 0; i < scratch.size(); ++i)
            scratch[i] *= convolution_[i];
        apply<true>(scratch.data());
        // По индексу i возвращаем данные из буфера в исходную строку.
        for (std::size_t i = 0; i < chirp_.size(); ++i) {
            const auto v = scratch[i] * chirp_[i]; // Значение после свёртки и второго поворота фазы.
            row[i] = inverse ? std::conj(v) : v;
        }
    }
};

// Готовит спектр модели и строит по нему случайное поле на расширенной сетке.
class Spectral {
    // Одна комплексная составляющая спектра.
    using Complex = std::complex<double>;
    // Память для карты или спектра на каждом этапе преобразования.
    using Buffer = std::vector<Complex>;
    std::size_t grid_x_, grid_y_;    // Ширина и высота результата.
    std::size_t mx_, my_;            // Ширина и высота с добавленными краями.
    std::size_t workers_;            // Сколько потоков можно запустить одновременно.
    SurfaceFftPlan fft_x_, fft_y_;   // Планы преобразования вдоль строк и столбцов.
    std::vector<double> amplitudes_; // Амплитуды частот для генерации поля.
    std::vector<double> kernel_;     // Корреляция по сдвигам для расчёта поправок.
    bool clipped_ = false;           // Пришлось ли обнулить отрицательные значения спектра.
    bool periodic_;                  // Запрещено ли расширять исходную сетку.

    // Подбирает размер для n узлов по радиусу radius и множителю расширения factor.
    // При конечной дальности связи compact достаточно отступить на радиус влияния.
    static std::size_t initial_length(std::size_t n, bool compact, std::size_t radius, double factor) {
        if (factor == 0 || n == 1) return n;
        const auto base = compact ? (std::min)(n - 1, radius) : n - 1; // Базовый отступ в узлах.
        const double pad = std::ceil(factor * static_cast<double>(base)); // Отступ после применения множителя.
        // Наибольший размер, при котором ещё можно хранить сдвиг со знаком.
        const auto limit = static_cast<std::size_t>((std::numeric_limits<std::ptrdiff_t>::max)());
        if (!(pad < static_cast<double>(limit - n))) throw std::length_error("GRFS embedding dimension overflow");
        const auto required = n + static_cast<std::size_t>(pad); // Минимальная длина с учётом отступа.
        std::size_t m = 1; // Ближайшая достаточная степень двойки.
        while (m < required) {
            if (m > limit / 2) throw std::length_error("GRFS radix-2 dimension overflow");
            m *= 2;
        }
        return m;
    }

    // Переводит позицию pos в сдвиг со знаком на оси длиной n.
    static std::ptrdiff_t signed_lag(std::size_t pos, std::size_t n) {
        if (pos <= n / 2) return static_cast<std::ptrdiff_t>(pos);
        return -static_cast<std::ptrdiff_t>(n - pos);
    }

    // Возвращает индекс для сдвига lag на замкнутой оси длиной n.
    static std::size_t wrap(std::ptrdiff_t lag, std::size_t n) {
        return lag < 0 ? n - static_cast<std::size_t>(-lag) : static_cast<std::size_t>(lag);
    }

    // Выбирает число потоков для count частей работы. Малые карты считаем в одном потоке.
    std::size_t batch_count(std::size_t count) const {
        return mx_ * my_ < 32768 ? 1 : (std::min)(workers_, count);
    }

    // Делит count элементов между потоками и вызывает функцию fn на каждом отрезке.
    template<class Function>
    void batches(std::size_t count, const Function& fn) const {
        const std::size_t nt = batch_count(count); // Число потоков вместе с текущим.
        if (nt <= 1) {
            fn(0, count, 0);
            return;
        }
        std::vector<std::thread> threads; // Дополнительные потоки, завершения которых нужно дождаться.
        threads.reserve(nt - 1);
        // Размер равных частей и число оставшихся элементов.
        const std::size_t base = count / nt, extra = count % nt;
        // Возвращает начало части для потока t.
        const auto start = [&](std::size_t t) { return t * base + (std::min)(t, extra); };
        try {
            // Каждый поток t обрабатывает свой отрезок, первый остаётся текущему потоку.
            for (std::size_t t = 1; t < nt; ++t)
                threads.emplace_back([&, t] { fn(start(t), start(t + 1), t); });
            fn(0, start(1), 0);
        } catch (...) {
            // При ошибке запуска дожидаемся каждого уже созданного потока thread.
            for (auto& thread : threads)
                thread.join();
            throw;
        }
        // Дожидаемся каждого потока thread до следующего этапа.
        for (auto& thread : threads)
            thread.join();
    }

    // Преобразует height строк ширины width в массиве data.
    // План plan задаёт длину, флаг inverse — направление.
    void rows(Buffer& data, std::size_t width, std::size_t height,
              const SurfaceFftPlan& plan, bool inverse) const {
        std::vector<Buffer> scratch(batch_count(height)); // Отдельная временная строка на каждый поток.
        // Подгоняем размер каждого буфера buffer под выбранный план.
        for (auto& buffer : scratch)
            buffer.resize(plan.workspace());
        // Поток worker получает строки от begin до end, не включая end.
        batches(height, [&](std::size_t begin, std::size_t end, std::size_t worker) {
            // Номер row задаёт смещение до начала строки.
            for (std::size_t row = begin; row < end; ++row)
                plan.transform(data.data() + row * width, inverse, scratch[worker]);
        });
    }

    // Меняет строки и столбцы местами при копировании из src в dst.
    // Размеры width и height относятся к исходному массиву.
    void transpose(const Buffer& src, Buffer& dst, std::size_t width, std::size_t height) const {
        constexpr std::size_t tile = 32; // Сторона блока для работы с близкими участками памяти.
        const std::size_t strips = 1 + (width - 1) / tile; // Число вертикальных полос из блоков.
        // Поток получает полосы с номерами от begin до end, не включая end.
        batches(strips, [&](std::size_t begin, std::size_t end, std::size_t) {
            // Для полосы strip ограничиваем блоки краями исходной карты.
            for (std::size_t strip = begin; strip < end; ++strip) {
                const auto x0 = strip * tile; // Первый столбец полосы.
                const auto x1 = (std::min)(x0 + tile, width); // Столбец сразу за полосой.
                // Индекс y0 задаёт первый ряд очередного блока.
                for (std::size_t y0 = 0; y0 < height; y0 += tile) {
                    const auto y1 = (std::min)(y0 + tile, height); // Первый ряд за блоком.
                    // Строка y и столбец x меняются ролями при записи.
                    for (std::size_t y = y0; y < y1; ++y)
                        for (std::size_t x = x0; x < x1; ++x)
                            dst[x * height + y] = src[y * width + x];
                }
            }
        });
    }

    // Преобразует карту data по обеим осям. Флаг inverse возвращает спектр в узлы карты.
    void transform(Buffer& data, bool inverse) const {
        if (my_ == 1) { rows(data, mx_, 1, fft_x_, inverse); return; }
        if (mx_ == 1) { rows(data, my_, 1, fft_y_, inverse); return; }
        rows(data, mx_, my_, fft_x_, inverse);
        Buffer scratch(data.size()); // Временная карта для работы со столбцами как со строками.
        transpose(data, scratch, mx_, my_);
        rows(scratch, my_, mx_, fft_y_, inverse);
        transpose(scratch, data, my_, mx_);
    }

    // Находит парную частоту для столбца x и ряда y.
    std::size_t opposite(std::size_t x, std::size_t y) const {
        return (y ? my_ - y : 0) * mx_ + (x ? mx_ - x : 0);
    }

    // Строит спектр модели model. При нехватке места запрашивает расширение сетки.
    bool build(const Model& model) {
        const std::size_t count = mx_ * my_; // Число узлов рабочей сетки.
        fft_x_.reset(mx_);
        fft_y_.reset(my_);
        Buffer freq(count); // Сначала карта корреляций, затем её спектр.
        kernel_.resize(count);
        // Для каждого ряда y определяем сдвиг от начала сетки.
        for (std::size_t y = 0; y < my_; ++y) {
            const auto hy = signed_lag(y, my_); // Сдвиг вдоль оси Y со знаком.
            // Индекс x перебирает столбцы рабочей сетки.
            for (std::size_t x = 0; x < mx_; ++x) {
                const auto hx = signed_lag(x, mx_); // Сдвиг вдоль оси X со знаком.
                double c = model.correlation(hx, hy); // Связь между узлами при этом сдвиге.
                // На половине периода два направления совпадают. Усредняем их для сохранения симметрии.
                if (2*x == mx_ || 2*y == my_)
                    c = 0.5 * (c + model.correlation(-hx, hy));
                freq[y * mx_ + x] = kernel_[y * mx_ + x] = c;
            }
        }
        transform(freq, false);
        // Пик действительной части, её минимум с учётом нуля и наибольшая мнимая часть по модулю.
        double peak = 0, smallest = 0, imaginary = 0;
        // У каждой частоты z проверяем обе части комплексного числа.
        for (const auto& z : freq) {
            if (!(std::isfinite(z.real()) && std::isfinite(z.imag())))
                throw std::runtime_error("GRFS nonfinite covariance spectrum");
            peak = (std::max)(peak, std::abs(z.real()));
            smallest = (std::min)(smallest, z.real());
            imaginary = (std::max)(imaginary, std::abs(z.imag()));
        }
        const double tolerance = 1e-12 * (std::max)(1.0, peak); // Допуск на округление с учётом масштаба спектра.
        if (imaginary > tolerance) throw std::runtime_error("GRFS covariance lost central symmetry");
        // Если размер можно менять, заметные отрицательные значения требуют расширения сетки.
        if (smallest < -tolerance && !periodic_) return false;
        amplitudes_.resize(count);
        long double sum = 0; // Сумма вкладов частот для восстановления единичной дисперсии.
        bool clipped = false; // Обнулили ли хотя бы одну частоту.
        // Ряд y и столбец x задают частоту на рабочей сетке.
        for (std::size_t y = 0; y < my_; ++y) {
            for (std::size_t x = 0; x < mx_; ++x) {
                const auto i = y * mx_ + x, j = opposite(x, y); // Индексы частоты и её пары.
                const double lambda = 0.5 * (freq[i].real() + freq[j].real()); // Средний вклад двух парных частот.
                clipped = clipped || lambda < 0;
                amplitudes_[i] = (std::max)(0.0, lambda);
                sum += amplitudes_[i];
            }
        }
        // Средняя мощность спектра задаёт дисперсию поля.
        const double variance = static_cast<double>(sum / static_cast<long double>(count));
        if (!(std::isfinite(variance) && variance > 0)) throw std::runtime_error("GRFS invalid spectral variance");
        // Находим амплитуду для каждой частоты i.
        for (std::size_t i = 0; i < count; ++i) {
            const double lambda = amplitudes_[i] / variance; // Вклад частоты после приведения дисперсии к единице.
            amplitudes_[i] = std::sqrt(lambda);
            if (clipped) freq[i] = lambda;
        }
        clipped_ = clipped;
        if (clipped) {
            // После отсечения восстанавливаем из спектра ту же связь, которую получит случайное поле.
            transform(freq, true);
            const double scale = 1.0 / static_cast<double>(count); // Поправка на размер обратного преобразования.
            // Для сдвига с индексом i берём действительную часть результата.
            for (std::size_t i = 0; i < count; ++i)
                kernel_[i] = freq[i].real() * scale;
        } else {
            // Каждую исходную корреляцию c приводим к тому же масштабу.
            for (double& c : kernel_)
                c /= variance;
        }
        return true;
    }

    // Вырезает из буфера buffer исходную область и умножает значения на scale.
    std::vector<double> crop(const Buffer& buffer, double scale) const {
        std::vector<double> result(grid_x_ * grid_y_); // Карта без добавленных краёв.
        // Ряд y и столбец x берём только в пределах исходной сетки.
        for (std::size_t y = 0; y < grid_y_; ++y)
            for (std::size_t x = 0; x < grid_x_; ++x)
                result[y * grid_x_ + x] = buffer[y * mx_ + x].real() * scale;
        return result;
    }

public:
    // Готовит спектр модели model на проверенной сетке grid с настройками opt.
    Spectral(const Grid& grid, const Model& model, const Options& opt)
        : grid_x_(grid.nx), grid_y_(grid.ny),
          mx_(initial_length(grid.nx, model.compact(), model.radius_x(), opt.simulation_extent_factor)),
          my_(initial_length(grid.ny, model.compact(), model.radius_y(), opt.simulation_extent_factor)),
          workers_(opt.fft_threads), periodic_(opt.simulation_extent_factor == 0) {
        const auto hw = std::thread::hardware_concurrency(); // Число потоков, доступных на этом компьютере.
        if (hw) workers_ = (std::min)(workers_, static_cast<std::size_t>(hw));
        // Предел узлов с учётом настроек и вместимости буфера.
        const std::size_t usable = (std::min)(opt.max_embedding_nodes, Buffer{}.max_size());
        if (mx_ > usable / my_)
            throw std::length_error("GRFS embedding exceeds max_embedding_nodes; inspect range and geometry");
        while (!build(model)) {
            // Следующая попытка потребует ровно вдвое больше узлов.
            if (mx_ > usable / my_ / 2)
                throw std::runtime_error("GRFS spectral embedding search reached max_embedding_nodes");
            // Доля ширины сетки, занятая радиусом влияния по X.
            const double xr = static_cast<double>(model.radius_x()) / static_cast<double>(mx_);
            // Доля высоты сетки, занятая радиусом влияния по Y.
            const double yr = static_cast<double>(model.radius_y()) / static_cast<double>(my_);
            // Удваиваем размер по оси, где дальность связи больше относительно длины сетки.
            if (grid_y_ == 1 || (grid_x_ > 1 && xr >= yr)) mx_ *= 2;
            else my_ *= 2;
        }
    }

    // Число столбцов рабочей сетки.
    std::size_t nx() const { return mx_; }

    // Число рядов рабочей сетки.
    std::size_t ny() const { return my_; }

    // Показывает, менялся ли спектр из-за отрицательных значений.
    bool clipped() const { return clipped_; }

    // Берёт из таблицы корреляцию при сдвиге на hx столбцов и hy рядов.
    double correlation(std::ptrdiff_t hx, std::ptrdiff_t hy) const {
        return kernel_[wrap(hy, my_) * mx_ + wrap(hx, mx_)];
    }

    // Строит поле без привязки к точкам. Число seed позволяет повторить расчёт.
    std::vector<double> sample(std::uint64_t seed) const {
        std::mt19937_64 rng(seed); // Генератор для одной реализации.
        std::normal_distribution<double> normal; // Нормальные отклонения со средним 0 и дисперсией 1.
        Buffer freq(mx_ * my_); // Случайный спектр для обратного преобразования.
        // Множитель для разделения дисперсии между двумя частями комплексного числа.
        constexpr double inv_sqrt2 = 0.70710678118654752440084436210485;
        // Ряд y и столбец x задают одну частоту.
        for (std::size_t y = 0; y < my_; ++y) {
            for (std::size_t x = 0; x < mx_; ++x) {
                const auto i = y * mx_ + x, j = opposite(x, y); // Индексы двух парных частот.
                // Каждую пару заполняем только один раз.
                if (i > j) continue;
                const double a = normal(rng) * amplitudes_[i]; // Случайная действительная составляющая.
                if (i == j) {
                    freq[i] = a;
                } else {
                    const double b = normal(rng) * amplitudes_[i]; // Случайная мнимая составляющая.
                    freq[i] = Complex(a * inv_sqrt2, b * inv_sqrt2);
                    freq[j] = std::conj(freq[i]);
                }
            }
        }
        transform(freq, true);
        return crop(freq, 1.0 / std::sqrt(static_cast<double>(freq.size())));
    }

    // Распределяет поправки cropped по карте с учётом связи между узлами.
    std::vector<double> convolve(const std::vector<double>& cropped) const {
        if (cropped.size() != grid_x_ * grid_y_) throw std::invalid_argument("GRFS incorrect convolution input size");
        Buffer freq(mx_ * my_); // Буфер расширенной сетки для расчёта поправок.
        // Копируем ряд y и столбец x, оставляя нули за краями карты.
        for (std::size_t y = 0; y < grid_y_; ++y)
            for (std::size_t x = 0; x < grid_x_; ++x)
                freq[y * mx_ + x] = cropped[y * grid_x_ + x];
        transform(freq, false);
        // На частоте i умножаем поправку на мощность спектра модели.
        for (std::size_t i = 0; i < freq.size(); ++i)
            freq[i] *= amplitudes_[i] * amplitudes_[i];
        transform(freq, true);
        return crop(freq, 1.0 / static_cast<double>(freq.size()));
    }
};

// Считает связь узла (x, y) с точкой p по таблице spectral.
inline double node_covariance(std::size_t x, std::size_t y, const Constraint& p, const Spectral& spectral) {
    double value = 0; // Сумма вкладов узлов, окружающих точку.
    // Индекс j перебирает узлы, по которым читается отметка точки.
    for (std::size_t j = 0; j < p.count; ++j) {
        const auto& v = p.nodes[j]; // Узел с его весом в точке.
        // Разность номеров столбцов.
        const auto hx = static_cast<std::ptrdiff_t>(x) - static_cast<std::ptrdiff_t>(v.x);
        // Разность номеров рядов.
        const auto hy = static_cast<std::ptrdiff_t>(y) - static_cast<std::ptrdiff_t>(v.y);
        value += v.weight * spectral.correlation(hx, hy);
    }
    return value;
}

// Собирает матрицу для n точек по функции covariance.
// В lower сохраняет нижнюю часть разложения Холецкого для повторных решений.
template<class Entry>
inline void factor_constraints(std::vector<double>& lower, std::size_t n, Entry covariance) {
    if (n && n > lower.max_size() / n)
        throw std::length_error("GRFS control matrix size overflow");
    lower.resize(n*n);
    // Для строки i нужна только часть до диагонали включительно.
    for (std::size_t i = 0; i < n; ++i) {
        // Индекс j задаёт столбец левой части матрицы.
        for (std::size_t j = 0; j <= i; ++j) {
            const double entry = covariance(i, j); // Исходная связь двух точек.
            double pivot = entry; // Остаток после учёта предыдущих столбцов.
            // Вычитаем вклад каждого уже готового столбца k.
            for (std::size_t k = 0; k < j; ++k)
                pivot -= lower[i*n+k] * lower[j*n+k];
            if (j == i) {
                if (!(pivot > 64. * std::numeric_limits<double>::epsilon() * entry))
                    throw std::invalid_argument("GRFS dependent or ill-conditioned hard observations");
                lower[i*n+i] = std::sqrt(pivot);
            } else {
                lower[i*n+j] = pivot / lower[j*n+j];
            }
        }
    }
}

// Решает систему по разложению lower. Вектор rhs заменяется решением на месте.
inline void solve_constraints(const std::vector<double>& lower, std::vector<double>& rhs) {
    const auto n = rhs.size(); // Число уравнений.
    // Прямой ход по строкам i, начиная с первой.
    for (std::size_t i = 0; i < n; ++i) {
        // В строке i учитываем уже найденные значения j.
        for (std::size_t j = 0; j < i; ++j)
            rhs[i] -= lower[i*n+j] * rhs[j];
        rhs[i] /= lower[i*n+i];
    }
    // Обратный ход по строкам i, начиная с последней.
    for (std::size_t i = n; i-- > 0;) {
        rhs[i] /= lower[i*n+i];
        // Обновляем предыдущие строки j по найденному значению.
        for (std::size_t j = 0; j < i; ++j)
            rhs[j] -= lower[i*n+j] * rhs[i];
    }
}

// Система кригинга для всей карты или для одного набора соседей.
class KrigingSystem {
    std::vector<double> lower_, inverse_ones_; // Разложение матрицы и решение для столбца единиц.
    double denominator_ = 0;                   // Сумма этого решения для оценки общего сдвига.
public:
    // Готовит систему из n точек. Функция at даёт точку по номеру.
    // Связи берутся из spectral, тип кригинга задаёт kriging.
    template<class PointAt>
    void prepare(std::size_t n, PointAt at, const Spectral& spectral, Kriging kriging) {
        // Вычисляем элемент матрицы для точек с номерами i и j.
        factor_constraints(lower_, n, [&](std::size_t i, std::size_t j) {
            const auto& p = at(i); // Первая точка пары.
            const auto& q = at(j); // Вторая точка пары.
            double entry = 0; // Связь точек с учётом весов окружающих узлов.
            // Индекс a перебирает узлы первой точки.
            for (std::size_t a = 0; a < p.count; ++a) {
                const auto& u = p.nodes[a]; // Узел первой точки и его вес.
                // Индекс b перебирает узлы второй точки.
                for (std::size_t b = 0; b < q.count; ++b) {
                    const auto& v = q.nodes[b]; // Узел второй точки и его вес.
                    // Сдвиг между столбцами.
                    const auto hx = static_cast<std::ptrdiff_t>(u.x) - static_cast<std::ptrdiff_t>(v.x);
                    // Сдвиг между рядами.
                    const auto hy = static_cast<std::ptrdiff_t>(u.y) - static_cast<std::ptrdiff_t>(v.y);
                    entry += u.weight * v.weight * spectral.correlation(hx, hy);
                }
            }
            return entry;
        });
        inverse_ones_.clear();
        if (kriging == Kriging::ordinary) {
            inverse_ones_.assign(n, 1.);
            solve_constraints(lower_, inverse_ones_);
            denominator_ = std::accumulate(inverse_ones_.begin(), inverse_ones_.end(), 0.);
            require(std::isfinite(denominator_) && denominator_ > 0, "GRFS singular ordinary kriging");
        }
    }

    // Превращает ошибки rhs в коэффициенты поправки и возвращает общий сдвиг.
    double solve(std::vector<double>& rhs) const {
        solve_constraints(lower_, rhs);
        if (inverse_ones_.empty()) return 0.;
        // Сдвиг среднего, который оценивает обычный кригинг.
        const double offset = std::accumulate(rhs.begin(), rhs.end(), 0.) / denominator_;
        // Из коэффициента i убираем часть, уже учтённую общим сдвигом.
        for (std::size_t i = 0; i < rhs.size(); ++i)
            rhs[i] -= offset * inverse_ones_[i];
        return offset;
    }
};

// Дерево для поиска ближайших контрольных точек на карте.
class NeighborSearch {
    // Место измерения в дереве поиска.
    struct Location {
        double x, y;    // Координаты точки на карте.
        std::size_t id; // Номер опоры для разрешения равных расстояний.
    };
    std::vector<Location> tree_; // Точки, разделённые по очереди вдоль X и Y.
    std::size_t count_;          // Сколько ближайших точек нужно оставить.
    double tolerance_;           // Допуск по расстоянию при приближённом поиске.

    // Делит участок [first, end) по оси X, если by_x включён, иначе по Y.
    void split(std::size_t first, std::size_t end, bool by_x) {
        if (end - first < 2) return;
        const auto mid = first + (end - first)/2; // Позиция точки, которая разделит участок пополам.
        std::nth_element(tree_.begin()+first, tree_.begin()+mid, tree_.begin()+end,
                         // Сравниваем места a и b по выбранной оси. При равенстве берём меньший номер.
                         [by_x](const Location& a, const Location& b) {
            return std::make_pair(by_x ? a.x : a.y, a.id) < std::make_pair(by_x ? b.x : b.y, b.id);
        });
        split(first, mid, !by_x);
        split(mid+1, end, !by_x);
    }

    // Пары расстояния и номера точки. В начале хранится самый дальний из выбранных соседей.
    using Heap = std::vector<std::pair<double, std::size_t>>;

    // Для узла (x, y) ищет соседей в ветви [first, end) и складывает их в heap.
    // Флаг by_x выбирает ось, по которой разделена ветвь.
    void visit(double x, double y, std::size_t first, std::size_t end, bool by_x, Heap& heap) const {
        if (first == end) return;
        const auto mid = first + (end - first)/2; // Позиция корня ветви.
        const auto& p = tree_[mid]; // Контрольная точка в корне.
        const auto candidate = std::make_pair(std::hypot(x-p.x, y-p.y), p.id); // Расстояние до точки и её номер.
        if (heap.size() < count_) {
            heap.push_back(candidate);
            std::push_heap(heap.begin(), heap.end());
        } else if (candidate < heap.front()) {
            // Заменяем дальнего соседа, не меняя размер очереди.
            std::pop_heap(heap.begin(), heap.end());
            heap.back() = candidate;
            std::push_heap(heap.begin(), heap.end());
        }
        const double delta = by_x ? x-p.x : y-p.y; // Расстояние со знаком до границы двух ветвей.
        const bool left = delta < 0; // С какой стороны границы лежит узел.
        visit(x, y, left ? first : mid+1, left ? mid : end, !by_x, heap);
        // Дальнюю ветвь смотрим, только если она ещё может улучшить выбор.
        if (heap.size() < count_ || std::abs(delta) * tolerance_ <= heap.front().first)
            visit(x, y, left ? mid+1 : first, left ? end : mid, !by_x, heap);
    }
public:
    // Строит дерево точек points с лимитом и точностью поиска из opt.
    NeighborSearch(const std::vector<Constraint>& points, const Options& opt)
        : count_(opt.max_neighbors), tolerance_(opt.approximate_search ? 1.1 : 1.) {
        tree_.reserve(points.size());
        // Для каждой опоры p сохраняем её координаты и номер в исходном списке.
        for (const auto& p : points)
            tree_.push_back({p.x, p.y, tree_.size()});
        split(0, tree_.size(), true);
    }

    // Записывает в ids номера ближайших точек для узла (x, y). Буфер heap используется повторно.
    void nearest(double x, double y, Heap& heap, std::vector<std::size_t>& ids) const {
        heap.clear();
        visit(x, y, 0, tree_.size(), true, heap);
        ids.clear();
        // Из каждой пары item оставляем только номер для сравнения наборов соседей.
        for (const auto& item : heap)
            ids.push_back(item.second);
        std::sort(ids.begin(), ids.end());
    }
};

// Восстанавливает точные отметки в точках после местных поправок или смены шкалы.
class Projection {
    // Группа измерений, у которых есть общие узлы.
    struct Block {
        std::vector<std::size_t> ids; // Номера точек группы.
        std::vector<double> lower; // Готовое разложение матрицы весов группы.
    };
    std::vector<Block> blocks_; // Группы, которые можно исправлять независимо.

    // Подгоняет карту field к отметке target в точке p, сохраняя границы bounds.
    static void bind_one(const Constraint& p, double target, const ScoreTransform& bounds,
                         std::vector<double>& field) {
        // На каждом проходе pass распределяем остаток между узлами, которым ещё можно менять высоту.
        for (std::size_t pass = 0; pass < p.count; ++pass) {
            const double error = target - p.evaluate(field); // Разность между нужной отметкой и текущей.
            if (error == 0.) return;
            const double limit = error > 0. ? bounds.upper : bounds.lower; // Граница в направлении поправки.
            double norm = 0.; // Сумма квадратов весов свободных узлов.
            // Для узла i выясняем, есть ли запас до границы.
            for (std::size_t i = 0; i < p.count; ++i) {
                const auto& node = p.nodes[i]; // Узел, который может принять часть поправки.
                if (field[node.index] != limit) norm += node.weight * node.weight;
            }
            if (norm == 0.) return;
            // Делим поправку между доступными узлами с номерами i.
            for (std::size_t i = 0; i < p.count; ++i) {
                const auto& node = p.nodes[i]; // Положение узла и его вес.
                auto& value = field[node.index]; // Изменяемая отметка узла на карте.
                if (value != limit)
                    value = std::clamp(value + error * node.weight / norm, bounds.lower, bounds.upper);
            }
        }
    }

public:
    // Объединяет точки points с общими узлами и готовит решение для каждой группы.
    void prepare(const std::vector<Constraint>& points) {
        std::vector<std::size_t> parent(points.size()); // Ссылки от точек к представителям их групп.
        std::iota(parent.begin(), parent.end(), std::size_t{0});
        // Находит представителя группы точки i и сокращает путь к нему.
        auto root = [&](std::size_t i) {
            while (parent[i] != i) {
                parent[i] = parent[parent[i]];
                i = parent[i];
            }
            return i;
        };
        std::map<std::size_t, std::size_t> owner; // Первая точка, использующая каждый узел.
        // Для точки i ищем совпадения с ранее обработанными точками.
        for (std::size_t i = 0; i < points.size(); ++i) {
            // Номер j указывает на один из узлов этой точки.
            for (std::size_t j = 0; j < points[i].count; ++j) {
                // Результат вставки указывает на прежнего владельца, если узел уже встречался.
                auto item = owner.emplace(points[i].nodes[j].index, i);
                if (!item.second) parent[root(i)] = root(item.first->second);
            }
        }
        std::map<std::size_t, Block> groups; // Группы точек по общему представителю.
        // Добавляем номер i в найденную группу.
        for (std::size_t i = 0; i < points.size(); ++i)
            groups[root(i)].ids.push_back(i);
        // Каждая запись item связывает представителя и группу.
        for (auto& item : groups) {
            auto& block = item.second; // Группа для подготовки совместной поправки.
            // Одиночная точка точно на узле не требует решения системы.
            if (block.ids.size() == 1 && points[block.ids.front()].count == 1) continue;
            // Для точек i и j в группе находим, насколько пересекаются их веса.
            factor_constraints(block.lower, block.ids.size(), [&](std::size_t i, std::size_t j) {
                const auto& a = points[block.ids[i]]; // Первая точка пары.
                const auto& b = points[block.ids[j]]; // Вторая точка пары.
                double dot = 0; // Сумма произведений весов в общих узлах.
                // Сравниваем узел u первой точки с каждым узлом v второй.
                for (std::size_t u = 0; u < a.count; ++u)
                    for (std::size_t v = 0; v < b.count; ++v)
                        if (a.nodes[u].index == b.nodes[v].index)
                            dot += a.nodes[u].weight * b.nodes[v].weight;
                return dot;
            });
            blocks_.push_back(std::move(block));
        }
    }

    // Вносит в field поправки для точек points с заданными отметками targets.
    // При наличии bounds удерживает значения в границах распределения.
    void apply(const std::vector<Constraint>& points, const std::vector<double>& targets,
               std::vector<double>& field, const ScoreTransform* bounds = nullptr) const {
        std::vector<double> rhs; // Ошибки в точках группы, затем коэффициенты поправок.
        // Каждую группу block исправляем отдельно.
        for (const auto& block : blocks_) {
            if (bounds && block.ids.size() == 1) {
                const auto id = block.ids.front(); // Номер единственной точки группы.
                bind_one(points[id], targets[id], *bounds, field);
                continue;
            }
            // Счётчик pass ограничивает число попыток согласовать все точки с границами.
            for (int pass = 0; ; ++pass) {
                rhs.clear();
                // Без границ всегда выполняем один проход. С границами учитываем оставшуюся ошибку.
                bool done = bounds != nullptr; // Можно ли закончить без новой поправки.
                // Для точки id проверяем остаток после предыдущей поправки.
                for (auto id : block.ids) {
                    // Разность между заданной и текущей отметками.
                    const double error = targets[id] - points[id].evaluate(field);
                    rhs.push_back(error);
                    if (done && std::abs(error) > 1.e-12 * (1. + std::abs(targets[id])))
                        done = false;
                }
                if (done) break;
                if (pass == 10000)
                    throw std::runtime_error("GRFS incompatible bounds and observations or projection failed to converge");
                solve_constraints(block.lower, rhs);
                // Каждая точка i передаёт свою поправку узлам.
                for (std::size_t i = 0; i < block.ids.size(); ++i) {
                    const auto& p = points[block.ids[i]]; // Точка, для которой найден коэффициент.
                    // Доля узла j определяется его весом в точке.
                    for (std::size_t j = 0; j < p.count; ++j)
                        field[p.nodes[j].index] += p.nodes[j].weight * rhs[i];
                }
                if (!bounds) break;
                // После поправки снова проверяем границы для каждой точки id.
                for (auto id : block.ids) {
                    const auto& p = points[id]; // Точка с ограничением по высоте.
                    const double target = targets[id]; // Требуемая отметка этой точки.
                    // Если среднее лежит на самом краю диапазона, все его узлы обязаны лежать на этом же краю.
                    const bool fixed = p.count == 1 || target == bounds->lower || target == bounds->upper;
                    // В каждом узле j закрепляем отметку или ограничиваем её допустимым диапазоном.
                    for (std::size_t j = 0; j < p.count; ++j) {
                        auto& value = field[p.nodes[j].index]; // Ссылка на изменяемую отметку.
                        value = fixed ? target : std::clamp(value, bounds->lower, bounds->upper);
                    }
                }
            }
        }
    }
};

// Поправка по ближайшим точкам для каждого узла.
class LocalKriging {
    NeighborSearch tree_; // Дерево поиска ближайших опор.
    Kriging kriging_;     // Способ оценки среднего по соседям.
public:
    // Готовит поиск по точкам points и запоминает тип кригинга из настроек opt.
    LocalKriging(const std::vector<Constraint>& points, const Options& opt)
        : tree_(points, opt), kriging_(opt.kriging) {}

    // Исправляет карту field на сетке grid по ошибкам residuals в точках points.
    // Связь с каждой точкой берём из таблицы spectral.
    void correct(const Grid& grid, const Spectral& spectral, const std::vector<Constraint>& points,
                 const std::vector<double>& residuals,
                 std::vector<double>& field) const {
        std::vector<std::pair<double, std::size_t>> heap; // Рабочие пары расстояний и номеров точек.
        std::vector<std::size_t> ids, previous; // Номера соседей у текущего и предыдущего узла.
        std::vector<double> coefficients; // Вклад каждой соседней точки в поправку.
        KrigingSystem system; // Система для текущего набора соседей.
        double offset = 0; // Общий сдвиг для обычного кригинга.
        // Индекс j задаёт ряд карты.
        for (std::size_t j = 0; j < grid.ny; ++j) {
            const double y = std::fma(static_cast<double>(j), grid.dy, grid.y0); // Координата ряда на карте.
            // Индекс i задаёт столбец карты.
            for (std::size_t i = 0; i < grid.nx; ++i) {
                // Координата столбца на карте.
                const double x = std::fma(static_cast<double>(i), grid.dx, grid.x0);
                tree_.nearest(x, y, heap, ids);
                // Решаем систему заново, только если изменился набор соседей.
                if (ids != previous) {
                    // Номер k в местном списке переводим в исходную опору.
                    system.prepare(ids.size(), [&](std::size_t k) -> const Constraint& {
                        return points[ids[k]];
                    }, spectral, kriging_);
                    coefficients.clear();
                    // Для каждого соседа id берём ошибку в месте измерения.
                    for (auto id : ids)
                        coefficients.push_back(residuals[id]);
                    offset = system.solve(coefficients);
                    previous = ids;
                }
                double correction = offset; // Общий сдвиг и взвешенные вклады соседей.
                // Для соседа k учитываем связь с текущим узлом.
                for (std::size_t k = 0; k < ids.size(); ++k)
                    correction += coefficients[k] * node_covariance(i, j, points[ids[k]], spectral);
                field[j*grid.nx+i] += correction;
            }
        }
    }
};

// Проверяет размер базовой карты trend и её отметки на сетке grid.
inline std::vector<double> validate_trend(const Grid& grid, std::vector<double> trend) {
    require(trend.empty() || trend.size() == grid.nx * grid.ny, "GRFS trend size differs from grid size");
    // Каждая отметка z нужна для расчёта отклонений или возврата базы.
    for (double z : trend)
        require(std::isfinite(z), "GRFS nonfinite trend elevation");
    return trend;
}

}

// Оценивает среднее, разброс и границы по точкам points на сетке grid.
// При наличии базы trend берёт отклонения от неё. Лимиты заданы в options.
inline Statistics estimate_statistics(const Grid& grid, const std::vector<Point>& points,
                                      const std::vector<double>& trend = {}, const Options& options = {}) {
    detail::validate_grid(grid, options);
    detail::require(trend.empty() || trend.size() == grid.nx * grid.ny, "GRFS invalid trend size");
    // Измерения без повторов с весами узлов.
    const auto observations = detail::prepare_points(grid, points, options.max_control_points);
    return detail::statistics(detail::quantities(observations, trend));
}

// Готовит модель один раз и строит новые поверхности при смене начального числа.
class Simulator {
    Grid grid_;                                       // Проверенная сетка результата.
    std::vector<double> trend_;                       // Базовые отметки узлов, если они заданы.
    std::vector<detail::Constraint> points_;          // Контрольные точки и веса ближайших узлов.
    std::vector<double> quantities_;                  // Измерения или отклонения от базы до смены шкалы.
    std::optional<detail::ScoreTransform> transform_; // Перевод из шкалы данных в рабочую и обратно.
    detail::Model model_;                             // Кривые связи и исходный разброс.
    detail::Spectral spectral_;                       // Спектр для генерации поля и расчёта поправок.
    detail::KrigingSystem global_;                    // Общая система для всех точек.
    std::optional<detail::LocalKriging> local_;       // Расчёт по ближайшим соседям, если выбран местный поиск.
    detail::Projection projection_;                   // Точная привязка узлов к измерениям.
    std::vector<double> targets_;                     // Желаемые значения в точках в рабочей шкале.
    double scale_, mean_;                             // Стандартное отклонение и среднее для возврата к отметкам.
    std::vector<double> secondary_offset_;            // Вклад второй карты для каждого узла.
    double innovation_scale_ = 1.;                    // Масштаб независимого случайного поля.
    std::size_t rx_ = 0, ry_ = 0, width_ = 0;         // Два радиуса и ширина таблицы местных поправок.
    std::vector<double> stencil_;                     // Связь со всеми узлами в пределах этих радиусов.

    // По настройкам options готовит вклад второй карты secondary и масштаб случайной части.
    void prepare_secondary(const Options& options, std::vector<double> secondary) {
        detail::require(secondary.size() == grid_.nx * grid_.ny, "GRFS secondary grid size mismatch");
        const auto stats = detail::statistics(secondary); // Среднее и разброс второй карты.
        detail::require(stats.standard_deviation > 0., "GRFS constant secondary grid");
        double rho = options.correlation_coefficient; // Коэффициент связи первой и второй карт.
        if (options.estimate_correlation) {
            std::vector<double> paired; // Значения второй карты в местах измерений первой.
            paired.reserve(points_.size());
            // Опора point даёт координаты и веса для чтения второй карты.
            for (const auto& point : points_)
                paired.push_back(point.evaluate(secondary));
            rho = gaussian_surface::marginal::correlation(targets_, paired);
        } else {
            detail::require(std::abs(rho) <= 1., "GRFS correlation outside [-1,1]");
        }
        if (rho == 0.) return;
        innovation_scale_ = std::sqrt(1. - rho*rho);
        // Переводим каждую отметку value в доли разброса и учитываем силу связи.
        for (auto& value : secondary)
            value = rho * ((value - stats.mean) / stats.standard_deviation);
        secondary_offset_ = std::move(secondary);
    }

    // Готовит небольшую таблицу поправок, если обход соседних узлов дешевле преобразования Фурье.
    void prepare_correction() {
        if (!model_.compact() || spectral_.clipped()) return;
        rx_ = (std::min)(model_.radius_x(), grid_.nx - 1);
        ry_ = (std::min)(model_.radius_y(), grid_.ny - 1);
        // Без достаточного отступа противоположные края влияют друг на друга.
        if (spectral_.nx() - grid_.nx < rx_ || spectral_.ny() - grid_.ny < ry_) return;
        width_ = 2*rx_ + 1;
        const auto height = 2*ry_ + 1; // Число рядов в таблице поправок.
        std::size_t sources = 0; // Сколько раз нужно будет наложить таблицу на карту.
        // Каждая опора point даёт до четырёх узлов, от которых распространяется поправка.
        for (const auto& point : points_)
            sources += point.count;
        // Число узлов расширенной сетки для сравнения затрат.
        const double m = static_cast<double>(spectral_.nx() * spectral_.ny());
        // Число значений в таблице поправок.
        const double area = static_cast<double>(width_) * static_cast<double>(height);
        if (area > m || static_cast<double>(sources) * area > m * (1. + std::log2(m)) ||
            width_ > stencil_.max_size() / height) return;
        stencil_.resize(width_ * height);
        // Ряд y и столбец x задают место в таблице.
        for (std::size_t y = 0; y < height; ++y) {
            for (std::size_t x = 0; x < width_; ++x) {
                // Сдвиг от центра таблицы по X.
                const auto hx = static_cast<std::ptrdiff_t>(x) - static_cast<std::ptrdiff_t>(rx_);
                // Сдвиг от центра таблицы по Y.
                const auto hy = static_cast<std::ptrdiff_t>(y) - static_cast<std::ptrdiff_t>(ry_);
                stencil_[y*width_+x] = spectral_.correlation(hx, hy);
            }
        }
    }

    // Исправляет поле field по коэффициентам coefficients, найденным для всех точек сразу.
    void correct(std::vector<double>& field, const std::vector<double>& coefficients) const {
        if (stencil_.empty()) {
            std::vector<double> impulses(field.size()); // Поправки, распределённые по узлам опор.
            // Для точки i распределяем её коэффициент по узлам.
            for (std::size_t i = 0; i < points_.size(); ++i) {
                // Номер s перебирает узлы, связанные с точкой.
                for (std::size_t s = 0; s < points_[i].count; ++s) {
                    const auto& node = points_[i].nodes[s]; // Узел, куда добавляем долю коэффициента.
                    impulses[node.index] += node.weight * coefficients[i];
                }
            }
            const auto correction = spectral_.convolve(impulses); // Поправка после распространения по всей сетке.
            // Добавляем поправку в каждый узел i.
            for (std::size_t i = 0; i < field.size(); ++i)
                field[i] += correction[i];
            return;
        }
        // Для каждой точки i переносим готовую таблицу на её узлы.
        for (std::size_t i = 0; i < points_.size(); ++i) {
            // Номер s выбирает один из узлов опоры.
            for (std::size_t s = 0; s < points_[i].count; ++s) {
                const auto& node = points_[i].nodes[s]; // Центр очередного наложения таблицы.
                const double weight = coefficients[i] * node.weight; // Доля поправки, приходящаяся на узел.
                const auto x0 = node.x > rx_ ? node.x - rx_ : 0; // Первый столбец в пределах карты.
                const auto y0 = node.y > ry_ ? node.y - ry_ : 0; // Первый ряд в пределах карты.
                const auto x1 = (std::min)(node.x + rx_, grid_.nx - 1); // Последний столбец.
                const auto y1 = (std::min)(node.y + ry_, grid_.ny - 1); // Последний ряд.
                // Для ряда y находим начало нужной части таблицы.
                for (std::size_t y = y0; y <= y1; ++y) {
                    // Индекс первого элемента таблицы, который попадает в этот ряд карты.
                    const auto offset = (y + ry_ - node.y)*width_ + (x0 + rx_ - node.x);
                    // В столбец x добавляем поправку с учётом сдвига от центра.
                    for (std::size_t x = x0; x <= x1; ++x)
                        field[y*grid_.nx+x] += weight * stencil_[offset + (x-x0)];
                }
            }
        }
    }

public:
    // Готовит сетку grid, модель covariance и контрольные точки points.
    // База trend задаёт фон, options — параметры расчёта, secondary — вторую карту.
    // Индекс узла равен y * grid.nx + x. Нумерация рядов идёт снизу вверх.
    Simulator(Grid grid, const Covariance& covariance, const std::vector<Point>& points = {},
              std::vector<double> trend = {}, Options options = {},
              std::vector<double> secondary = {})
        : grid_(detail::validate_grid(grid, options)), trend_(detail::validate_trend(grid_, std::move(trend))),
          points_(detail::prepare_points(grid_, points, options.max_control_points)),
          quantities_(options.distribution == Distribution::gaussian ? std::vector<double>{}
                                                                   : detail::quantities(points_, trend_)),
          transform_(options.distribution == Distribution::gaussian ? std::nullopt
                           : std::make_optional<detail::ScoreTransform>(options, quantities_)),
          model_(grid_, covariance),
          spectral_(grid_, model_, options),
          scale_(std::sqrt(model_.sill())), mean_(options.mean.value_or(0.)) {
        // Без базы берём среднее разных опор, если оно не задано или выбран обычный кригинг.
        if (!transform_ && trend_.empty() && !points_.empty() && (!options.mean || options.kriging == Kriging::ordinary)) {
            mean_ = 0.;
            double largest = 0.; // Самая большая по модулю отметка для безопасного подсчёта среднего.
            // Сравниваем модули отметок каждой опоры p.
            for (const auto& p : points_)
                largest = (std::max)(largest, std::abs(p.target));
            if (largest > 0.) {
                double sum = 0.; // Сумма отметок в долях наибольшего модуля.
                // Делим отметку p до сложения, чтобы избежать переполнения.
                for (const auto& p : points_)
                    sum += p.target / largest;
                mean_ = (sum / static_cast<double>(points_.size())) * largest;
            }
        }
        targets_.reserve(points_.size());
        // Для точки i вычисляем нужное значение в рабочей шкале.
        for (std::size_t i = 0; i < points_.size(); ++i) {
            const auto& p = points_[i]; // Опора с исходной отметкой и весами узлов.
            // Отклонение после перевода в нормальную шкалу или деления на стандартное отклонение.
            const double residual = transform_ ? transform_->forward(quantities_[i])
                : (p.target - (trend_.empty() ? mean_ : p.evaluate(trend_))) / scale_;
            if (!std::isfinite(residual)) throw std::overflow_error("GRFS standardized elevation overflow");
            targets_.push_back(residual);
        }
        if (options.colocated_cokriging) prepare_secondary(options, std::move(secondary));
        if (points_.empty()) return;
        // Местный поиск нужен, только когда лимит меньше числа точек.
        const bool local = options.search_mode == SearchMode::local && options.max_neighbors < points_.size();
        if (local || transform_) projection_.prepare(points_);
        if (local) {
            local_.emplace(points_, options);
        } else {
            // В общей системе номер i сразу указывает на исходную опору.
            global_.prepare(points_.size(), [&](std::size_t i) -> const detail::Constraint& {
                return points_[i];
            }, spectral_, options.kriging);
            prepare_correction();
        }
    }

    // Возвращает рабочие размеры, число точек и способ внесения поправок.
    PreparationInfo info() const {
        return {spectral_.nx(), spectral_.ny(), points_.size(), !stencil_.empty()};
    }

    // Строит одну поверхность. Число seed задаёт последовательность случайных значений.
    // Повторные вызовы используют готовую модель и отдельную память для каждой карты.
    std::vector<double> generate(std::uint64_t seed) const {
        auto field = spectral_.sample(seed); // Случайное поле до привязки к измерениям.
        if (!secondary_offset_.empty()) {
            // Сочетаем вклад второй карты и случайное отклонение в узле i.
            for (std::size_t i = 0; i < field.size(); ++i)
                field[i] = secondary_offset_[i] + innovation_scale_ * field[i];
        }
        if (!points_.empty()) {
            auto rhs = targets_; // Желаемые значения, затем ошибки и коэффициенты поправки.
            // Для каждой точки i вычитаем текущую отметку поля.
            for (std::size_t i = 0; i < rhs.size(); ++i)
                rhs[i] -= points_[i].evaluate(field);
            if (local_) {
                local_->correct(grid_, spectral_, points_, rhs, field);
                projection_.apply(points_, targets_, field);
            } else {
                const double offset = global_.solve(rhs); // Сдвиг всего поля при обычном кригинге.
                correct(field, rhs);
                if (offset != 0.) {
                    // Добавляем сдвиг к каждому значению value.
                    for (double& value : field)
                        value += offset;
                }
            }
        }
        if (transform_) {
            // Возвращаем каждое значение value из рабочей шкалы в исходные единицы.
            for (auto& value : field) {
                if (!std::isfinite(value)) throw std::overflow_error("GRFS score overflow");
                value = transform_->inverse(value);
            }
            // Если точка i лежит на самом узле, сразу восстанавливаем её точное значение.
            for (std::size_t i = 0; i < points_.size(); ++i)
                if (points_[i].count == 1) field[points_[i].nodes[0].index] = quantities_[i];
            projection_.apply(points_, quantities_, field, &*transform_);
            if (!trend_.empty()) {
                // Добавляем базовую отметку в каждом узле i.
                for (std::size_t i = 0; i < field.size(); ++i)
                    field[i] += trend_[i];
            }
        } else {
            // Для узла i возвращаем исходный разброс и уровень поверхности.
            for (std::size_t i = 0; i < field.size(); ++i)
                field[i] = field[i] * scale_ + (trend_.empty() ? mean_ : trend_[i]);
        }
        // Проверяем, что каждая итоговая отметка value конечна.
        for (double value : field)
            if (!std::isfinite(value)) throw std::overflow_error("GRFS elevation overflow");

        // Минимальный масштаб для расчёта допуска в исходных единицах.
        const double reference = transform_ ? 1. : (std::max)(1., scale_);
        // В каждой опоре p проверяем совпадение карты с измерением.
        for (const auto& p : points_) {
            // Масштаб отметок для допуска на погрешность округления.
            double magnitude = (std::max)(std::abs(p.target), reference);
            // Учитываем высоту каждого узла s, который влияет на отметку точки.
            for (std::size_t s = 0; s < p.count; ++s)
                magnitude = (std::max)(magnitude, std::abs(field[p.nodes[s].index]));
            if (!(std::abs(p.evaluate(field) - p.target) <= 1e-9 * magnitude))
                throw std::runtime_error("GRFS hard observation residual exceeds numerical tolerance");
        }
        return field;
    }
};

}
#endif
