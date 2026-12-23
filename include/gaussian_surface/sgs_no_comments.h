#ifndef GAUSSIAN_SURFACE_SGS_H
#define GAUSSIAN_SURFACE_SGS_H

// Последовательное гауссовское моделирование на прямоугольной сетке.
// Для каждой новой ячейки учитываем измерения и уже рассчитанных соседей.
// Для поверхности с точками по координатам используйте simulate_surface_cells.

#include <Eigen/Cholesky>
#include <Eigen/Core>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <queue>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

// Этот блок общий с surface_grfs.h. Сохраняйте одинаковый код в обоих заголовках.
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

namespace sgs {

// Три координаты точки или три компоненты смещения.
struct Vec3 {
    double x = 0, y = 0, z = 0; // По порядку — восток, север и высота.
};

namespace detail {

// Общая проверка входных данных с сообщением о причине ошибки.
using gaussian_surface::marginal::require;

// Проверяет, что все три координаты v конечны.
inline bool finite(Vec3 v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }

// Перемножает размеры a и b и не даёт переполниться числу ячеек.
inline std::size_t product(std::size_t a, std::size_t b) {
    if (a && b > (std::numeric_limits<std::size_t>::max)() / a)
        throw std::length_error("SGS size exceeds size_t");
    return a * b;
}
}

// Сетка с равным шагом вдоль каждой оси.
struct Grid {
    std::size_t nx = 1, ny = 1, nz = 1; // Число столбцов, рядов и слоёв.
    Vec3 origin{};                      // Центр первой ячейки.
    Vec3 spacing{1, 1, 1};              // Шаги между центрами по трём осям.

    // Возвращает число ячеек для выделения памяти.
    std::size_t size() const {
        detail::require(nx && ny && nz, "SGS grid dimensions must be positive");
        return detail::product(detail::product(nx, ny), nz);
    }

    // Проверяет размеры сетки и точность координат соседних центров.
    void validate() const {
        (void)size();
        detail::require(detail::finite(origin) && detail::finite(spacing) && spacing.x > 0 &&
                            spacing.y > 0 && spacing.z > 0,
                        "SGS grid needs finite origin and positive finite spacing");
        // Проверяет одну ось по числу ячеек count, первому центру first и шагу step.
        auto check_axis = [](std::size_t count, double first, double step) {
            const double extent = double(count - 1) * step; // Расстояние между крайними центрами.
            const double last = std::fma(double(count - 1), step, first); // Координата последнего центра.
            detail::require(std::isfinite(extent) && std::isfinite(last), "SGS grid coordinates overflow");
            if (count == 1)
                return;
            // Наибольшая координата по модулю.
            const double magnitude = (std::max)(std::fabs(first), std::fabs(last));
            // Минимальный различимый шаг у края сетки.
            const double resolution = magnitude - std::nextafter(magnitude, 0.0);
            detail::require(last > first && step >= resolution && double(count - 1) < 0x1p52,
                            "SGS grid spacing is unresolved at this coordinate magnitude");
        };
        check_axis(nx, origin.x, spacing.x);
        check_axis(ny, origin.y, spacing.y);
        check_axis(nz, origin.z, spacing.z);
    }

    // Возвращает индекс в массиве по столбцу i, ряду j и слою k.
    std::size_t index(std::size_t i, std::size_t j, std::size_t k) const {
        (void)size();
        if (i >= nx || j >= ny || k >= nz)
            throw std::out_of_range("SGS grid index");
        return linear_index(i, j, k);
    }

    // Находит ячейку точки point. Нижняя грань входит, верхняя исключена.
    std::size_t cell_at(Vec3 point) const {
        validate();
        // Ищет номер по координате x, первому центру first, шагу step и числу ячеек count.
        auto cell = [](double x, double first, double step, std::size_t count) {
            const double coordinate = (x - first) / step; // Расстояние от начала в шагах.
            double i = std::floor(coordinate); // Номер центра слева до округления.
            if (coordinate - i >= 0.5)
                ++i;
            if (!(i >= 0 && i < double(count)))
                throw std::out_of_range("SGS point outside grid");
            return static_cast<std::size_t>(i);
        };
        return linear_index(cell(point.x, origin.x, spacing.x, nx),
                            cell(point.y, origin.y, spacing.y, ny),
                            cell(point.z, origin.z, spacing.z, nz));
    }

private:
    // Объединяет проверенные номера столбца i, ряда j и слоя k в индекс массива.
    std::size_t linear_index(std::size_t i, std::size_t j, std::size_t k) const {
        return i + nx * (j + ny * k);
    }
};

// Размер и поворот эллипсоида поиска или связи между ячейками.
struct Ellipsoid {
    Vec3 ranges{1, 1, 1};   // Длины полуосей в тех же единицах, что и шаг сетки.
    double azimuth_deg = 0; // Азимут от севера к востоку, в градусах.
    double dip_deg = 0;     // Наклон первой оси вниз, в градусах.
    double roll_deg = 0;    // Поворот второй оси к третьей вокруг первой, в градусах.
};

// Форма кривой связи — сферическая, экспоненциальная или гауссовская.
enum class Kernel { spherical, exponential, gaussian };

// Одна составляющая пространственной связи.
struct Structure {
    Kernel kernel = Kernel::spherical; // Форма кривой.
    double partial_sill = 1;           // Вклад этой кривой в общую дисперсию.
    Ellipsoid geometry{};              // Дальности и направления связи.
};

// Модель, по которой рассчитываем влияние соседей.
struct Covariance {
    double nugget = 0;                              // Независимая часть дисперсии в каждой ячейке.
    std::vector<Structure> structures{Structure{}}; // Составляющие с разными дальностями.

    // Полная дисперсия в одной ячейке.
    double sill() const;

    // Ковариация двух ячеек при смещении lag.
    double value(Vec3 lag) const;
};
using gaussian_surface::marginal::Distribution;
using gaussian_surface::marginal::Statistics;

// Простой кригинг использует заданное среднее, обычный оценивает его по соседям.
enum class Kriging { simple, ordinary };

// Настройки одного расчёта. Для поверхности среднее и границы относятся к отклонениям от базы.
struct Options {
    std::uint64_t seed = 0;               // Начальное число для повторения расчёта.
    Kriging kriging = Kriging::simple;    // Способ оценки по соседям.
    double mean = 0;                      // Среднее для простого кригинга и для ячеек без соседей.
    Ellipsoid search{{8, 8, 8}, 0, 0, 0}; // Где искать соседей.
    std::size_t max_neighbors = 16;       // Сколько ближайших соседей взять для одной ячейки.

    Distribution distribution = Distribution::gaussian;      // Как задать распределение отклонений.
    double standard_deviation = 1.;                          // Разброс для нормального распределения.
    bool estimate_normal = false;                            // Оценить среднее и разброс по опорам.
    std::optional<double> minimum, maximum;                  // Нижняя и верхняя границы распределения.
    bool minimum_relative = false, maximum_relative = false; // Заданы ли границы в процентах от размаха.

    bool colocated_cokriging = false;     // Учитывать вторую карту в этой же ячейке.
    double correlation_coefficient = 0.8; // Сила и знак связи со второй картой.
    bool estimate_correlation = false;    // Оценить связь по общим точкам.
};

// Известное значение в центре ячейки.
struct CellData {
    std::size_t cell; // Индекс в общем массиве.
    double value;     // Значение, которое нужно сохранить точно.
};

namespace detail {

// Вектор для расчётов с тремя координатами.
using Vector = Eigen::Vector3d;

// Переводит тройку координат v в вектор для вычислений.
inline Vector to_eigen(Vec3 v) { return {v.x, v.y, v.z}; }

// Квадрат длины v. Складываем по осям в одном порядке, чтобы одинаково выбирать соседей.
inline double squared_length(const Vector &v) {
    return v.head<2>().squaredNorm() + v.z() * v.z();
}

// Пересчёт расстояний с учётом поворота и размеров эллипсоида.
class Frame {
    Eigen::Matrix3d axes_; // Каждая строка задаёт направление одной оси.
    Vector ranges_;        // Длины полуосей для пересчёта расстояний.

public:
    // По эллипсоиду e один раз вычисляет поворот осей.
    explicit Frame(const Ellipsoid &e) : ranges_(to_eigen(e.ranges)) {
        require(ranges_.allFinite() && ranges_.minCoeff() > 0 &&
                    std::isfinite(e.azimuth_deg) && std::isfinite(e.dip_deg) && std::isfinite(e.roll_deg),
                "SGS invalid ellipsoid ranges or angles");
        // Переводит угол deg из градусов в радианы в пределах одного оборота.
        auto radians = [](double deg) { return std::remainder(deg, 360.0) * 0.01745329251994329577; };
        // Азимут, наклон и поворот в радианах.
        const double az = radians(e.azimuth_deg), dip = radians(e.dip_deg), roll = radians(e.roll_deg);
        // Первая пара задаёт азимут, вторая — наклон оси.
        const double sa = std::sin(az), ca = std::cos(az), sd = std::sin(dip), cd = std::cos(dip);
        const double sr = std::sin(roll), cr = std::cos(roll); // Синус и косинус поворота вокруг первой оси.
        axes_ << sa * cd, ca * cd, -sd,
                 -ca * cr + sa * sd * sr, sa * cr + ca * sd * sr, cd * sr,
                 ca * sr + sa * sd * cr, -sa * sr + ca * sd * cr, cd * cr;
    }

    // Выражает смещение lag в долях полуосей. Длина 1 соответствует границе.
    Vector normalize(const Vector &lag) const {
        // Смещение в повёрнутых осях до деления на длины полуосей.
        const Vector local = axes_.col(0) * lag.x() + axes_.col(1) * lag.y() + axes_.col(2) * lag.z();
        return local.cwiseQuotient(ranges_);
    }

    // Оценивает, как далеко эллипсоид простирается по осям сетки.
    Vector bounds() const {
        return (axes_.cwiseAbs().transpose() * ranges_).cwiseMin(ranges_.maxCoeff());
    }
};

// Готовая модель для многократного расчёта связи между ячейками.
class Model {
    // Вклад одной кривой в общую связь.
    struct Term {
        Kernel kernel; // Форма убывания связи.
        double fraction; // Доля полной дисперсии.
        Frame frame; // Направления и масштабы расстояний.
    };
    std::vector<Term> terms_; // Кривые, которые участвуют в расчёте.

public:
    double sill; // Дисперсия, задающая масштаб разброса при моделировании.

    // Проверяет исходную модель model и вычисляет доли её составляющих.
    explicit Model(const Covariance &model) : sill(model.nugget) {
        // Сначала учитываем независимый разброс, затем вклад каждой структуры s.
        require(std::isfinite(sill) && sill >= 0, "SGS invalid nugget");
        for (const Structure &s : model.structures) {
            require(std::isfinite(s.partial_sill) && s.partial_sill >= 0, "SGS invalid partial sill");
            require(s.kernel == Kernel::spherical || s.kernel == Kernel::gaussian ||
                        s.kernel == Kernel::exponential,
                    "SGS unknown kernel");
            terms_.push_back({s.kernel, s.partial_sill, Frame(s.geometry)});
            sill += s.partial_sill;
        }
        require(std::isfinite(sill) && sill > 0, "SGS total sill must be positive and finite");
        // Делим вклад каждой кривой term на полную дисперсию.
        for (auto &term : terms_)
            term.fraction /= sill;

        // Кривую term с нулевой долей можно исключить сразу для всех ячеек.
        const auto unused = [](const Term &term) { return term.fraction == 0; };
        terms_.erase(std::remove_if(terms_.begin(), terms_.end(), unused), terms_.end());
    }

    // Считает корреляцию между ячейками со смещением lag.
    double correlation(const Vector &lag) const {
        if ((lag.array() == 0).all())
            return 1;
        double result = 0; // Сумма вкладов всех кривых.
        // Множитель для снижения связи до 5 % на заданной дальности.
        constexpr double log20 = 2.9957322735539909934;
        // Для каждой кривой term расстояние измеряем в её собственных осях.
        for (const auto &term : terms_) {
            const double r2 = squared_length(term.frame.normalize(lag)); // Квадрат расстояния в долях дальности.
            if (std::isnan(r2))
                throw std::overflow_error("SGS covariance coordinate overflow");
            double rho; // Связь по одной кривой до учёта её доли.
            if (term.kernel == Kernel::gaussian)
                rho = std::exp(-log20 * r2);
            else if (term.kernel == Kernel::exponential)
                rho = std::exp(-log20 * std::sqrt(r2));
            else {
                if (r2 >= 1)
                    continue;
                const double r = std::sqrt(r2); // Расстояние внутри сферической модели.
                rho = (1 - r) * (1 - r) * (1 + 0.5 * r);
            }
            result += term.fraction * rho;
        }
        return result;
    }
};
}

// Складывает независимый разброс и вклады всех кривых.
inline double Covariance::sill() const { return detail::Model(*this).sill; }

// Возвращает ковариацию для смещения lag в единицах сетки.
inline double Covariance::value(Vec3 lag) const {
    detail::require(detail::finite(lag), "SGS covariance lag must be finite");
    const detail::Model prepared(*this); // Проверенная модель с долями отдельных кривых.
    return prepared.sill * prepared.correlation(detail::to_eigen(lag));
}

// Таблица для перевода значений свойства в нормальную шкалу с учётом весов.
class NormalScores {
    std::vector<double> values_, scores_; // Исходные значения и их оценки в рабочей шкале.

    // Пустую таблицу создаёт только метод подбора по данным.
    NormalScores() = default;

    // По доле p находит значение в левой половине нормальной кривой.
    static double lower_quantile(double p) {
        if (!(p > 0))
            throw std::range_error("SGS normal-score probability underflow");
        if (p >= 0.5)
            return 0;
        double lo = -40, hi = 0; // Границы поиска от левого края до середины.
        // На каждом шаге i оставляем половину интервала.
        for (unsigned i = 0; i < 64; ++i) {
            const double mid = (lo + hi) * 0.5; // Пробная точка между границами.
            if (0.5 * std::erfc(-mid * 0.70710678118654752440) < p)
                lo = mid;
            else
                hi = mid;
        }
        return (lo + hi) * 0.5;
    }

    // Переводит x из шкалы from в шкалу to по двум соседним строкам.
    static double interpolate(double x, const std::vector<double> &from, const std::vector<double> &to) {
        detail::require(std::isfinite(x), "SGS transform input must be finite");
        if (from.empty())
            throw std::logic_error("SGS empty normal-score table");
        if (x <= from.front())
            return to.front();
        if (x >= from.back())
            return to.back();
        const auto it = std::lower_bound(from.begin(), from.end(), x); // Первая строка со значением не меньше x.
        const auto j = static_cast<std::size_t>(it - from.begin()); // Номер правой строки.
        if (*it == x)
            return to[j];
        const double a = from[j - 1], b = from[j], width = b - a; // Края отрезка и его ширина.
        // Доля пути от a до x. При переполнении ширины уменьшаем все расстояния вдвое.
        const double t = std::isfinite(width) ? (x - a) / width : (x * 0.5 - a * 0.5) / (b * 0.5 - a * 0.5);
        return (1 - t) * to[j - 1] + t * to[j];
    }

public:
    // Строит таблицу по значениям values. Без весов weights вклад всех наблюдений равен.
    static NormalScores fit(const std::vector<double> &values, const std::vector<double> &weights = {}) {
        detail::require(weights.empty() || values.size() == weights.size(),
                        "SGS normal-score fit needs values and matching optional weights");
        std::vector<std::pair<double, double>> rows; // Пары значений и весов для сортировки.
        double max_weight = 0; // Наибольший вес для приведения весов к одному масштабу.
        // Индекс i связывает значение с его весом.
        for (std::size_t i = 0; i < values.size(); ++i) {
            const double w = weights.empty() ? 1 : weights[i]; // Вес текущего наблюдения.
            detail::require(std::isfinite(values[i]) && std::isfinite(w) && w >= 0,
                            "SGS nonfinite value or invalid normal-score weight");
            if (w > 0) {
                rows.emplace_back(values[i], w);
                max_weight = (std::max)(max_weight, w);
            }
        }
        std::sort(rows.begin(), rows.end());
        NormalScores table; // Таблица, которую вернём вызывающему коду.
        std::vector<long double> mass; // Суммарный вес каждого различного значения.
        // В строке row хранятся значение и вес. Совпадающие значения объединяем.
        for (const auto &row : rows) {
            if (mass.empty() || row.first != table.values_.back()) {
                table.values_.push_back(row.first);
                mass.push_back(0);
            }
            mass.back() += static_cast<long double>(row.second) / max_weight;
        }
        detail::require(mass.size() >= 2, "SGS normal-score fit needs two distinct positive-weight values");
        std::vector<long double> upper(mass.size()); // Вес от середины каждой группы до верхнего края.
        long double total = 0; // Сумма весов при обходе с конца.
        // Считаем вес справа от группы i напрямую, чтобы не потерять малые значения.
        for (std::size_t i = mass.size(); i-- > 0;) {
            upper[i] = total + 0.5L * mass[i];
            total += mass[i];
        }
        long double prefix = 0; // Вес всех пройденных групп слева.
        // Для каждой группы i берём расстояние до ближайшего края распределения.
        for (std::size_t i = 0; i < mass.size(); ++i) {
            const long double lower = prefix + 0.5L * mass[i]; // Вес до середины группы слева.
            prefix += mass[i];
            // Оценка по меньшей из двух долей.
            const double q = lower_quantile(static_cast<double>((std::min)(lower, upper[i]) / total));
            const double score = lower <= upper[i] ? q : -q; // Знак указывает сторону от среднего.
            if (i && score <= table.scores_.back())
                throw std::range_error("SGS normal-score weights exceed numeric resolution");
            table.scores_.push_back(score);
        }
        return table;
    }

    // Переводит значение свойства value в рабочую шкалу.
    double forward(double value) const { return interpolate(value, values_, scores_); }

    // Возвращает оценку score в единицы свойства.
    double inverse(double score) const { return interpolate(score, scores_, values_); }

    // Проверяет, покрывает ли таблица значение value.
    bool contains(double value) const {
        return !values_.empty() && value >= values_.front() && value <= values_.back();
    }
};

namespace detail {

// Предел квадрата расстояния при поиске с небольшим запасом на округление.
inline constexpr double search_limit = 1 + 16 * std::numeric_limits<double>::epsilon();

// Ячейка в дереве поиска соседей.
struct KdNode {
    Vector position;                      // Координаты в долях полуосей поиска.
    std::size_t cell, informed_count = 0; // Номер ячейки и число известных значений в этой ветви.
    Eigen::Index axis = 0;                // Ось, по которой ветвь делится на две части.
};

// Соседа определяют квадрат расстояния и индекс ячейки при равенстве расстояний.
using Neighbor = std::pair<double, std::size_t>;
// Очередь, в которой первым выходит самый дальний из отобранных соседей.
using Heap = std::priority_queue<Neighbor>;

// Дерево одного региона. Позволяет пропускать далёкие и ещё пустые ветви.
class KdTree {
    std::vector<KdNode> nodes_; // Узлы дерева в порядке деления на ветви.

    // Середина отрезка от lo до hi, не включая hi.
    static std::size_t middle(std::size_t lo, std::size_t hi) { return lo + (hi - lo) / 2; }

    // Строит ветвь на отрезке [lo, hi) и запоминает позиции ячеек в tree_positions.
    void build(std::size_t lo, std::size_t hi, std::vector<std::size_t> &tree_positions) {
        if (lo == hi)
            return;
        Vector low = nodes_[lo].position, high = low; // Нижние и верхние границы ветви по осям.
        // По всем узлам i уточняем границы.
        for (std::size_t i = lo + 1; i < hi; ++i) {
            low = low.cwiseMin(nodes_[i].position);
            high = high.cwiseMax(nodes_[i].position);
        }
        Eigen::Index axis; // Ось с наибольшим размахом координат.
        (high - low).maxCoeff(&axis);
        const std::size_t mid = middle(lo, hi); // Позиция узла, который разделит ветвь пополам.
        std::nth_element(nodes_.begin() + lo, nodes_.begin() + mid, nodes_.begin() + hi,
                         // Сравниваем узлы a и b вдоль выбранной оси.
                         [axis](const KdNode &a, const KdNode &b) {
                             // Координаты сравниваемых узлов.
                             const double x = a.position[axis], y = b.position[axis];
                             return x == y ? a.cell < b.cell : x < y;
                         });
        nodes_[mid].axis = axis;
        tree_positions[nodes_[mid].cell] = mid;
        build(lo, mid, tree_positions);
        build(mid + 1, hi, tree_positions);
    }

    // Когда в очереди heap уже есть cap соседей, сужает поиск до самого дальнего.
    static double radius2(const Heap &heap, std::size_t cap) {
        return heap.size() == cap ? heap.top().first : search_limit;
    }

    // Ищет до cap соседей точки target в ветви [lo, hi).
    // Известные значения берём из known, лучших кандидатов складываем в heap.
    void visit(std::size_t lo, std::size_t hi, const Vector &target, std::size_t cap,
               const std::vector<double> &known, Heap &heap) const {
        if (lo == hi)
            return;
        const std::size_t mid = middle(lo, hi); // Позиция корня текущей ветви.
        const auto &node = nodes_[mid]; // Проверяемый узел дерева.
        if (!node.informed_count)
            return;
        const Vector diff = target - node.position; // Смещение от узла к цели.
        const double plane = diff[node.axis]; // Расстояние со знаком до плоскости раздела.
        if (std::isfinite(known[node.cell])) {
            const double dist = squared_length(diff); // Квадрат расстояния до узла.
            const Neighbor candidate{dist, node.cell}; // Сосед для сравнения с последним в очереди.
            // Пока есть место, достаточно попасть в эллипсоид. Затем нужно обойти дальнего соседа.
            if (heap.size() < cap ? dist <= search_limit : candidate < heap.top()) {
                heap.push(candidate);
                if (heap.size() > cap)
                    heap.pop();
            }
        }
        const bool left = plane <= 0; // Слева ли цель от плоскости раздела.
        visit(left ? lo : mid + 1, left ? mid : hi, target, cap, known, heap);
        if (plane * plane <= radius2(heap, cap))
            visit(left ? mid + 1 : lo, left ? hi : mid, target, cap, known, heap);
    }

public:
    // Добавляет ячейку cell с координатами position до построения дерева.
    void add(const Vector &position, std::size_t cell) {
        nodes_.push_back({position, cell});
    }

    // Строит дерево региона и заполняет таблицу позиций tree_positions.
    void build(std::vector<std::size_t> &tree_positions) { build(0, nodes_.size(), tree_positions); }

    // Помечает позицию slot как известную во всех ветвях от корня до узла.
    void mark(std::size_t slot) {
        std::size_t lo = 0, hi = nodes_.size(); // Границы ветви, где ищем нужную позицию.
        for (;;) {
            const std::size_t mid = middle(lo, hi); // Позиция узла, чей счётчик нужно увеличить.
            ++nodes_[mid].informed_count;
            if (mid == slot)
                return;
            if (slot < mid)
                hi = mid;
            else
                lo = mid + 1;
        }
    }

    // Для позиции slot записывает в out до cap известных соседей из known, начиная с ближайшего.
    void nearest(std::size_t slot, std::size_t cap, const std::vector<double> &known,
                 std::vector<std::size_t> &out) const {
        Heap heap; // Очередь лучших кандидатов для этой цели.
        visit(0, nodes_.size(), nodes_[slot].position, cap, known, heap);
        out.resize(heap.size());
        // Заполняем ответ с конца, так как на позиции i должен стоять самый дальний из оставшихся.
        for (std::size_t i = out.size(); i-- > 0;) {
            out[i] = heap.top().second;
            heap.pop();
        }
    }
};

// Три целых индекса. Разность индексов не зависит от смещения начала карты.
using Index3 = Eigen::Matrix<std::int64_t, 3, 1>;

// Разбирает номер cell на столбец, ряд и слой сетки grid.
inline Index3 coordinates(const Grid &grid, std::size_t cell) {
    const auto row = cell / grid.nx; // Номер ряда с учётом всех предыдущих слоёв.
    return {std::int64_t(cell % grid.nx), std::int64_t(row % grid.ny), std::int64_t(row / grid.ny)};
}

// Крайние индексы проверенной сетки grid ограничивают сдвиги по каждой оси.
inline Index3 last_indices(const Grid &grid) {
    return {std::int64_t(grid.nx - 1), std::int64_t(grid.ny - 1), std::int64_t(grid.nz - 1)};
}

// Выбирает способ поиска соседей и хранит подготовленные координаты.
class Neighborhood {
    // Один возможный шаг от цели к соседу.
    struct Offset {
        int x, y, z; // Сдвиги по трём осям в ячейках.
        double distance2; // Квадрат расстояния после учёта формы поиска.
    };
    const Grid &grid_;                        // Сетка для пересчёта индексов.
    const std::vector<int> &regions_;         // Область каждой ячейки. Отрицательный номер исключает её.
    std::map<int, KdTree> trees_;             // Отдельное дерево поиска для каждого региона.
    std::vector<std::size_t> tree_positions_; // Позиция ячейки внутри её дерева.
    std::vector<Vector> positions_;           // Координаты для точного сравнения расстояний.
    std::vector<Offset> offsets_;             // Возможные сдвиги от ближних к дальним.
    std::vector<Neighbor> candidates_;        // Соседи, прошедшие проверку расстояния.
    double slack_ = 0;                        // Запас на округление при сравнении сдвигов.

    // Определяет регион ячейки cell. Без разметки все ячейки входят в один регион.
    int region(std::size_t cell) const { return regions_.empty() ? 0 : regions_[cell]; }

    // Готовит сдвиги по осям frame и размерам поиска search.
    // Если область слишком велика или содержит пропуски, выбираем дерево.
    bool prepare_offsets(const Frame &frame, const Ellipsoid &search) {
        constexpr int max_box_cells = 32768; // Предел числа позиций для прямого перебора.
        if (!regions_.empty()) {
            const int first = regions_.front(); // Номер региона для сравнения с остальными.
            // Проверяет, совпадает ли номер id с первым регионом.
            const auto same_region = [first](int id) { return id == first; };
            if (first < 0 || !std::all_of(regions_.begin(), regions_.end(), same_region))
                return false;
        }
        const Vector step = to_eigen(grid_.spacing); // Размер ячейки вдоль каждой оси.
        const Vector last = last_indices(grid_).cast<double>(); // Крайние индексы для ограничения поиска.
        const double shortest = to_eigen(search.ranges).minCoeff(); // Самая короткая полуось поиска.
        if (shortest < (std::numeric_limits<double>::min)())
            return false;
        // Наибольшая длина карты в единицах короткой полуоси задаёт запас на округление.
        const double scale = last.cwiseProduct(step).maxCoeff() / shortest;
        slack_ = 256 * std::numeric_limits<double>::epsilon() * (1 + scale);
        if (slack_ > 1e-4)
            return false;
        const Vector bounds = (frame.bounds() * (1 + slack_)).cwiseQuotient(step); // Границы поиска в шагах сетки.
        const Vector radius = bounds.array().ceil().matrix().cwiseMin(last); // Целые радиусы в пределах сетки.
        if ((2 * radius.array() + 1).prod() > max_box_cells)
            return false;
        const Eigen::Vector3i r = radius.cast<int>(); // Пределы циклов по трём осям.
        // Перебираем сдвиги по слоям z, рядам y и столбцам x.
        for (int z = -r.z(); z <= r.z(); ++z)
            for (int y = -r.y(); y <= r.y(); ++y)
                for (int x = -r.x(); x <= r.x(); ++x) {
                    // Квадрат расстояния для предварительного отбора сдвига.
                    const double d2 = squared_length(frame.normalize(Vector(x, y, z).cwiseProduct(step)));
                    if ((x || y || z) && d2 <= search_limit + slack_)
                        offsets_.push_back({x, y, z, d2});
                }
        // Сравниваем сдвиги a и b, чтобы начинать с ближайших.
        std::sort(offsets_.begin(), offsets_.end(), [](const Offset &a, const Offset &b) {
            return a.distance2 < b.distance2;
        });
        return true;
    }

public:
    // Готовит поиск search на сетке grid с разметкой regions и известными значениями known.
    Neighborhood(const Grid &grid, const Ellipsoid &search, const std::vector<int> &regions,
                 const std::vector<double> &known)
        : grid_(grid), regions_(regions) {
        const Frame frame(search); // Оси эллипсоида поиска.
        const bool scan = prepare_offsets(frame, search); // Можно ли обойтись перебором готовых сдвигов.
        if (scan)
            positions_.resize(known.size());
        else
            tree_positions_.resize(known.size());
        // Для каждой активной ячейки cell один раз вычисляем координаты поиска.
        for (std::size_t cell = 0; cell < known.size(); ++cell) {
            if (region(cell) < 0)
                continue;
            // Смещение центра ячейки от первого центра в единицах сетки.
            const Vector lag = coordinates(grid, cell).cast<double>().cwiseProduct(to_eigen(grid.spacing));
            const Vector position = frame.normalize(lag); // Положение в осях поиска.
            require(position.allFinite(), "SGS grid exceeds search-coordinate range");
            if (scan)
                positions_[cell] = position;
            else
                trees_[region(cell)].add(position, cell);
        }
        if (!scan) {
            // Для каждого региона domain строим своё дерево.
            for (auto &domain : trees_)
                domain.second.build(tree_positions_);
            // Помечаем каждую опорную ячейку cell до первого шага моделирования.
            for (std::size_t cell = 0; cell < known.size(); ++cell)
                if (std::isfinite(known[cell]))
                    mark(cell);
        }
    }

    // Сообщает дереву, что значение ячейки cell теперь известно.
    void mark(std::size_t cell) {
        if (!tree_positions_.empty())
            trees_.at(region(cell)).mark(tree_positions_[cell]);
    }

    // Находит до cap соседей ячейки cell среди известных значений known.
    // В out возвращает индексы от ближайшего соседа к дальнему.
    void nearest(std::size_t cell, std::size_t cap, const std::vector<double> &known,
                 std::vector<std::size_t> &out) {
        if (!tree_positions_.empty()) {
            trees_.at(region(cell)).nearest(tree_positions_[cell], cap, known, out);
            return;
        }
        const Index3 p = coordinates(grid_, cell); // Индексы цели по трём осям.
        candidates_.clear();
        double cutoff = search_limit + slack_; // Расстояние в квадрате, после которого можно прекратить перебор.
        // Проверяем каждый сдвиг offset, начиная с ближайшего.
        for (const auto &offset : offsets_) {
            if (offset.distance2 > cutoff)
                break;
            // Столбец x и ряд y возможного соседа.
            const auto x = std::size_t(p.x() + offset.x), y = std::size_t(p.y() + offset.y);
            const auto z = std::size_t(p.z() + offset.z); // Слой возможного соседа.
            if (x >= grid_.nx || y >= grid_.ny || z >= grid_.nz)
                continue;
            const auto other = x + grid_.nx * (y + grid_.ny * z); // Индекс соседа в массиве значений.
            if (!std::isfinite(known[other]))
                continue;
            // Квадрат расстояния по координатам ячеек для окончательного отбора.
            const double d2 = squared_length(positions_[cell] - positions_[other]);
            if (d2 > search_limit)
                continue;
            candidates_.emplace_back(d2, other);
            // После набора лимита досматриваем сдвиги с почти равным расстоянием.
            if (candidates_.size() == cap)
                cutoff = offset.distance2 + 2 * slack_;
        }
        std::sort(candidates_.begin(), candidates_.end());
        out.resize((std::min)(cap, candidates_.size()));
        // На место i в ответе записываем индекс соседа без расстояния.
        for (std::size_t i = 0; i < out.size(); ++i)
            out[i] = candidates_[i].second;
    }
};

// Запоминает связь для часто встречающихся сдвигов на время одного расчёта.
class CorrelationCache {
    const Model &model_;        // Модель для вычисления новых значений.
    Vector step_;               // Шаги сетки для перевода сдвигов в длины.
    Index3 radius_, width_;     // Пределы сдвигов и размеры таблицы по осям.
    std::vector<double> table_; // Значения корреляции. Минус единица означает пустое место.

public:
    // Выделяет таблицу коротких сдвигов для сетки grid и модели model.
    CorrelationCache(const Grid &grid, const Model &model)
        : model_(model), step_(to_eigen(grid.spacing)),
          radius_(last_indices(grid).cwiseMin(Index3(32, 32, 8))),
          width_(2 * radius_ + Index3::Ones()), table_(std::size_t(width_.prod()), -1.) {}

    // Возвращает корреляцию по сдвигу lag в ячейках. Знаки важны при повороте осей.
    double operator()(const Index3 &lag) {
        // Вычисляет связь напрямую, если в таблице ещё нет ответа.
        const auto compute = [&] { return model_.correlation(lag.cast<double>().cwiseProduct(step_)); };
        if ((lag.array().abs() > radius_.array()).any())
            return compute();
        const Index3 index = lag + radius_; // Индексы в таблице со смещённым началом.
        // Ссылка на место для результата, чтобы повторно его не вычислять.
        auto &value = table_[index.x() + width_.x() * (index.y() + width_.y() * index.z())];
        if (value < 0)
            value = compute();
        return value;
    }
};

// Прогноз по известным соседям для одной ячейки.
struct Conditional {
    double mean, variance; // Ожидаемое значение и оставшаяся дисперсия.
};

// Рабочая память для кригинга. Используем её повторно на каждом шаге.
class KrigingWorkspace {
    const Grid &grid_;              // Сетка для определения координат соседей.
    const Model &model_;            // Модель связи и общий разброс.
    CorrelationCache correlation_;  // Таблица ранее вычисленных корреляций.
    std::vector<Index3> locations_; // Координаты выбранных соседей в ячейках.
    Eigen::MatrixXd matrix_, rhs_;  // Матрица связей соседей и столбцы для решения.

    // Собирает систему для цели cell по индексам neighbors и значениям known.
    // Вычитает уровень center. Для обычного кригинга ordinary добавляет столбец единиц.
    Eigen::Index assemble(std::size_t cell, const std::vector<std::size_t> &neighbors,
                          const std::vector<double> &known, double center, bool ordinary) {
        const auto count = neighbors.size(); // Число выбранных соседей.
        if (count > locations_.size()) {
            // Предел числа элементов по размеру индекса и доступному диапазону адресов.
            constexpr auto max_entries = (std::min)(std::size_t((std::numeric_limits<Eigen::Index>::max)()),
                                                     (std::numeric_limits<std::size_t>::max)() / sizeof(double));
            if (count > max_entries / count)
                throw std::length_error("SGS kriging matrix too large");
            const auto capacity = static_cast<Eigen::Index>(count); // Новая вместимость буферов.
            matrix_.resize(capacity, capacity);
            rhs_.resize(capacity, 3);
            locations_.resize(count);
        }
        const auto n = static_cast<Eigen::Index>(count); // Используемая часть буферов.
        const Index3 target_cell = coordinates(grid_, cell); // Координаты ячейки, которую рассчитываем.
        // Для соседа i запоминаем координаты один раз на всю систему.
        for (Eigen::Index i = 0; i < n; ++i)
            locations_[i] = coordinates(grid_, neighbors[i]);

        // В столбце j заполняем только диагональ и нижнюю часть матрицы.
        for (Eigen::Index j = 0; j < n; ++j) {
            matrix_(j, j) = 1.;
            // Строка i хранит связь соседа i с соседом j.
            for (Eigen::Index i = j + 1; i < n; ++i)
                matrix_(i, j) = correlation_(locations_[i] - locations_[j]);
            // Первые два столбца содержат связь с целью и отклонение от выбранного уровня.
            rhs_(j, 0) = correlation_(locations_[j] - target_cell);
            rhs_(j, 1) = known[neighbors[j]] - center;
        }
        if (ordinary)
            rhs_.col(2).head(n).setOnes();
        return n;
    }

public:
    // Готовит таблицу связей для сетки grid и модели model.
    KrigingWorkspace(const Grid &grid, const Model &model)
        : grid_(grid), model_(model), correlation_(grid, model) {}

    // По настройкам opt, соседям neighbors и их значениям known даёт прогноз для cell.
    Conditional condition(const Options &opt, std::size_t cell, const std::vector<std::size_t> &neighbors,
                          const std::vector<double> &known) {
        if (neighbors.empty())
            return {opt.mean, model_.sill};
        const bool ordinary = opt.kriging == Kriging::ordinary; // Нужно ли обеспечить сумму весов, равную единице.
        // Уровень отсчёта. В обычном кригинге достаточно взять значение первого соседа.
        const double center = ordinary ? known[neighbors.front()] : opt.mean;
        const auto n = assemble(cell, neighbors, known, center, ordinary); // Число строк в собранной системе.

        auto K = matrix_.topLeftCorner(n, n); // Рабочая часть матрицы связей между соседями.
        // Два столбца для простого кригинга или три для обычного.
        auto rhs = rhs_.topLeftCorner(n, ordinary ? 3 : 2);
        // Разложение Холецкого даёт треугольную матрицу для решения системы.
        Eigen::LLT<Eigen::Ref<Eigen::MatrixXd>, Eigen::Lower> chol(K);
        if (chol.info() != Eigen::Success)
            throw std::runtime_error("SGS covariance matrix not numerically positive definite");
        // Для каждого столбца j решаем систему с нижней частью разложения.
        for (Eigen::Index j = 0; j < rhs.cols(); ++j) {
            auto column = rhs.col(j); // Исходный столбец заменяем решением на месте.
            chol.matrixL().solveInPlace(column);
        }
        // Решения для двух столбцов — связей с целью и отклонений соседей.
        const auto target = rhs.col(0), residual = rhs.col(1);
        const double squared = target.squaredNorm(); // Доля дисперсии, объяснённая соседями при простом кригинге.
        // Среднее и доля оставшейся дисперсии до поправки на неизвестное среднее.
        double mean = center + target.dot(residual), variance = 1 - squared;
        if (ordinary) {
            const auto ones = rhs.col(2); // Решение для столбца единиц.
            const double delta = 1 - target.dot(ones); // Сколько не хватает сумме весов до единицы.
            const double norm = ones.squaredNorm(); // Делитель для поправки весов.
            if (!(norm > 0 && std::isfinite(norm)))
                throw std::runtime_error("SGS unstable ordinary kriging");
            mean += (delta / norm) * ones.dot(residual);
            variance += (delta / norm) * delta;
        }
        // Допустимая ошибка округления, если дисперсия чуть меньше нуля.
        const double tolerance = 64 * std::numeric_limits<double>::epsilon() * double(n) * (1 + squared);
        if (!std::isfinite(variance) || variance < -tolerance)
            throw std::runtime_error("SGS invalid conditional variance; inspect covariance conditioning");
        variance = (std::max)(0.0, variance) * model_.sill;
        if (!std::isfinite(mean) || !std::isfinite(variance))
            throw std::overflow_error("SGS conditional moments overflow");
        return {mean, variance};
    }
};

// Уточняет прогноз по значению второй карты в той же ячейке.
class Colocated {
    Statistics secondary_;      // Среднее и разброс второй карты в активных ячейках.
    double rho_, mean_, scale_; // Связь карт, среднее и стандартное отклонение первой карты.

public:
    // По настройкам options и дисперсии sill готовит поправку от второй карты secondary.
    // Для оценки связи берёт опоры known только в активных областях regions.
    Colocated(const Options &options, double sill, const std::vector<double> &secondary,
              const std::vector<double> &known, const std::vector<int> &regions)
        : rho_(options.correlation_coefficient), mean_(options.mean), scale_(std::sqrt(sill)) {
        require(secondary.size() == known.size(), "SGS secondary grid size mismatch");
        // Все активные значения второй карты и две выборки в местах общих измерений.
        std::vector<double> active, primary_pairs, secondary_pairs;
        // Индекс i обозначает одну и ту же ячейку на обеих картах.
        for (std::size_t i = 0; i < secondary.size(); ++i) {
            if (!regions.empty() && regions[i] < 0) continue;
            require(std::isfinite(secondary[i]), "SGS secondary value is not finite");
            active.push_back(secondary[i]);
            if (options.estimate_correlation && std::isfinite(known[i])) {
                primary_pairs.push_back(known[i]);
                secondary_pairs.push_back(secondary[i]);
            }
        }
        secondary_ = gaussian_surface::marginal::statistics(active);
        require(secondary_.standard_deviation > 0, "SGS constant secondary grid");
        if (options.estimate_correlation)
            rho_ = gaussian_surface::marginal::correlation(primary_pairs, secondary_pairs);
        else
            require(std::abs(rho_) <= 1., "SGS correlation outside [-1,1]");
    }

    // Уточняет прогноз prior по значению secondary второй карты в текущей ячейке.
    Conditional condition(Conditional prior, double secondary) const {
        if (rho_ == 0.) return prior;
        // Отклонение второй карты в единицах её разброса.
        const double y = (secondary - secondary_.mean) / secondary_.standard_deviation;
        const double noise = 1. - rho_*rho_; // Доля разброса, которую связь карт не объясняет.
        if (noise == 0.) return {mean_ + scale_*rho_*y, 0.};
        // Отношение дисперсии прогноза к исходной дисперсии.
        const double relative = prior.variance / scale_ / scale_;
        const double denominator = noise + rho_*rho_*relative; // Общий вес двух источников неопределённости.
        const double gain = rho_*relative / denominator; // Вес поправки по второй карте.
        return {prior.mean + gain * (scale_*y - rho_*(prior.mean - mean_)),
                prior.variance * (noise / denominator)};
    }
};

// Заполняет проверенную сетку grid с моделью covariance и настройками options.
// Опоры hard сохраняем. Соседей берём только из своей области regions.
// Таблица transform меняет шкалу, base задаёт фон, secondary даёт вторую карту.
inline std::vector<double> simulate_field(const Grid &grid, const Covariance &covariance,
                                         Options options, const std::vector<CellData> &hard,
                                         const std::vector<int> &regions, const NormalScores *transform,
                                         const std::vector<double> *base, const std::vector<double> &secondary) {
    const std::size_t count = grid.nx * grid.ny * grid.nz; // Число мест в выходном массиве.
    require(!base || base->size() == count, "SGS base surface size mismatch");
    require(regions.empty() || regions.size() == count, "SGS region array size mismatch");
    require(std::isfinite(options.mean) && options.max_neighbors > 0 &&
                (options.kriging == Kriging::simple || options.kriging == Kriging::ordinary),
            "SGS invalid mean, kriging type or neighbor cap");
    gaussian_surface::marginal::validate(options);
    // Нужна ли общая шкала для заданного распределения.
    const bool use_scores = options.distribution != Distribution::gaussian;
    require(!transform || !use_scores, "SGS choose either a custom table or a distribution");
    Model model(covariance); // Подготовленные кривые связи между ячейками.
    // Возвращает область ячейки cell. Без разметки область одна.
    auto region = [&regions](std::size_t cell) { return regions.empty() ? 0 : regions[cell]; };
    // Рабочие значения. Пустую ячейку отмечаем как NaN, чтобы отличить её от нуля.
    std::vector<double> values(count, std::numeric_limits<double>::quiet_NaN());

    // Каждая опора datum содержит индекс ячейки и её исходное значение.
    for (const CellData &datum : hard) {
        require(datum.cell < count && region(datum.cell) >= 0,
                "SGS hard cell is invalid or inactive");
        require(std::isfinite(datum.value) && (!transform || transform->contains(datum.value)),
                "SGS hard value must be finite and within transform support");
        double &existing = values[datum.cell]; // Ранее записанное значение для проверки повторов.
        require(std::isnan(existing) || existing == datum.value,
                "SGS conflicting values in one cell");
        existing = datum.value;
    }

    std::vector<std::size_t> path; // Активные ячейки, для которых нужно получить значения.
    std::vector<double> samples;   // По одному отклонению на занятую ячейку для подбора распределения.
    if (use_scores)
        samples.reserve(hard.size());

    // Обрабатываем ячейку cell один раз, даже если на неё пришлось несколько опор.
    for (std::size_t cell = 0; cell < count; ++cell) {
        if (region(cell) < 0)
            continue;
        double &value = values[cell]; // Здесь заменим абсолютную отметку отклонением от базы.
        if (base)
            require(std::isfinite((*base)[cell]), "SGS active base elevation must be finite");
        if (std::isnan(value)) {
            path.push_back(cell);
            continue;
        }
        if (base) {
            value -= (*base)[cell];
            if (!std::isfinite(value)) {
                if (use_scores)
                    throw std::invalid_argument("SGS nonfinite distribution sample");
                throw std::overflow_error("SGS hard elevation residual overflow");
            }
        }
        if (use_scores)
            samples.push_back(value);
        else if (transform)
            value = transform->forward(value);
    }

    // Преобразование между рабочей и исходной шкалами.
    std::optional<gaussian_surface::marginal::ScoreTransform> scores;
    if (use_scores) {
        scores.emplace(options, std::move(samples));
        // Переводим каждое известное значение value в общую шкалу.
        for (double &value : values) {
            if (std::isnan(value))
                continue;
            value = scores->forward(value);
            require(std::isfinite(value), "SGS normal score overflow");
        }
        // Доли кривых уже учтены. В рабочей шкале среднее равно нулю, дисперсия — единице.
        model.sill = 1.;
        options.mean = 0.;
    }

    Neighborhood search(grid, options.search, regions, values); // Поиск уже заполненных соседей.
    std::optional<Colocated> colocated;                         // Поправка по второй карте, если она задана.
    if (options.colocated_cokriging)
        colocated.emplace(options, model.sill, secondary, values, regions);

    std::mt19937_64 rng(options.seed); // Общий генератор для порядка обхода и случайных значений.
    std::shuffle(path.begin(), path.end(), rng);
    std::normal_distribution<double> normal; // Случайное отклонение со средним 0 и дисперсией 1.
    std::vector<std::size_t> neighbors;      // Индексы соседей текущей цели.
    KrigingWorkspace solver(grid, model);    // Решатель, общий для всех шагов этой реализации.

    // Каждая ячейка cell после расчёта становится опорой для следующих.
    for (std::size_t cell : path) {
        search.nearest(cell, options.max_neighbors, values, neighbors);
        auto moments = solver.condition(options, cell, neighbors, values); // Среднее и дисперсия по соседям.
        if (colocated)
            moments = colocated->condition(moments, secondary[cell]);
        values[cell] = moments.mean + std::sqrt(moments.variance) * normal(rng);
        if (!std::isfinite(values[cell]))
            throw std::overflow_error("SGS simulated value overflow");
        search.mark(cell);
    }

    if (base || transform || scores) {
        // Возвращаем ячейку cell в исходную шкалу только после завершения всего пути.
        for (std::size_t cell : path) {
            if (scores)
                values[cell] = scores->inverse(values[cell]);
            else if (transform)
                values[cell] = transform->inverse(values[cell]);
            if (base)
                values[cell] += (*base)[cell];
            if (!std::isfinite(values[cell]))
                throw std::overflow_error("SGS back-transform overflow");
        }
        // Восстанавливаем каждую опору datum точно, без ошибки обратного преобразования.
        for (const CellData &datum : hard)
            values[datum.cell] = datum.value;
    }
    return values;
}
}

// Моделирует свойство на сетке grid. Быстрее всего меняется индекс по оси X.
// Модель covariance и настройки options задают связь и разброс. Значения hard закреплены.
// Регионы regions изолированы. Отрицательный номер оставляет ячейку пустой.
// Таблица transform задаёт свою шкалу, secondary — вторую карту той же сетки.
inline std::vector<double> simulate(const Grid &grid, const Covariance &covariance,
                                    const Options &options = {}, const std::vector<CellData> &hard = {},
                                    const std::vector<int> &regions = {},
                                    const NormalScores *transform = nullptr,
                                    const std::vector<double> &secondary = {}) {
    grid.validate();
    return detail::simulate_field(grid, covariance, options, hard, regions, transform, nullptr, secondary);
}

// Поверхность, заданная узлами с известным шагом.
struct SurfaceGrid {
    std::size_t nx, ny;    // Число узлов по горизонтали и вертикали.
    double x0, y0, dx, dy; // Координаты нижнего левого узла и шаги по двум осям.
};

// Строит поверхность на узлах grid слева направо, начиная с нижнего ряда.
// База base и опоры hard заданы в абсолютных отметках. Модель covariance и настройки options
// описывают отклонения от базы. Разметка regions и вторая карта secondary идут в том же порядке.
inline std::vector<double> simulate_surface(const SurfaceGrid &grid, const std::vector<double> &base,
                                            const Covariance &covariance, const Options &options = {},
                                            const std::vector<CellData> &hard = {},
                                            const std::vector<int> &regions = {},
                                            const std::vector<double> &secondary = {}) {
    // Один слой с центрами в узлах поверхности.
    const Grid layer{grid.nx, grid.ny, 1, {grid.x0, grid.y0, 0}, {grid.dx, grid.dy, 1}};
    layer.validate();
    return detail::simulate_field(layer, covariance, options, hard, regions, nullptr, &base, secondary);
}

// Поверхность, заданная внешними границами ячеек.
struct SurfaceCellGrid {
    std::size_t nx, ny;            // Число столбцов и рядов.
    double minx, maxx, miny, maxy; // Левая, правая, нижняя и верхняя границы в единицах точек.
};

// Контрольная точка с измеренной отметкой.
struct SurfacePoint {
    double x, y, value; // Координаты на карте и абсолютная отметка.
    double weight = 1;  // Вклад в среднее своей ячейки. Нулевой вес исключает точку.
};

namespace detail {

// Сетка и опоры после объединения точек одной ячейки.
struct SurfaceCells {
    Grid layer;                 // Слой с центрами ячеек поверхности.
    std::vector<CellData> hard; // Одно значение на каждую занятую ячейку.
};

// Привязывает точки points к ячейкам grid и вычисляет среднее с учётом весов.
inline SurfaceCells prepare_surface_cells(const SurfaceCellGrid &grid, const std::vector<SurfacePoint> &points) {
    require(grid.nx && grid.ny, "SGS surface cell counts must be positive");
    const double dx = (grid.maxx - grid.minx) / double(grid.nx); // Ширина ячейки.
    const double dy = (grid.maxy - grid.miny) / double(grid.ny); // Высота ячейки на карте.
    // Слой с первым центром на полшага от нижнего левого угла.
    const Grid layer{grid.nx, grid.ny, 1, {grid.minx + dx / 2, grid.miny + dy / 2, 0}, {dx, dy, 1}};
    layer.validate();

    // Ищет ячейку по координате coordinate между границами minimum и maximum.
    // Здесь step — шаг, count — число ячеек. На общей границе берём больший индекс.
    auto cell_index = [](double coordinate, double minimum, double maximum, double step,
                         std::size_t count) {
        if (!(coordinate >= minimum && coordinate <= maximum))
            throw std::out_of_range("SGS surface point outside grid");
        std::size_t first = 0, last = count; // Границы поиска индекса, правая не входит.
        while (last - first > 1) {
            const std::size_t middle = first + (last - first) / 2; // Проверяемая граница между ячейками.
            if (coordinate < std::fma(double(middle), step, minimum))
                last = middle;
            else
                first = middle;
        }
        return first;
    };

    // Среднее по точкам одной ячейки без накопления больших произведений.
    struct WeightedMean {
        double max_weight = 0; // Самый большой вес для приведения остальных к общей шкале.
        long double total = 0; // Сумма приведённых весов.
        long double mean = 0; // Текущая средняя отметка ячейки.

        // Добавляет отметку value с положительным весом weight.
        void add(double value, double weight) {
            if (weight > max_weight) {
                total *= static_cast<long double>(max_weight) / weight;
                max_weight = weight;
            }
            // Вес относительно наибольшего.
            const long double scaled_weight = static_cast<long double>(weight) / max_weight;
            const long double sum = total + scaled_weight; // Новый суммарный вес.
            const long double sample = value; // Отметка с повышенной точностью для вычисления среднего.
            // Новое среднее удерживаем между прежним средним и добавленной отметкой.
            const long double combined = (total / sum) * mean + (scaled_weight / sum) * sample;
            mean = std::clamp(combined, (std::min)(mean, sample), (std::max)(mean, sample));
            total = sum;
        }
    };

    std::map<std::size_t, WeightedMean> cells; // Накопители средних по индексам занятых ячеек.
    // Для каждой точки point проверяем данные и определяем ячейку.
    for (const SurfacePoint &point : points) {
        require(std::isfinite(point.value) && std::isfinite(point.weight) && point.weight >= 0,
                "SGS surface point needs a finite elevation and nonnegative finite weight");
        const auto ix = cell_index(point.x, grid.minx, grid.maxx, dx, grid.nx); // Столбец точки.
        const auto iy = cell_index(point.y, grid.miny, grid.maxy, dy, grid.ny); // Ряд точки.
        if (point.weight > 0)
            cells[iy * grid.nx + ix].add(point.value, point.weight);
    }

    std::vector<CellData> hard; // Готовые опоры в порядке индексов.
    hard.reserve(cells.size());
    // Из каждой записи cell берём индекс и среднюю отметку.
    for (const auto &cell : cells)
        hard.push_back({cell.first, static_cast<double>(cell.second.mean)});
    return {layer, std::move(hard)};
}
}

// Оценивает разброс точек points относительно базы base на сетке grid с разметкой regions.
// Каждая занятая ячейка даёт одно наблюдение независимо от числа точек.
inline Statistics estimate_statistics(const SurfaceCellGrid &grid, const std::vector<double> &base,
                                      const std::vector<SurfacePoint> &points, const std::vector<int> &regions = {}) {
    const auto cells = detail::prepare_surface_cells(grid, points); // Опоры после объединения точек в ячейках.
    detail::require(base.size() == grid.nx * grid.ny, "SGS base surface size mismatch");
    detail::require(regions.empty() || regions.size() == base.size(), "SGS region array size mismatch");
    std::vector<double> samples; // Отклонения от базы для оценки распределения.
    samples.reserve(cells.hard.size());
    // Для каждой опоры datum берём базу в центре той же ячейки.
    for (const auto &datum : cells.hard) {
        detail::require(regions.empty() || regions[datum.cell] >= 0, "SGS inactive control cell");
        const double value = datum.value - base[datum.cell]; // Отклонение опоры от базы.
        detail::require(std::isfinite(value), "SGS nonfinite distribution sample");
        samples.push_back(value);
    }
    return gaussian_surface::marginal::statistics(samples);
}

// Строит поверхность в центрах ячеек grid по базе base и контрольным точкам points.
// Модель covariance и настройки options описывают отклонения от базы.
// Регионы regions и вторая карта secondary следуют порядку результата.
// Порядок записи — слева направо, снизу вверх. Индекс равен iy * nx + ix.
// Обе внешние границы входят. Точки в одной ячейке объединяем с учётом весов.
inline std::vector<double> simulate_surface_cells(const SurfaceCellGrid &grid,
                                                  const std::vector<double> &base,
                                                  const std::vector<SurfacePoint> &points,
                                                  const Covariance &covariance,
                                                  const Options &options = {},
                                                  const std::vector<int> &regions = {},
                                                  const std::vector<double> &secondary = {}) {
    const auto cells = detail::prepare_surface_cells(grid, points); // Проверенная сетка и средние отметки опор.
    return detail::simulate_field(cells.layer, covariance, options, cells.hard, regions, nullptr, &base, secondary);
}

}
#endif
