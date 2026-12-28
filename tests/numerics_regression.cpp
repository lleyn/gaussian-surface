#include <gaussian_surface/surface_statistics.h>
#include <neighbor_search.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <exception>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

namespace {

namespace marginal = gaussian_surface::marginal;
using Normal = marginal::StandardNormal;
constexpr double largest = (std::numeric_limits<double>::max)();
constexpr double smallest = std::numeric_limits<double>::denorm_min();
constexpr double infinity = std::numeric_limits<double>::infinity();
constexpr double nan_value = std::numeric_limits<double>::quiet_NaN();

void check(bool ok, const char* message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

template <class Error, class Function> void rejects(Function call) {
    try {
        call();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error("Ожидалось исключение");
}

void check_statistics() {
    // σ²=Σ(x−μ)²/N. Даже если μ нельзя представить, расстояния до него равны 1.
    const std::vector<double> shifted{1.e16, 1.e16 + 2.};
    check(marginal::statistics(shifted).standard_deviation == 1., "Сдвиг изменил разброс");
    check(marginal::mean_offset(shifted) == 1., "Среднее смещение потеряно");
    const auto extreme = marginal::statistics({-largest, largest});
    check(extreme.mean == 0. && extreme.standard_deviation == largest, "Переполнение дисперсии");
    check(marginal::standard_deviation({-largest, largest}, 0.) == largest, "Переполнение нормы");
    check(marginal::statistics({-smallest, smallest}).standard_deviation == smallest,
          "Потерян малый разброс");
    check(marginal::statistics({-largest, 1., largest}).mean == 1. / 3., "Потеряно малое слагаемое");
    check(marginal::statistics({largest, largest}).mean == largest, "Переполнение среднего");

    // Коэффициент Пирсона инвариантен к независимому растяжению обеих осей.
    for (double scale : {smallest, 1., largest}) {
        const std::vector<double> x{-scale, 0., scale};
        check(marginal::correlation(x, {largest, 0., -largest}) == -1., "Отрицательная корреляция");
        check(marginal::correlation(x, {0., 1., 0.}) == 0., "Ортогональные переменные");
        check(marginal::correlation(x, {1.e16, 1.e16 + 2., 1.e16 + 4.}) == 1., "Сдвиг изменил корреляцию");
    }
    rejects<std::invalid_argument>([] { (void)marginal::statistics({}); });
    rejects<std::invalid_argument>([] { (void)marginal::statistics({0., nan_value}); });
    rejects<std::invalid_argument>([] { (void)marginal::correlation({0., 1.}, {infinity, 0.}); });
    rejects<std::invalid_argument>([] { (void)marginal::correlation({0., 1.}, {1., 1.}); });
}

struct Options {
    marginal::Distribution distribution = marginal::Distribution::normal;
    double mean = 0.;
    double standard_deviation = 1.;
    bool estimate_normal = false;
    std::optional<double> minimum;
    std::optional<double> maximum;
    bool minimum_relative = false;
    bool maximum_relative = false;
};

void check_transforms() {
    check(Normal::quantile(0.) == -infinity && Normal::quantile(1.) == infinity, "Квантили на концах");
    check(Normal::log_probability(-infinity, infinity) == 0., "Полная вероятность");
    check(Normal::log_probability(1., 1.) == -infinity, "Пустой интервал");
    for (double z : {-100., -36., -8., -1., 0., 1., 8.}) {
        const double log_p = Normal::log_cdf(z);
        check(std::abs(Normal::log_quantile(log_p) - z) < 1.e-12, "Ошибка квантиля в хвосте");
        check(Normal::logCdf(z) == log_p && Normal::logQuantile(log_p) == Normal::log_quantile(log_p),
              "Изменился старый API квантилей");
    }
    // В хвосте оба значения CDF в double совпадают. Масса интервала остаётся положительной.
    const double log_mass = Normal::logProbability(40., 40.1);
    check(std::isfinite(log_mass) && log_mass == Normal::log_probability(-40.1, -40.), "Симметрия хвостов");
    rejects<std::invalid_argument>([] { (void)Normal::quantile(-.1); });
    rejects<std::invalid_argument>([] { (void)Normal::log_quantile(1.); });
    rejects<std::invalid_argument>([] { (void)Normal::probability(1., 0.); });

    Options opt;
    opt.estimate_normal = true;
    const marginal::ScoreTransform shifted(opt, {1.e16, 1.e16 + 2.});
    for (double score : {-1., 1.}) {
        const double x = score < 0. ? 1.e16 : 1.e16 + 2.;
        check(shifted.forward(x) == score && shifted.inverse(score) == x, "Сдвиг изменил баллы");
    }
    opt.estimate_normal = false;
    opt.mean = -largest;
    opt.standard_deviation = largest;
    const marginal::ScoreTransform opposite(opt, {});
    check(opposite.forward(largest) == 2. && opposite.inverse(2.) == largest, "Переполнение балла");
    opt = {};
    opt.minimum = 40.;
    opt.maximum = 40.1;
    const marginal::ScoreTransform tail(opt, {});
    check(std::abs(tail.inverse(tail.forward(40.05)) - 40.05) < 1.e-12, "Усечение хвоста");

    opt = {};
    opt.distribution = marginal::Distribution::empirical;
    opt.minimum_relative = true;
    opt.minimum = 0.;
    const marginal::ScoreTransform empirical(opt, {-largest, largest});
    check(empirical.lower == -largest && empirical.upper == largest, "Относительные границы");
    std::vector<double> data{1., 2.};
    rejects<std::invalid_argument>([&] { (void)marginal::ScoreTransform(opt, data, {0., nan_value}); });
}

void check_search() {
    using namespace neighbor_search;
    KdTree<2> tree;
    Candidates candidates;
    std::vector<std::size_t> ids;
    tree.reserve(64);
    for (std::size_t i = 0; i < 64; ++i) {
        tree.add({static_cast<double>(i % 8), static_cast<double>(i / 8)}, i, i != 0);
    }
    rejects<std::logic_error>([&] { tree.nearest({0., 0.}, {1}, candidates); });
    tree.build();
    tree.nearest({0., 0.}, {1, 1.}, candidates);
    check(candidates == Candidates{{1., 1}}, "Равные расстояния должны разрешаться по индексу");
    tree.activate({0., 0.}, 0);
    tree.activate({0., 0.}, 0);
    for (bool approximate : {false, true}) {
        const Position<2> target{2.25, 4.5};
        Candidates reference;
        for (std::size_t i = 0; i < 64; ++i) {
            reference.emplace_back(
                std::hypot(static_cast<double>(i % 8) - target[0], static_cast<double>(i / 8) - target[1]),
                i);
        }
        std::sort(reference.begin(), reference.end());
        tree.nearest_indices(target, {12, infinity, approximate}, candidates, ids);
        check(ids.size() == 12, "Число соседей");
        const auto limit = reference[11].first * (approximate ? 1.1 : 1.);
        for (auto id : ids) {
            const auto entry = std::find_if(reference.begin(), reference.end(),
                                            [id](const Candidate& c) { return c.second == id; });
            check(entry != reference.end() && entry->first <= limit, "Нарушена точность поиска");
            if (!approximate) {
                check(entry < reference.begin() + 12, "Неверная выборка ближайших соседей");
            }
        }
    }
    rejects<std::invalid_argument>([&] { tree.nearest_indices({nan_value, 0.}, {1}, candidates, ids); });
    rejects<std::invalid_argument>([&] { tree.nearest({0., 0.}, {1, -1.}, candidates); });
    KdTree<3> small;
    small.add({2.e-200, 0., 0.}, 0);
    small.add({1.e-200, 0., 0.}, 1);
    small.build();
    small.nearest({0., 0., 0.}, {1}, candidates);
    check(candidates.size() == 1 && candidates.front().second == 1, "Потеря точности квадрата длины");
    rejects<std::invalid_argument>(
        [&] { small.nearest_refined({0., 0., 0.}, 1, 1., 0., [](std::size_t) { return -1.; }, candidates); });
}

} // namespace

int main() {
    try {
        check_statistics();
        check_transforms();
        check_search();
        std::cout << "NUMERICS OK\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
