#ifndef NEIGHBOR_SEARCH_KD_TREE_H
#define NEIGHBOR_SEARCH_KD_TREE_H

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

// Поиск ближайших точек в пространстве размерности D. Требуется C++17.
namespace neighbor_search {

template <std::size_t D> using Position = std::array<double, D>;

// Радиус включительно, в единицах координат. При approximate допустимое
// расстояние до k-го соседа увеличивается на 10 %, заданный радиус сохраняется.
struct Query {
    std::size_t count = 0;
    double radius = std::numeric_limits<double>::infinity();
    bool approximate = false;
};

// Первая величина задаёт порядок по близости (расстояние или его квадрат).
// Вторая — исходный индекс. Массив принадлежит вызывающему коду и используется повторно.
using Candidate = std::pair<double, std::size_t>;
using Candidates = std::vector<Candidate>;

// В двух измерениях ключ равен расстоянию. std::hypot защищает от переполнения
// при возведении в квадрат. В остальных размерностях сравниваем квадраты расстояний.
template <std::size_t D> [[nodiscard]] inline double length_key(double length) noexcept {
    if constexpr (D == 2) {
        return std::abs(length);
    }
    return length * length;
}

template <std::size_t D>
[[nodiscard]] inline double squared_distance(const Position<D>& a, const Position<D>& b) noexcept {
    double sum = 0.;
    for (std::size_t d = 0; d < D; ++d) {
        const double delta = a[d] - b[d];
        sum += delta * delta;
    }
    return sum;
}

template <std::size_t D>
[[nodiscard]] inline double distance_key(const Position<D>& a, const Position<D>& b) noexcept {
    if constexpr (D == 2) {
        return std::hypot(a[0] - b[0], a[1] - b[1]);
    }
    return squared_distance(a, b);
}

// Каждой точке задают уникальный индекс. После всех вызовов add() вызывают build().
// Неактивную точку можно включить через activate() без перестройки дерева.
// Параллельное чтение допустимо после подготовки, с отдельными выходными буферами.
// Во время добавления, построения и активации нужен исключительный доступ.
template <std::size_t D> class KdTree {
    static_assert(D > 0);
    using Point = Position<D>;
    static constexpr double approximate_factor = 1.1;
    // Запас на округление разностей, двух квадратов, их суммы и сравнения
    // с границей. При сомнении проверяем через hypot без изменения радиуса.
    static constexpr double tie_roundoff = 16. * std::numeric_limits<double>::epsilon();

    struct Node {
        Point position;
        std::size_t id;
        std::size_t active_count = 0;
        unsigned axis = 0;
        bool active;
    };
    std::vector<Node> nodes_;
    bool built_ = true;

public:
    // В дереве одна запись на точку, включая неактивные. Дополнительного
    // массива ссылок нет, поддеревья занимают соседние диапазоны nodes_.
    [[nodiscard]] static constexpr std::size_t node_bytes() noexcept { return sizeof(Node); }

    void reserve(std::size_t count) { nodes_.reserve(count); }

    void add(const Point& position, std::size_t id, bool active = true) {
        for (double coordinate : position) {
            if (!std::isfinite(coordinate)) {
                throw std::invalid_argument("Координата точки должна быть конечной");
            }
        }
        nodes_.push_back({position, id, 0, 0, active});
        built_ = false;
    }

    // Медиана делит узлы пополам. В среднем O(N log N) времени,
    // дополнительно O(log N) памяти стека при фиксированной размерности.
    void build() {
        build_subtree(0, nodes_.size(), 0);
        built_ = true;
    }

    // Повторная активация безопасна. Увеличиваем счётчики только на пути к точке.
    void activate(const Point& position, std::size_t id) {
        validate_target(position);
        activate_node(0, nodes_.size(), position, id);
    }

    // Возвращаем до query.count активных точек. При равной длине выигрывает
    // меньший индекс. Порядок выдачи произвольный. Память результата O(count).
    void nearest(const Point& target, Query query, Candidates& out) const {
        out.clear();
        if (!query.count) {
            return;
        }
        if (!(query.radius >= 0.)) {
            throw std::invalid_argument("Неверно задан радиус поиска");
        }
        const double factor = query.approximate ? approximate_factor : 1.;
        validate_target(target);
        if constexpr (D != 2) {
            const double radius2 = query.radius * query.radius;
            if ((std::isnormal(radius2) || std::isinf(query.radius)) &&
                search_subtree<true>(target, query.count, radius2, factor * factor, out)) {
                return;
            }
            out.clear();
        }
        // Если квадрат теряет точность, сравниваем сами длины. Формат ключа сохраняем.
        search_subtree<false>(target, query.count, query.radius, factor, out);
        if (!out.empty() && std::isinf(out.front().first) &&
            out.size() < nodes_[nodes_.size() / 2].active_count) {
            select_distant(target, out);
        }
        if constexpr (D != 2) {
            for (auto& candidate : out) {
                candidate.first = length_key<D>(candidate.first);
            }
        }
    }

    // Один обход с уточнением расстояний. Отличие длины по координатам дерева
    // от уточнённой длины не должно превышать margin. В ответе — квадраты длин.
    template <class SquaredDistance>
    void nearest_refined(const Point& target, std::size_t count, double radius, double margin,
                         SquaredDistance distance2, Candidates& out) const {
        out.clear();
        if (!count) {
            return;
        }
        validate_target(target);
        const double radius2 = radius * radius;
        if (!(radius > 0. && std::isnormal(radius2) && margin >= 0.)) {
            throw std::invalid_argument(
                "Для уточнения нужен представимый квадрат радиуса и неотрицательный запас");
        }

        // Для любого r ≤ radius разность (r + margin)² − r² ограничена этим запасом.
        // При бесконечном запасе отключаем отсечение, уточняя каждую активную точку.
        const double padding = margin * (2. * radius + margin);
        const auto limit = [&] { return (out.size() == count ? out.front().first : radius2) + padding; };
        const auto offer = [&](const Node& node) {
            if (squared_distance(target, node.position) > limit()) {
                return;
            }
            const double key = distance2(node.id);
            if (!(key >= 0.)) {
                throw std::invalid_argument("Поиск: недопустимый квадрат уточнённого расстояния");
            }
            if (key <= radius2) {
                keep_nearest({key, node.id}, count, out);
            }
        };
        // Равенство оставляет шанс соседу с меньшим индексом по другую сторону плоскости.
        const auto visit_far = [&](double delta) { return delta * delta <= limit(); };
        traverse(0, nodes_.size(), target, offer, visit_far);
    }

    // Для запроса без радиуса можно сравнивать квадраты. Если выбор на границе
    // зависит от округления, повторяем весь запрос с исходной метрикой hypot.
    void nearest_indices(const Point& target, Query query, Candidates& scratch,
                         std::vector<std::size_t>& ids) const {
        scratch.clear();
        bool complete = false;
        if constexpr (D == 2) {
            if (query.count && std::isinf(query.radius) && query.radius > 0.) {
                validate_target(target);
                double rejected = query.radius;
                const double factor = query.approximate ? approximate_factor : 1.;
                complete = search_subtree<true>(target, query.count, query.radius, factor * factor, scratch,
                                                &rejected);
                if (complete && !scratch.empty() && ambiguous(rejected, scratch.front().first)) {
                    complete = false;
                }
            }
        }
        if (!complete) {
            nearest(target, query, scratch);
        }
        ids.resize(scratch.size());
        for (std::size_t i = 0; i < ids.size(); ++i) {
            ids[i] = scratch[i].second;
        }
    }

private:
    void validate_target(const Point& target) const {
        if (!built_) {
            throw std::logic_error("Поиск: после добавления точек необходимо вызвать build()");
        }
        for (double coordinate : target) {
            if (!std::isfinite(coordinate)) {
                throw std::invalid_argument("Координата запроса должна быть конечной");
            }
        }
    }

    // В двух измерениях чередуем оси. В остальных выбираем ось
    // с наибольшим разбросом координат в текущем поддереве.
    unsigned choose_axis(std::size_t first, std::size_t end, unsigned depth) const noexcept {
        if constexpr (D == 2) {
            return depth % 2;
        }
        Point low = nodes_[first].position;
        Point high = low;
        for (auto i = first + 1; i < end; ++i) {
            for (unsigned d = 0; d < D; ++d) {
                low[d] = (std::min)(low[d], nodes_[i].position[d]);
                high[d] = (std::max)(high[d], nodes_[i].position[d]);
            }
        }
        unsigned axis = 0;
        for (unsigned d = 1; d < D; ++d) {
            if (high[d] - low[d] > high[axis] - low[axis]) {
                axis = d;
            }
        }
        return axis;
    }

    // Для построения и активации нужен один строгий порядок без допуска.
    static bool precedes(const Point& position, std::size_t id, const Node& node, unsigned axis) noexcept {
        if (position[axis] == node.position[axis]) {
            return id < node.id;
        }
        return position[axis] < node.position[axis];
    }

    std::size_t build_subtree(std::size_t first, std::size_t end, unsigned depth) {
        if (first == end) {
            return 0;
        }
        const auto mid = first + (end - first) / 2;
        const auto axis = choose_axis(first, end, depth);
        const auto less = [axis](const Node& a, const Node& b) {
            return precedes(a.position, a.id, b, axis);
        };
        auto* nodes = nodes_.data();
        std::nth_element(nodes + first, nodes + mid, nodes + end, less);
        auto& node = nodes_[mid];
        node.axis = axis;
        const auto left_count = build_subtree(first, mid, depth + 1);
        const auto right_count = build_subtree(mid + 1, end, depth + 1);
        node.active_count = left_count + right_count + node.active;
        return node.active_count;
    }

    bool activate_node(std::size_t first, std::size_t end, const Point& position, std::size_t id) {
        if (first == end) {
            throw std::out_of_range("Точка не найдена в дереве поиска");
        }
        const auto mid = first + (end - first) / 2;
        auto& node = nodes_[mid];
        if (node.id == id) {
            if (node.active) {
                return false;
            }
            node.active = true;
        } else {
            const bool left = precedes(position, id, node, node.axis);
            if (!activate_node(left ? first : mid + 1, left ? mid : end, position, id)) {
                return false;
            }
        }
        ++node.active_count;
        return true;
    }

    static void keep_nearest(Candidate candidate, std::size_t count, Candidates& heap) {
        if (heap.size() < count) {
            heap.push_back(candidate);
        } else {
            if (candidate >= heap.front()) {
                return;
            }
            std::pop_heap(heap.begin(), heap.end());
            heap.back() = candidate;
        }
        std::push_heap(heap.begin(), heap.end());
    }

    static double distance(const Point& a, const Point& b) noexcept {
        if constexpr (D == 2) {
            return distance_key(a, b);
        }
        double length = 0.;
        for (std::size_t d = 0; d < D; ++d) {
            length = std::hypot(length, a[d] - b[d]);
        }
        return length;
    }

    // Сюда попадаем только при неограниченном радиусе, когда даже длина
    // k-го соседа больше DBL_MAX. Все конечные длины уже отобраны.
    void select_distant(const Point& target, Candidates& out) const {
        const auto count = out.size();
        while (!out.empty() && std::isinf(out.front().first)) {
            std::pop_heap(out.begin(), out.end());
            out.pop_back();
        }
        Candidates distant;
        // Масштабируем до вычитания. Даже противоположные координаты
        // у границы double оставляют запас для многомерной нормы.
        const double scale = std::ldexp(.25, -std::ilogb(std::sqrt(static_cast<double>(D))));
        for (const auto& node : nodes_) {
            if (!node.active || std::isfinite(distance(target, node.position))) {
                continue;
            }
            double length = 0.;
            for (std::size_t d = 0; d < D; ++d) {
                length = std::hypot(length, target[d] * scale - node.position[d] * scale);
            }
            keep_nearest({length, node.id}, count - out.size(), distant);
        }
        for (const auto& candidate : distant) {
            out.emplace_back(std::numeric_limits<double>::infinity(), candidate.second);
        }
        std::make_heap(out.begin(), out.end());
    }

    // Сначала обходим ближнюю половину. Её соседи могут сузить область поиска.
    template <class Offer, class VisitFar>
    void traverse(std::size_t first, std::size_t end, const Point& target, const Offer& offer,
                  const VisitFar& visit_far) const {
        if (first == end) {
            return;
        }
        const auto mid = first + (end - first) / 2;
        const auto& node = nodes_[mid];
        if (!node.active_count) {
            return;
        }
        if (node.active) {
            offer(node);
        }
        const double delta = target[node.axis] - node.position[node.axis];
        const bool left = delta < 0.;
        traverse(left ? first : mid + 1, left ? mid : end, target, offer, visit_far);
        if (visit_far(delta)) {
            traverse(left ? mid + 1 : first, left ? end : mid, target, offer, visit_far);
        }
    }

    template <bool Squared>
    bool search_subtree(const Point& target, std::size_t count, double radius_key, double pruning_factor,
                        Candidates& heap, double* rejected = nullptr) const {
        bool reliable = true;
        const auto offer = [&](const Node& node) {
            double key;
            if constexpr (Squared) {
                key = squared_distance(target, node.position);
                if (!std::isnormal(key) && target != node.position) {
                    reliable = false;
                    return;
                }
                if (rejected && heap.size() == count) {
                    *rejected = (std::min)(*rejected, (std::max)(key, heap.front().first));
                }
            } else {
                key = distance(target, node.position);
            }
            if (key <= radius_key) {
                keep_nearest({key, node.id}, count, heap);
            }
        };
        const auto visit_far = [&](double delta) {
            if (!reliable) {
                return false;
            }
            const double plane_key = Squared ? delta * delta : std::abs(delta);
            if (heap.size() < count) {
                return plane_key <= radius_key;
            }
            const double limit = heap.front().first;
            const double plane = plane_key * pruning_factor;
            if constexpr (Squared) {
                if (ambiguous(plane, limit)) {
                    if (pruning_factor > 1.) {
                        reliable = false;
                    }
                    return reliable;
                }
            }
            return plane <= limit;
        };
        traverse(0, nodes_.size(), target, offer, visit_far);
        return reliable;
    }

    static bool ambiguous(double key, double cutoff) noexcept {
        return std::abs(key - cutoff) <= tie_roundoff * cutoff;
    }
};

} // namespace neighbor_search
#endif // NEIGHBOR_SEARCH_KD_TREE_H
