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

template<std::size_t D>
using Position = std::array<double, D>;

// Радиус задаётся в единицах координат. В приближённом режиме допустим запас 10 %.
struct Query {
    std::size_t count;
    double radius = std::numeric_limits<double>::infinity();
    bool approximate = false;
};

// Первая величина задаёт порядок по близости (расстояние или его квадрат).
// Вторая — исходный индекс. Массив принадлежит вызывающему коду и используется повторно.
using Candidate = std::pair<double, std::size_t>;
using Candidates = std::vector<Candidate>;

// В двух измерениях ключ равен расстоянию. std::hypot защищает от переполнения
// при возведении в квадрат. В остальных размерностях сравниваем квадраты расстояний.
template<std::size_t D>
inline double length_key(double length) {
    if constexpr (D == 2) return std::abs(length);
    return length * length;
}

template<std::size_t D>
inline double squared_distance(const Position<D>& a, const Position<D>& b) {
    double sum = 0.;
    for (std::size_t d = 0; d < D; ++d) {
        const double delta = a[d] - b[d];
        sum += delta * delta;
    }
    return sum;
}

template<std::size_t D>
inline double distance_key(const Position<D>& a, const Position<D>& b) {
    if constexpr (D == 2) return std::hypot(a[0] - b[0], a[1] - b[1]);
    return squared_distance(a, b);
}

// Каждой точке задают уникальный индекс. После всех вызовов add() вызывают build().
// Неактивную точку можно включить через activate() без перестройки дерева.
template<std::size_t D>
class KdTree {
    static_assert(D > 0);
    using Point = Position<D>;

    struct Node {
        Point position;
        std::size_t id;
        std::size_t active_count = 0;
        unsigned axis = 0;
        bool active;
    };
    std::vector<Node> nodes_;

public:
    void add(const Point& position, std::size_t id, bool active = true) {
        for (double coordinate : position)
            if (!std::isfinite(coordinate)) throw std::invalid_argument("Координата точки должна быть конечной");
        nodes_.push_back({position, id, 0, 0, active});
    }

    void build() { build_subtree(0, nodes_.size(), 0); }

    // Повторная активация безопасна. Увеличиваем счётчики только на пути к точке.
    void activate(const Point& position, std::size_t id) {
        activate_node(0, nodes_.size(), position, id);
    }

    // Возвращаем до query.count точек в заданном радиусе. Порядок выдачи произвольный.
    void nearest(const Point& target, Query query, Candidates& out) const {
        out.clear();
        if (!query.count) return;
        if (!(query.radius >= 0.)) throw std::invalid_argument("Неверно задан радиус поиска");
        const double factor = query.approximate ? 1.1 : 1.;
        for (double coordinate : target)
            if (!std::isfinite(coordinate)) throw std::invalid_argument("Координата запроса должна быть конечной");
        if constexpr (D != 2) {
            const double radius2 = query.radius * query.radius;
            if ((std::isnormal(radius2) || std::isinf(query.radius)) &&
                search_subtree<true>(0, nodes_.size(), target, query.count, radius2, factor * factor, out))
                return;
            out.clear();
        }
        // Если квадрат теряет точность, сравниваем сами длины. Формат ключа сохраняем.
        search_subtree<false>(0, nodes_.size(), target, query.count, query.radius, factor, out);
        if constexpr (D != 2)
            for (auto& candidate : out) candidate.first = length_key<D>(candidate.first);
    }

    // Для запроса без радиуса можно сравнивать квадраты. Если выбор на границе
    // зависит от округления, повторяем весь запрос с исходной метрикой hypot.
    void nearest_indices(const Point& target, Query query, Candidates& scratch,
                         std::vector<std::size_t>& ids) const {
        scratch.clear();
        bool complete = false;
        if constexpr (D == 2) {
            if (query.count && query.radius == std::numeric_limits<double>::infinity()) {
                double rejected = query.radius;
                complete = search_subtree<true>(0, nodes_.size(), target, query.count, query.radius,
                                                query.approximate ? 1.1 * 1.1 : 1., scratch, &rejected);
                if (complete && !scratch.empty() && ambiguous(rejected, scratch.front().first)) complete = false;
            }
        }
        if (!complete) nearest(target, query, scratch);
        ids.resize(scratch.size());
        for (std::size_t i = 0; i < ids.size(); ++i) ids[i] = scratch[i].second;
    }

private:
    // В двух измерениях чередуем оси. В остальных выбираем ось
    // с наибольшим разбросом координат в текущем поддереве.
    unsigned choose_axis(std::size_t first, std::size_t end, unsigned depth) const {
        if constexpr (D == 2) return depth % 2;
        Point low = nodes_[first].position, high = low;
        for (auto i = first + 1; i < end; ++i) {
            for (unsigned d = 0; d < D; ++d) {
                low[d] = (std::min)(low[d], nodes_[i].position[d]);
                high[d] = (std::max)(high[d], nodes_[i].position[d]);
            }
        }
        unsigned axis = 0;
        for (unsigned d = 1; d < D; ++d)
            if (high[d] - low[d] > high[axis] - low[axis]) axis = d;
        return axis;
    }

    static bool precedes(const Point& position, std::size_t id, const Node& node, unsigned axis) {
        if (position[axis] == node.position[axis]) return id < node.id;
        return position[axis] < node.position[axis];
    }

    std::size_t build_subtree(std::size_t first, std::size_t end, unsigned depth) {
        if (first == end) return 0;
        const auto mid = first + (end - first) / 2;
        const auto axis = choose_axis(first, end, depth);
        auto less = [axis](const Node& a, const Node& b) {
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
        if (first == end) throw std::out_of_range("Точка не найдена в дереве поиска");
        const auto mid = first + (end - first) / 2;
        auto& node = nodes_[mid];
        if (node.id == id) {
            if (node.active) return false;
            node.active = true;
        } else {
            const bool left = precedes(position, id, node, node.axis);
            if (!activate_node(left ? first : mid + 1, left ? mid : end, position, id)) return false;
        }
        ++node.active_count;
        return true;
    }

    static void keep_nearest(Candidate candidate, std::size_t count, Candidates& heap) {
        if (heap.size() < count) {
            heap.push_back(candidate);
        } else {
            if (candidate >= heap.front()) return;
            std::pop_heap(heap.begin(), heap.end());
            heap.back() = candidate;
        }
        std::push_heap(heap.begin(), heap.end());
    }

    static double distance(const Point& a, const Point& b) {
        if constexpr (D == 2) return distance_key(a, b);
        double length = 0.;
        for (std::size_t d = 0; d < D; ++d)
            length = std::hypot(length, a[d] - b[d]);
        return length;
    }

    template<bool Squared>
    bool search_subtree(std::size_t first, std::size_t end, const Point& target, std::size_t count,
                        double radius_key, double pruning_factor, Candidates& heap, double* rejected = nullptr) const {
        if (first == end) return true;
        const auto mid = first + (end - first) / 2;
        const auto& node = nodes_[mid];
        if (!node.active_count) return true;
        if (node.active) {
            double key;
            if constexpr (Squared) {
                key = squared_distance(target, node.position);
                if (!std::isnormal(key) && target != node.position) return false;
                if (rejected && heap.size() == count)
                    *rejected = (std::min)(*rejected, (std::max)(key, heap.front().first));
            } else key = distance(target, node.position);
            if (key <= radius_key) keep_nearest({key, node.id}, count, heap);
        }
        const double delta = target[node.axis] - node.position[node.axis];
        const bool go_left = delta < 0;
        if (!search_subtree<Squared>(go_left ? first : mid + 1, go_left ? mid : end,
                       target, count, radius_key, pruning_factor, heap, rejected)) return false;
        // Пока соседей мало, приближённый поиск тоже проверяет весь заданный радиус.
        const double plane_key = Squared ? delta * delta : std::abs(delta);
        bool visit_other = plane_key <= radius_key;
        if (heap.size() == count) {
            const double limit = heap.front().first, plane = plane_key * pruning_factor;
            visit_other = plane <= limit;
            if constexpr (Squared) {
                if (ambiguous(plane, limit)) {
                    if (pruning_factor != 1.) return false;
                    visit_other = true;
                }
            }
        }
        return !visit_other || search_subtree<Squared>(go_left ? mid + 1 : first, go_left ? end : mid,
                           target, count, radius_key, pruning_factor, heap, rejected);
    }

    static bool ambiguous(double key, double cutoff) {
        return std::abs(key - cutoff) <= 16. * std::numeric_limits<double>::epsilon() * cutoff;
    }
};

} // namespace neighbor_search
#endif // NEIGHBOR_SEARCH_KD_TREE_H
