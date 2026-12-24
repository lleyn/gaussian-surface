#ifndef GAUSSIAN_SURFACE_NEIGHBOR_SEARCH_H
#define GAUSSIAN_SURFACE_NEIGHBOR_SEARCH_H

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

// Общий поиск по координатам. Индекс точки назначает вызывающий алгоритм.
namespace gaussian_surface::spatial {

template<std::size_t D>
using Position = std::array<double, D>;

struct Query {
    std::size_t count;
    double radius = std::numeric_limits<double>::infinity();
    bool approximate = false;
};

// Первая величина задаёт порядок по близости (расстояние или его квадрат).
// Вторая — исходный индекс. Массив принадлежит вызывающему коду и используется повторно.
using Candidate = std::pair<double, std::size_t>;
using Candidates = std::vector<Candidate>;

// Для карты hypot защищает от переполнения. В нормированных координатах SGS
// сравниваем квадраты без потери точности при извлечении корня.
template<std::size_t D>
inline double length_key(double length) {
    if constexpr (D == 2) return std::abs(length);
    return length * length;
}

template<std::size_t D>
inline double distance_key(const Position<D>& a, const Position<D>& b) {
    if constexpr (D == 2) return std::hypot(a[0] - b[0], a[1] - b[1]);
    double result = 0.;
    for (std::size_t d = 0; d < D; ++d) result += length_key<D>(a[d] - b[d]);
    return result;
}

// Сначала добавляем все координаты, затем один раз строим дерево.
// В GRFS все точки известны сразу. SGS открывает их по мере обхода сетки.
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

    void build() { split(0, nodes_.size(), 0); }

    // Повторная активация безопасна. Увеличиваем счётчики только на пути к точке.
    void activate(const Point& position, std::size_t id) {
        activate(0, nodes_.size(), position, id);
    }

    void nearest(const Point& position, Query query, Candidates& out) const {
        out.clear();
        if (!query.count) return;
        if (!(query.radius >= 0.)) throw std::invalid_argument("Неверно задан радиус поиска");
        const double factor = query.approximate ? 1.1 : 1.;
        visit(0, nodes_.size(), position, query.count, length_key<D>(query.radius), length_key<D>(factor), out);
    }

private:
    // На карте чередуем оси, сохраняя порядок приближённого поиска GRFS.
    // В объёме делим по самой длинной оси, чтобы не резать плоский слой по Z.
    unsigned split_axis(std::size_t first, std::size_t end, unsigned depth) const {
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

    static bool before(const Point& p, std::size_t id, const Node& n, unsigned axis) {
        return p[axis] == n.position[axis] ? id < n.id : p[axis] < n.position[axis];
    }

    std::size_t split(std::size_t first, std::size_t end, unsigned depth) {
        if (first == end) return 0;
        const auto mid = first + (end - first) / 2;
        const auto axis = split_axis(first, end, depth);
        auto less = [axis](const Node& a, const Node& b) {
            return before(a.position, a.id, b, axis);
        };
        std::nth_element(nodes_.begin() + first, nodes_.begin() + mid, nodes_.begin() + end, less);
        auto& node = nodes_[mid];
        node.axis = axis;
        node.active_count = node.active + split(first, mid, depth + 1) + split(mid + 1, end, depth + 1);
        return node.active_count;
    }

    bool activate(std::size_t first, std::size_t end, const Point& p, std::size_t id) {
        if (first == end) throw std::out_of_range("Точка не найдена в дереве поиска");
        const auto mid = first + (end - first) / 2;
        auto& node = nodes_[mid];
        if (node.id == id) {
            if (node.active) return false;
            node.active = true;
        } else {
            const bool left = before(p, id, node, node.axis);
            if (!activate(left ? first : mid + 1, left ? mid : end, p, id)) return false;
        }
        ++node.active_count;
        return true;
    }

    static void consider(Candidate candidate, std::size_t count, Candidates& heap) {
        if (heap.size() < count) {
            heap.push_back(candidate);
        } else {
            if (candidate >= heap.front()) return;
            std::pop_heap(heap.begin(), heap.end());
            heap.back() = candidate;
        }
        std::push_heap(heap.begin(), heap.end());
    }

    void visit(std::size_t first, std::size_t end, const Point& p, std::size_t count,
               double limit, double factor, Candidates& heap) const {
        if (first == end) return;
        const auto mid = first + (end - first) / 2;
        const auto& node = nodes_[mid];
        if (!node.active_count) return;
        if (node.active) {
            const double distance = distance_key(p, node.position);
            if (distance <= limit) consider({distance, node.id}, count, heap);
        }
        const double delta = p[node.axis] - node.position[node.axis];
        const bool left = delta < 0;
        visit(left ? first : mid + 1, left ? mid : end, p, count, limit, factor, heap);
        // Пока соседей мало, приближённый поиск тоже проверяет весь заданный радиус.
        const double plane = length_key<D>(delta);
        if (heap.size() == count ? plane * factor <= heap.front().first : plane <= limit)
            visit(left ? mid + 1 : first, left ? end : mid, p, count, limit, factor, heap);
    }
};

} // namespace gaussian_surface::spatial
#endif // GAUSSIAN_SURFACE_NEIGHBOR_SEARCH_H
