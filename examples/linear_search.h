#pragma once

#include "neighbor_search.h"

// Пример внешнего поиска без дерева. Полный перебор удобен для проверки на малых сетках.
namespace example {

template<std::size_t D>
class LinearSearch {
    using Position = neighbor_search::Position<D>;
    struct Point {
        Position position;
        std::size_t id;
        bool active;
    };
    std::vector<Point> points_;

public:
    void add(const Position& position, std::size_t id, bool active) {
        points_.push_back({position, id, active});
    }

    void build() {}

    void activate(const Position&, std::size_t id) {
        for (auto& point : points_) {
            if (point.id == id) {
                point.active = true;
                return;
            }
        }
        throw std::out_of_range("Неизвестный индекс точки");
    }

    // Точный ответ допустим и при включённом приближённом поиске.
    void nearest(const Position& target, neighbor_search::Query query, neighbor_search::Candidates& result) const {
        result.clear();
        for (const auto& point : points_) {
            if (!point.active) continue;
            const double key = neighbor_search::distance_key(target, point.position);
            if (key <= neighbor_search::length_key<D>(query.radius)) result.emplace_back(key, point.id);
        }
        if (result.size() > query.count) {
            std::nth_element(result.begin(), result.begin() + query.count, result.end());
            result.resize(query.count);
        }
    }
};

} // namespace example
