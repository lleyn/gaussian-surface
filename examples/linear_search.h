#pragma once

#include <gaussian_surface/neighbor_search.h>

// Пример внешнего поиска без дерева. Полный перебор удобен для проверки на малых сетках.
namespace example {

namespace spatial = gaussian_surface::spatial;

template<std::size_t D>
class LinearSearch {
    using Position = spatial::Position<D>;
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
    void nearest(const Position& target, spatial::Query query, spatial::Candidates& result) const {
        result.clear();
        for (const auto& point : points_) {
            if (!point.active) continue;
            const double key = spatial::distance_key(target, point.position);
            if (key <= spatial::length_key<D>(query.radius)) result.emplace_back(key, point.id);
        }
        if (result.size() > query.count) {
            std::nth_element(result.begin(), result.begin() + query.count, result.end());
            result.resize(query.count);
        }
    }
};

} // namespace example
