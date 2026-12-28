#pragma once

#include <gaussian_surface/neighbor_search.h>

namespace gaussian_surface::detail {

// Встроенное дерево вызывается напрямую. В SGS индекс создаётся для каждого
// региона, в GRFS — один раз для всех точек наблюдения.
template <std::size_t D> struct SearchIndex {
    using Point = spatial::Position<D>;
    spatial::KdTree<D> tree;
    std::unique_ptr<ExternalSearch<D>> external;

    explicit SearchIndex(typename ExternalSearch<D>::Factory factory)
        : external(factory ? factory() : nullptr) {}

    void add(const Point& point, std::size_t id, bool active) {
        if (external) {
            external->add(point, id, active);
        } else {
            tree.add(point, id, active);
        }
    }

    void build() {
        if (external) {
            external->build();
        } else {
            tree.build();
        }
    }

    void activate(const Point& point, std::size_t id) {
        if (external) {
            external->activate(point, id);
        } else {
            tree.activate(point, id);
        }
    }
};

} // namespace gaussian_surface::detail
