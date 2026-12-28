#pragma once

#include "../neighbor_search.h"

#include <memory>
#include <type_traits>

namespace gaussian_surface {
namespace spatial = ::neighbor_search;

namespace detail {

// Только для пользовательских индексов. Реализация алгоритмов остаётся в .cpp,
// даже если тип дерева определён в приложении.
template <std::size_t D> struct ExternalSearch {
    using Point = spatial::Position<D>;
    using Factory = std::unique_ptr<ExternalSearch> (*)();

    virtual ~ExternalSearch() = default;
    virtual void add(const Point&, std::size_t, bool) = 0;
    virtual void build() = 0;
    virtual void activate(const Point&, std::size_t) = 0;
    virtual void nearest(const Point&, spatial::Query, spatial::Candidates&) const = 0;
};

template <std::size_t D, class Search> constexpr typename ExternalSearch<D>::Factory search_factory() {
    if constexpr (std::is_same_v<Search, spatial::KdTree<D>>) {
        return nullptr;
    } else {
        using Point = spatial::Position<D>;
        struct Adapter final : ExternalSearch<D> {
            Search tree;

            void add(const Point& p, std::size_t id, bool active) override { tree.add(p, id, active); }
            void build() override { tree.build(); }
            void activate(const Point& p, std::size_t id) override {
                if constexpr (D == 3) {
                    tree.activate(p, id);
                }
            }
            void nearest(const Point& p, spatial::Query query, spatial::Candidates& result) const override {
                tree.nearest(p, query, result);
            }
        };
        return []() -> std::unique_ptr<ExternalSearch<D>> { return std::make_unique<Adapter>(); };
    }
}

} // namespace detail
} // namespace gaussian_surface
