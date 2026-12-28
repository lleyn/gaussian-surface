#pragma once

#include <neighbor_search.h>

#include <algorithm>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace gaussian_surface {

// SGS активирует точки по мере обхода. GRFS использует неизменяемый индекс.
// Только пользовательскому дереву нужен виртуальный интерфейс на границе с .cpp.
template <std::size_t D> class SearchAdapter {
public:
    using Default = neighbor_search::KdTree<D>;
    using Point = neighbor_search::Position<D>;
    using Query = neighbor_search::Query;
    using Candidates = neighbor_search::Candidates;

private:
    struct External {
        virtual ~External() = default;
        virtual void add(const Point&, std::size_t, bool) = 0;
        virtual void build() = 0;
        virtual void activate(const Point&, std::size_t) = 0;
        virtual void nearest(const Point&, Query, Candidates&) const = 0;
    };

    Default tree_;
    std::unique_ptr<External> external_;

public:
    using Factory = std::unique_ptr<External> (*)();

    template <class Search> static constexpr Factory factory() {
        if constexpr (std::is_same_v<Search, Default>) {
            return nullptr;
        } else {
            struct Adapter final : External {
                Search tree;

                void add(const Point& p, std::size_t id, bool active) override { tree.add(p, id, active); }
                void build() override { tree.build(); }
                void activate(const Point& p, std::size_t id) override {
                    if constexpr (D == 3) {
                        tree.activate(p, id);
                    }
                }
                void nearest(const Point& p, Query query, Candidates& out) const override {
                    tree.nearest(p, query, out);
                }
            };
            return []() -> std::unique_ptr<External> { return std::make_unique<Adapter>(); };
        }
    }

    explicit SearchAdapter(Factory create) : external_(create ? create() : nullptr) {}

    void add(const Point& point, std::size_t id, bool active) {
        if (external_) {
            external_->add(point, id, active);
        } else {
            tree_.add(point, id, active);
        }
    }

    void build() {
        if (external_) {
            external_->build();
        } else {
            tree_.build();
        }
    }

    void activate(const Point& point, std::size_t id) {
        if (external_) {
            external_->activate(point, id);
        } else {
            tree_.activate(point, id);
        }
    }

    // SGS уточняет расстояния в координатах сетки. У стороннего индекса запрашиваем
    // всю окрестность, чтобы сохранить порядок при равных расстояниях на границе.
    template <class Distance, class Valid>
    void nearest_refined(const Point& target, Query query, double margin, std::size_t total,
                         Distance distance2, Valid valid, Candidates& out) const {
        if (!external_) {
            tree_.nearest_refined(target, query.count, query.radius, margin, distance2, out);
            std::sort(out.begin(), out.end());
            return;
        }
        out.clear();
        external_->nearest(target, {total, query.radius + margin}, out);
        for (auto& [key, id] : out) {
            if (!(key >= 0.) || id >= total || !valid(id)) {
                throw std::invalid_argument("SGS: Внешний поиск вернул неверного соседа");
            }
            key = distance2(id);
        }
        const auto count = (std::min)(query.count, out.size());
        std::partial_sort(out.begin(), out.begin() + static_cast<std::ptrdiff_t>(count), out.end());
        out.resize(count);
    }

    // GRFS сравнивает наборы по индексам, чтобы повторно использовать разложение матрицы.
    void nearest_indices(const Point& target, Query query, std::size_t total, Candidates& scratch,
                         std::vector<std::size_t>& ids) const {
        if (!external_) {
            tree_.nearest_indices(target, query, scratch, ids);
        } else {
            scratch.clear();
            external_->nearest(target, query, scratch);
            ids.resize(scratch.size());
            std::transform(scratch.begin(), scratch.end(), ids.begin(),
                           [](const auto& c) { return c.second; });
        }
        std::sort(ids.begin(), ids.end());
        if (external_ && (ids.size() != query.count || ids.empty() || ids.back() >= total ||
                          std::adjacent_find(ids.begin(), ids.end()) != ids.end())) {
            throw std::invalid_argument("GRFS: Внешний поиск вернул неверный набор соседей");
        }
    }
};

} // namespace gaussian_surface
