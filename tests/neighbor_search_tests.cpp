#include <neighbor_search.h>
#include <gaussian_surface/neighbor_search.h>
#include "linear_search.h"
#include <gaussian_surface/surface_grfs.h>
#include <gaussian_surface/sgs.h>
#include <gaussian_surface/sgs_clean.h>
#include <gaussian_surface/sgs_no_comments.h>

#include <iostream>
#include <random>
#include <type_traits>

namespace {
namespace grfs = surface_grfs;

#ifdef GAUSSIAN_SURFACE_USE_COMPACT_SGS
static_assert(std::is_same_v<sgs::Grid, sgs::compact::Grid>);
#endif

static_assert(std::is_same_v<gaussian_surface::spatial::KdTree<2>, neighbor_search::KdTree<2>>);

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template<std::size_t D>
void compare_with_scan() {
    neighbor_search::KdTree<D> tree;
    example::LinearSearch<D> scan;
    std::mt19937 rng(89);
    std::vector<neighbor_search::Position<D>> points(131);
    for (std::size_t i = 0; i < points.size(); ++i) {
        for (auto& x : points[i]) x = double(rng() % 101) / 17.;
        tree.add(points[i], i, false);
        scan.add(points[i], i, false);
    }
    tree.build();
    scan.build();
    neighbor_search::Candidates got, expected;
    for (std::size_t i = 0; i < points.size(); ++i) {
        neighbor_search::Query query{i % 9, i % 2 ? 1.5 : 20.};
        tree.nearest(points[i], query, got);
        scan.nearest(points[i], query, expected);
        check(got.size() == expected.size(), "Неверное число активных соседей");
        std::sort(got.begin(), got.end());
        std::sort(expected.begin(), expected.end());
        check(got == expected, "Поиск расходится с полным перебором");
        tree.activate(points[i], i);
        tree.activate(points[i], i);
        scan.activate(points[i], i);
    }
}

void boundary_and_ties() {
    neighbor_search::KdTree<3> tree;
    neighbor_search::Candidates found;
    tree.nearest({}, {2}, found);
    check(found.empty(), "Пустое дерево вернуло точки");
    tree.add({1, 0, 0}, 11);
    tree.add({-1, 0, 0}, 7);
    tree.add({0, 0, 1}, 3);
    tree.add({0, 0, 0}, 20, false);
    tree.build();
    tree.nearest({}, {2, 1.}, found);
    std::sort(found.begin(), found.end());
    check(found == neighbor_search::Candidates{{1, 3}, {1, 7}}, "При равенстве расстояний важен индекс");
    tree.activate({}, 20);
    tree.nearest({}, {4, 0.}, found);
    check(found == neighbor_search::Candidates{{0, 20}}, "Поиск с нулевым радиусом");
}

template<std::size_t D>
struct External : example::LinearSearch<D> {
    static inline std::size_t calls = 0;
    void nearest(const neighbor_search::Position<D>& p, neighbor_search::Query q,
                 neighbor_search::Candidates& out) const {
        ++calls;
        example::LinearSearch<D>::nearest(p, q, out);
        std::reverse(out.begin(), out.end());
    }
};

struct DuplicateNeighbors : example::LinearSearch<2> {
    void nearest(const neighbor_search::Position<2>&, neighbor_search::Query,
                 neighbor_search::Candidates& out) const {
        out = {{0., 0}, {0., 0}};
    }
};

void external_grfs() {
    const grfs::Grid grid{8,5,0,0,1,1};
    const std::vector<grfs::Point> points{{6,3,7},{0,0,5},{0,0,5},{2.5,1,2},{7,4,0}};
    const grfs::Covariance cov{.2, {{grfs::Kernel::exponential, .8, 3., 1., 42.}}};
    grfs::Options opt;
    opt.search_mode = grfs::SearchMode::local;
    opt.kriging = grfs::Kriging::ordinary;
    opt.max_neighbors = 2;
    const grfs::Simulator original(grid, cov, points, {}, opt);
    const grfs::BasicSimulator<External<2>> custom(grid, cov, points, {}, opt);
    for (auto seed : {1, 2, 3})
        check(custom.generate(seed) == original.generate(seed), "Расхождение локального GRFS");
    check(External<2>::calls == 3 * grid.nx * grid.ny, "Внешний поиск не вызван в GRFS");
    const grfs::BasicSimulator<DuplicateNeighbors> invalid(grid, cov, points, {}, opt);
    bool rejected = false;
    try {
        invalid.generate(1);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    check(rejected, "Внешний поиск вернул один индекс дважды");
    opt.cache_local_weights = true;
    External<2>::calls = 0;
    const grfs::BasicSimulator<External<2>> cached(grid, cov, points, {}, opt);
    check(External<2>::calls == grid.nx * grid.ny, "Нужен один поиск на узел при подготовке");
    for (int seed : {1, 2, 3}) {
        const auto a = original.generate(seed), b = cached.generate(seed);
        for (std::size_t i = 0; i < a.size(); ++i)
            check(std::abs(a[i] - b[i]) < 1.e-11, "Кэш внешнего поиска расходится с обычным расчётом");
    }
    check(External<2>::calls == grid.nx * grid.ny, "Повторный поиск при использовании кэша");
    opt.max_neighbors = 4;
    External<2>::calls = 0;
    grfs::BasicSimulator<External<2>>(grid, cov, points, {}, opt).generate(1);
    check(!External<2>::calls, "При глобальном кригинге поиск не нужен");
}

void external_sgs() {
    const sgs::Grid grid{7,5,2};
    const std::vector<sgs::CellData> hard{{0, 12.}, {1, 5.}};
    const sgs::Covariance model{.2, {{sgs::Kernel::exponential, .8, {{4, 2, 3}, 15}}}};
    sgs::Options opt;
    opt.max_neighbors = 4;
    opt.search = {{5, 3, 2}, 24, 12, 4};
    std::vector<int> regions(grid.size());
    for (std::size_t i = 0; i < grid.size(); ++i) regions[i] = int(i % 2);
    regions[5] = -1;
    const auto normal = sgs::simulate(grid, model, opt, hard, regions);
    const auto custom = sgs::simulate<External<3>>(grid, model, opt, hard, regions);
    for (std::size_t i = 0; i < grid.size(); ++i)
        check(normal[i] == custom[i] || (i == 5 && std::isnan(custom[i])), "Расхождение SGS по областям");
    check(External<3>::calls == grid.size() - 3, "Пропущены обращения к внешнему поиску SGS");

    const sgs::SurfaceCellGrid cells{5,3,0,5,0,3};
    const std::vector<double> base(15, 1.);
    const std::vector<sgs::SurfacePoint> samples{{.5,.5,2.}};
    External<3>::calls = 0;
    const auto field = sgs::simulate_surface_cells<External<3>>(cells, base, samples, model, opt);
    check(field == sgs::simulate_surface_cells(cells, base, samples, model, opt), "Расхождение SGS по ячейкам");
    check(External<3>::calls == 14, "Готовые смещения подменили внешний поиск");
    const sgs::SurfaceGrid nodes{5,3,.5,.5,1,1};
    check(field == sgs::simulate_surface<External<3>>(nodes, base, model, opt, {{0, 2.}}),
          "Расхождение SGS по узлам");
}
} // namespace

int main() {
    try {
        compare_with_scan<1>();
        compare_with_scan<2>();
        compare_with_scan<3>();
        compare_with_scan<4>();
        compare_with_scan<10>();
        boundary_and_ties();
        external_grfs();
        external_sgs();
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
