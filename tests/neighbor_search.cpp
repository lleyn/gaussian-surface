#include <neighbor_search.h>

#include <cstddef>
#include <stdexcept>
#include <vector>

// Этот тест собирается без библиотеки поверхностей.
int main() {
    neighbor_search::KdTree<1> line;
    line.add({-1.}, 17);
    line.add({1.}, 8);
    line.add({0.}, 42, false);
    line.build();
    neighbor_search::Candidates found;
    line.nearest({0.}, {1, 1.}, found);
    if (found != neighbor_search::Candidates{{1., 8}}) {
        throw std::runtime_error("1D: неверный сосед при равенстве расстояний");
    }
    line.activate({0.}, 42);
    line.nearest({0.}, {1, 0.}, found);
    if (found != neighbor_search::Candidates{{0., 42}}) {
        throw std::runtime_error("1D: не найдена активированная точка");
    }

    neighbor_search::KdTree<4> space;
    space.add({0., 0., 0., 2.}, 3);
    space.add({1., 0., 0., 0.}, 7);
    space.build();
    std::vector<std::size_t> ids;
    space.nearest_indices({}, {2, 1.}, found, ids);
    if (ids != std::vector<std::size_t>{7}) {
        throw std::runtime_error("4D: нарушено ограничение по радиусу");
    }
}
