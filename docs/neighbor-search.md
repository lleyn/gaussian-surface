# Поиск соседей для SGS и GRFS

[neighbor_search.h](../include/gaussian_surface/neighbor_search.h) содержит шаблон `gaussian_surface::spatial::KdTree<D>`. Для самого дерева достаточно C++17. Индекс принадлежит вызывающему коду и сохраняется при перестановке точек внутри дерева.

## Прямой вызов

```cpp
#include <gaussian_surface/neighbor_search.h>
#include <iostream>

int main() {
    namespace ns = gaussian_surface::spatial;
    ns::KdTree<2> tree;
    tree.add({0., 0.}, 17);
    tree.add({5., 0.}, 23, false);
    tree.add({9., 0.}, 42);
    tree.build();

    ns::Candidates result;
    const ns::Query query{2, 6., false};
    tree.nearest({4., 0.}, query, result);    // Доступны 17 и 42.
    tree.activate({5., 0.}, 23);
    tree.nearest({4., 0.}, query, result);    // Доступны 23 и 17.
    std::sort(result.begin(), result.end());
    for (const auto& [key, id] : result)
        std::cout << id << " " << key << '\n';
}
```

`Query` задаёт лимит соседей, радиус включительно и разрешение приближённого поиска. По умолчанию радиус бесконечный, поиск точный. При равных расстояниях приоритет имеет меньший индекс. В приближённом режиме расстояние до последнего выбранного соседа может быть больше точного максимум на 10 %. Ограничение радиуса сохраняется.

## Как подключить собственный класс

Рабочий пример [LinearSearch](../examples/linear_search.h) перебирает все доступные точки. Его можно заменить адаптером к собственному индексу. Класс создаётся без аргументов. Выбор выполняется при компиляции.

```cpp
#include <gaussian_surface/sgs.h>
#include <gaussian_surface/surface_grfs.h>
#include "linear_search.h"

int main() {
    const std::vector<surface_grfs::Point> points{{0, 0, 12}, {3, 0, 16}, {0, 3, 18}};
    surface_grfs::Options opt;
    opt.search_mode = surface_grfs::SearchMode::local;
    opt.max_neighbors = 2;
    surface_grfs::BasicSimulator<example::LinearSearch<2>> model(
        {4, 4, 0, 0, 1, 1}, {}, points, {}, opt);
    const auto a = model.generate(42);

    const sgs::SurfaceCellGrid grid{4, 4, 0, 4, 0, 4};
    const std::vector<double> base(16, 10.);
    const auto b = sgs::simulate_surface_cells<example::LinearSearch<3>>(
        grid, base, {{.5, .5, 12., 1.}}, {});
    return a.size() == b.size() ? 0 : 1;
}
```

Для сборки этого примера в CMake подключите `gaussian_surface::sgs`, `gaussian_surface::grfs` и добавьте `examples` к путям поиска заголовков. Без указания шаблона сохраняются вызовы `surface_grfs::Simulator`, `sgs::simulate(...)`, `sgs::simulate_surface(...)` и `sgs::simulate_surface_cells(...)`.

### Контракт поиска

Для размерности D используйте `Position<D>`, `Query` и `Candidates` из `gaussian_surface::spatial`.

| Метод | Действие |
|---|---|
| `void add(const Position<D>& p, std::size_t id, bool active)` | Сохранить координаты, уникальный индекс и признак известного значения. Скопируйте координаты, поскольку аргумент может быть временным. |
| `void build()` | Построить индекс один раз, когда все координаты переданы. |
| `void activate(const Position<D>& p, std::size_t id)` | Включить точку в дальнейший поиск. Нужен только SGS. |
| `void nearest(const Position<D>& p, Query q, Candidates& out) const` | Записать до `q.count` ближайших активных точек в радиусе `q.radius`. Возвращать уникальные пары `{ключ расстояния, id}` без повторения индексов. |

Порядок элементов в `out` произвольный. Память под результат переиспользуется. Для точного совпадения с деревом используйте `distance_key(p, point)` и сравнивайте с `length_key<D>(q.radius)`. На плоскости ключ равен расстоянию, в SGS равен квадрату расстояния. Для равных ключей выбирайте меньший `id` до ограничения числа соседей. Параметр `approximate` разрешает ускоренный поиск, точный ответ также допустим.

**GRFS** передаёт мировые XY и индексы подготовленных наблюдений после объединения дублей. Все они активны. Локальный поиск вызывается, если уникальных точек больше `max_neighbors`. Он возвращает ровно столько соседей, сколько запрошено. GRFS сортирует индексы и повторно использует решение, пока набор соседей совпадает. Когда часть соседей меняется, GRFS пересчитывает только ковариации пар с новыми точками и заново выполняет разложение. Для этого каждый вызов `generate` хранит два треугольных массива. При 12 соседях они вместе занимают 1248 байт. Для параллельных вызовов `generate` поиск должен допускать одновременное чтение.

**SGS** создаёт отдельный поиск на каждый активный регион. Координаты уже повёрнуты и поделены на полуоси поискового эллипсоида. Даже для поверхности это три координаты. Радиус равен единице с небольшим запасом на округление. Индекс совпадает с номером ячейки в общем массиве. После расчёта каждой ячейки SGS вызывает `activate`. Встроенный вариант может пользоваться таблицей смещений. При передаче другого типа поиска SGS всегда обращается к нему.
