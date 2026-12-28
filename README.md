# Моделирование гауссовых поверхностей

SGS последовательно моделирует значения в узлах или ячейках. GRFS готовит спектральную модель один раз и генерирует реализации для разных начальных значений генератора.

Ветка `compact-minimal-split` основана на [`compact-minimal-final` · `71fbed2`](https://github.com/lleyn/gaussian-surface/tree/71fbed2507bef615cd69bf1c464a5dba6b849b62). Вычисления собраны в статическую библиотеку C++17 без Qt. Заголовки приложения больше не подключают Eigen и PocketFFT. Оба пакета поставляются в `include/` и нужны только для сборки библиотеки.

| Назначение | Публичный заголовок | Реализация |
|---|---|---|
| SGS | [sgs_compact.h](include/gaussian_surface/sgs_compact.h) | [sgs_compact.cpp](src/sgs_compact.cpp) |
| GRFS | [grfs_compact.h](include/gaussian_surface/grfs_compact.h) | [grfs_compact.cpp](src/grfs_compact.cpp) |
| Статистика и распределения | [surface_statistics.h](include/gaussian_surface/surface_statistics.h) | [surface_statistics.cpp](src/surface_statistics.cpp) |

Шаблонное [дерево поиска](include/neighbor_search.h) поддерживает произвольную размерность. Для пользовательских индексов сохранены вызовы `sgs::simulate<Search>` и `surface_grfs::BasicSimulator<Search>`. Встроенное дерево используется напрямую. Общие детали геометрии и поиска находятся в `src/geometry.h` и `src/search_index.h`.

## Подключение к приложению

Если каталог библиотеки называется `gaussian-surface`, добавьте в CMake проекта следующие строки после создания цели `GeoOperations`.

```cmake
add_subdirectory(gaussian-surface)
target_link_libraries(GeoOperations PRIVATE gaussian_surface::gaussian_surface)
```

Для `CalculateGauss` доступны и короткие имена `"sgs_compact.h"` и `"grfs_compact.h"`. Уберите старые однофайловые версии из путей поиска, в том числе из каталога формы. Если у адаптера есть проверка `__has_include`, убедитесь, что она выбирает новые заголовки. Пересоберите приложение и библиотеку одним комплектом компилятора. Буферы `Workspace::residuals` и `Workspace::local.alpha` теперь имеют тип `std::vector<double>`. GRFS обращается к ним через `Eigen::Map` без копирования.

При ручной сборке сохраните каталоги `include/` и `src/`. Добавьте `include/` в путь поиска, а три файла `.cpp` из таблицы компилируйте по отдельности. Для коротких имён заголовков также укажите `include/gaussian_surface/`. В Linux пример ниже можно собрать так.

```sh
g++ -std=c++17 -O2 -Iinclude main.cpp src/sgs_compact.cpp src/grfs_compact.cpp src/surface_statistics.cpp -pthread -o example
```

Для MinGW с GCC CMake задаёт `-Wa,-mbig-obj`, для MSVC — `/bigobj`. Эти параметры действуют внутри библиотеки. CMake собирает алгоритмы по отдельности даже при включённом в приложении `CMAKE_UNITY_BUILD`.

## Сборка библиотеки отдельно

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --target gaussian_surface
```

## Передача поверхности по ссылке

```cpp
#include <gaussian_surface/sgs_compact.h>
#include <gaussian_surface/grfs_compact.h>
#include <vector>

int main() {
    const std::vector<double> base(32 * 32, 100.0);
    std::vector<double> field;

    sgs::Options options;
    options.seed = 42;
    sgs::simulate_surface({32, 32}, base, {}, field, options);

    surface_grfs::Simulator plan({32, 32}, {}, {}, base);
    surface_grfs::Workspace work;
    plan.generate(42, field, work);
    plan.generate(43, field, work);
}
```

Каждый вызов перезаписывает `field` и сам устанавливает его размер. Если ёмкости достаточно, вектор использует прежний буфер. Для одновременного хранения нескольких поверхностей передавайте разные векторы. При исключении результат может быть заполнен частично.

- **SGS** читает `base` и `secondary` по `const&` только во время вызова. Передавайте готовые карты напрямую. Присваивание `input.base = base` создаёт копию. Варианты с именованными входами вызываются как `sgs::simulate(input, field)`, `sgs::simulate_surface(input, field)` и `sgs::simulate_surface_cells(input, field)`.
- **GRFS** хранит ссылку на переданный именованный вектор тренда. Он должен жить дольше плана и всех копий плана и оставаться неизменным. Для передачи владения используйте `std::move(trend)` или временный вектор. Разовый вызов возможен без рабочего буфера через `plan.generate(seed, field)`.
- Каждому параллельному вызову нужен свой выходной вектор. Для GRFS также нужен отдельный `Workspace`, если он передаётся явно. Результат должен отличаться от входных карт и рабочих векторов.

При многократном моделировании одной сетки SGS можно один раз вызвать `auto layer = sgs::prepare_surface_cells(grid, points, hard)`, где `hard` имеет тип `std::vector<sgs::CellData>`. Затем меняйте `options.seed` и вызывайте `sgs::simulate_surface(layer, base, covariance, field, options, hard)`.

## Прогресс и отмена без Qt

Обработчики необязательны и выполняются синхронно в потоке расчёта. SGS передаёт число обработанных и общее число свободных ячеек. Если свободных ячеек нет, приходят два уведомления `(0, 1)` и `(1, 1)`. GRFS отдельно сообщает проценты от 0 до 100 при подготовке плана (`Options`) и при каждой генерации (`Workspace`). План не хранит обработчик подготовки.

Для отмены выбросьте исключение из обработчика. Оно выйдет из вызова без перехвата. В примере другой поток может установить `cancelled = true`, а `show` принимает процент выполнения.

```cpp
#include <atomic>
#include <stdexcept>

void calculate(bool use_sgs, const std::atomic_bool& cancelled, void (*show)(int),
               std::vector<double>& field) {
    auto update = [&](int percent) {
        show(percent);
        if (cancelled.load(std::memory_order_relaxed))
            throw std::runtime_error("aborted");
    };

    if (use_sgs) {
        sgs::Options options;
        options.progress = [&](std::size_t done, std::size_t total) {
            update(static_cast<int>(100.0 * done / total));
        };
        sgs::simulate({32, 32, 1}, {}, field, options);
    } else {
        surface_grfs::Options options;
        options.progress = [&](int p) { update(p * 40 / 100); };
        surface_grfs::Simulator plan({32, 32}, {}, {}, {}, options);
        surface_grfs::Workspace work;
        work.progress = [&](int p) { update(40 + p * 60 / 100); };
        plan.generate(42, field, work);
    }
}
```

Отмена срабатывает на ближайшем уведомлении. Во время отдельного вызова FFT или решателя придётся дождаться его завершения. Публикуйте `field` только после успешного возврата. После отмены генерации можно повторно использовать план, рабочий буфер и выходной вектор.

## Изменения относительно compact-reworked

Функции генерации теперь возвращают `void`. Из интерфейса удалены отчёты, диагностические счётчики и `estimate_memory`. Функции `estimate_statistics` вычисляют параметры выборки. В `surface_statistics.h` используйте `statistics(data)` и методы `StandardNormal` в стиле `snake_case`. В `neighbor_search.h` поиск заполняет переданные по ссылке векторы результатов и использует их ёмкость повторно.

## Внешние проверки

По умолчанию собирается только библиотека. Для полного набора проверок выполните

```sh
cmake -S . -B build/tests -DBUILD_TESTING=ON -DCOMPACT_EXTENDED_TESTS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build/tests --config Release --parallel 2
ctest --test-dir build/tests -C Release --output-on-failure --no-tests=error
```

Тесты и программы измерения производительности находятся в [tests/](tests). Чтобы собрать программы замеров, добавьте `-DCOMPACT_BUILD_BENCHMARKS=ON`.

Изменения в проверках входов и сценарии численной устойчивости описаны в [STABILITY.md](STABILITY.md).
