# Моделирование гауссовых поверхностей

SGS последовательно моделирует значения в узлах или ячейках. GRFS готовит спектральную модель один раз и генерирует реализации для разных начальных значений генератора. Оба алгоритма требуют C++17 и Eigen. Для GRFS также нужен PocketFFT. Зависимости находятся в `include/`.

## Сборка

```sh
cmake -S . -B build
cmake --build build --target compact_headers
```

В `build/single_include/gaussian_surface/` появятся `sgs_compact.h` и `grfs_compact.h`. Каждый файл содержит алгоритм, статистику и поиск соседей. Можно взять только нужный файл. При совместном использовании берите оба из одной сборки.

Для сборки прямо из исходников подключите цель CMake `gaussian_surface` или добавьте `include/` в путь поиска заголовков. В Linux при сборке вручную укажите `-std=c++17 -pthread`.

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

По умолчанию собираются только заголовки. Чтобы проверить их, выполните

```sh
cmake -S . -B build/tests -DBUILD_TESTING=ON -DCOMPACT_TEST_BUNDLES=ON -DCOMPACT_EXTENDED_TESTS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build/tests --config Release --parallel 2
ctest --test-dir build/tests -C Release --output-on-failure --no-tests=error
```

Тесты и программы измерения производительности находятся в [tests/](tests). Чтобы собрать программы замеров, добавьте `-DCOMPACT_BUILD_BENCHMARKS=ON`. Для проверки исходных заголовков отключите `COMPACT_TEST_BUNDLES`.

Изменения в проверках входов и сценарии численной устойчивости описаны в [STABILITY.md](STABILITY.md).
