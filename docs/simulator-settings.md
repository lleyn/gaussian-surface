# Новые настройки `simulator.h`

Новый конструктор принимает `VariogramParameters` и `SimulationSettings`.
По умолчанию используются SGS, распределение по входным данным и режим
`PointsOnly`. Реализация алгоритма находится в `simulator.h`, общие типы
настроек формы и алгоритма — в соседнем `simulator_settings.h`.
Для расчёта нужны Qt Core, Eigen и PocketFFT.

## Форма Qt Widgets

`gaussian_surface::ui::Form` — модальный диалог. Компоновку можно менять
в Qt Designer через [Form.ui](../ui/Form.ui). В приложении с обоими модулями
включите опцию CMake и подключите две цели.

```cmake
set(GAUSSIAN_SURFACE_BUILD_FORM ON)
add_subdirectory(path/to/gaussian_surface)
target_link_libraries(your_app PRIVATE gaussian_surface::form gaussian_surface::gaussian_surface)
```

Для подключения одних форм используйте `add_subdirectory(path/to/gaussian_surface/ui form-build)`
и цель `gaussian_surface::form`. Модуль использует Qt Widgets, стандартные потоки C++
и Eigen для SGS. Корневая сборка передаёт зависимость через `gaussian_surface::sgs`.
При отдельной сборке `ui` CMake ищет пакет Eigen3 версии 3.4 или новее.
Если у вас есть исходники Eigen, можно указать каталог с `Eigen/Core` напрямую.

```sh
cmake -S ui -B build-ui -G Ninja -DGAUSSIAN_SURFACE_EIGEN_DIR=/path/to/eigen
cmake --build build-ui
```

Пример с `Simulator` ниже использует обе цели из корневой сборки.

```cpp
#include <gaussian_surface/ui/Form.h>
#include <gaussian_surface/simulator.h>

void editSurface(QWidget* parent, gaussian_surface::FormSettings& saved,
                 const gaussian_surface::Surface& base,
                 const std::vector<gaussian_surface::Point>& points,
                 gaussian_surface::Surface& result)
{
    using namespace gaussian_surface;
    ui::Form form(saved, parent);
    if (form.exec() != QDialog::Accepted) return;
    saved = form.settings();
    const Simulator simulator = saved.api == SimulatorApi::Configured
        ? Simulator(base, points, saved.variogram, saved.simulation, saved.limits)
        : Simulator(base, points, saved.legacy, saved.limits);
    result = simulator.generate(saved.simulation.seed);
}
```

Форма принимает настройки в конструкторе или через `setSettings()`.
`settings()` возвращает ссылку на последний подтверждённый набор, который
можно скопировать и хранить после закрытия диалога. ОК проверяет значения
и сохраняет весь набор. «Отмена» восстанавливает состояние до редактирования.
Совместимость параметров с конкретной сеткой и точками проверяет `Simulator`.

### Виджет SGS и GRFS

Для самостоятельных алгоритмов из `sgs.hpp` и `surface_grfs.hpp` используйте
[OptionGaussForm](../ui/OptionGaussForm.ui). Виджет создаёт собственную модель
и сразу записывает в неё корректные изменения. Пример подключения в окне приложения
с кнопкой расчёта `runButton` и компоновкой `layout` приведён ниже.

```cpp
#include <gaussian_surface/ui/OptionGaussForm.h>
#include <QSettings>

auto* form = new gaussian_surface::ui::OptionGaussForm(parent);
layout->addWidget(form);
QSettings storage;
storage.beginGroup("SurfaceSimulation");
form->model()->restoreSettings(storage);
runButton->setEnabled(form->isValid());
QObject::connect(form, &gaussian_surface::ui::OptionGaussForm::validityChanged,
                 runButton, &QWidget::setEnabled);
```

Для подключения внешней модели передайте её в `setModel()`. Если создаёте
модель через `createOption()`, храните возвращённый `QSharedPointer` в приложении.
Сигнал `modelDataChanged(true)` сообщает об изменении настроек.
Для сохранения вызовите `form->model()->saveSettings(storage)` в той же группе.

Перед запуском проверьте `form->isValid()` и скопируйте параметры в потоке интерфейса.
Для двух алгоритмов используются разные форматы сеток и точек.

```cpp
const auto settings = form->model()->settings();
if (settings.algorithm == gaussian_surface::ui::SurfaceAlgorithm::SGS) {
    // Внешние границы ячеек, базовые отметки в центрах, точки x, y, value, weight.
    result = settings.generateSgs(cellGrid, base, weightedPoints);
} else {
    // Узлы сетки, точки x, y, value. Базовую карту можно опустить.
    result = settings.generateGrfs(nodeGrid, points, trend);
}
```

Форма задаёт радиус влияния для обоих методов и отдельный радиус поиска для SGS
в единицах XY. Анизотропию задаёт приложение отдельно. В автономной сборке
при изменении радиусов сохраняются переданные через `setSettings()` отношения
полуосей и азимуты. По умолчанию оба радиуса действуют одинаково во всех направлениях.
Без фиксированного seed каждый вызов получает новое зерно.
Кнопка «Из данных» появляется после `form->setDataRange(minZ, maxZ)`.
При включённой проверке диапазона выход итоговых отметок за границы вызывает
`std::range_error`. Это сохраняет точную привязку к контрольным точкам.

Настройки кригинга и числа соседей SGS и GRFS хранятся независимо.
В GRFS переключите «Поиск точек» на «Локальный», чтобы изменить «Максимум соседей»
и «Приближённый поиск». Коэффициент «Расширение FFT» равен 1 по умолчанию.
[Описание режимов и ограничений](surface-grfs.md#настройки-кригинга-и-fft).

Разделы «Распределение» и «Совместный кригинг со второй картой» общие для SGS и GRFS. Выбор сохраняется при переключении методов. Для совместимости с предыдущими настройками ключи распределения остались в группе `grfs/`. В режиме «Гауссово по вариограмме» сохраняется прежний расчёт. В режимах «По исходным данным» и «Нормальное» при наличии базы среднее, разброс и границы относятся к отклонениям от базы. Анизотропию задаёт приложение.

- [SGS с взвешенными точками и примером оценки](sgs.md#распределение-и-взвешенные-точки)
- [GRFS с билинейными наблюдениями](surface-grfs.md#распределение-высот)

Флажки оценки включают расчёт по текущим данным при запуске. Для разовой подстановки среднего, разброса и границ передайте статистику в форму. При смене данных, базы или метода обновите её. Для SGS одна занятая ячейка даёт одно отклонение, для GRFS используется одно наблюдение на уникальную пару XY.

```cpp
const auto stats = sgs::estimate_statistics(cellGrid, base, weightedPoints);
// Для GRFS используйте surface_grfs::estimate_statistics(nodeGrid, points, trend).
form->setDistributionStatistics(stats.mean, stats.standard_deviation, stats.minimum, stats.maximum);
```

Приложение передаёт список доступных вторичных карт. Выбор сохраняется по имени. В автономной сборке карты передаются как `QMap<QString, std::vector<double>>`. Сетки должны совпадать с сеткой соответствующего метода. Когда совместный кригинг отключён, карты можно опустить.

```cpp
form->setSecondaryVariables(maps.keys());
// После выбора параметров и проверки form->isValid()
const auto settings = form->model()->settings();
if (settings.algorithm == gaussian_surface::ui::SurfaceAlgorithm::SGS)
    result = settings.generateSgs(cellGrid, base, weightedPoints, {}, maps);
else
    result = settings.generateGrfs(nodeGrid, points, trend, maps);
```

### Подключение к внешнему CalcSurface

Внешнее приложение предоставляет `CalcSurface_OptionForm.h`, сетку, ковариацию и карты. Для файла `CalcSurface_OptionGaussForm.ui` оставьте имя класса `OptionGaussForm`, чтобы UIC создал `Ui::OptionGaussForm`. Используйте имена файлов из примера при переносе трёх файлов формы в CalcSurface. После переименования обновите включения и перезапустите UIC и MOC.

Для подключения `sgs.hpp` добавьте каталог с `Eigen/Core` и `Eigen/Cholesky` в пути поиска заголовков приложения.

```cpp
#include "CalcSurface_OptionGaussForm.h"
#include "sgs.hpp"
#include "surface_grfs.hpp"
#include <QRandomGenerator>

template<class Options>
void applyDistribution(const GeoOperations::CalcSurface::OptionGaussData &data, Options &options)
{
    using Data = GeoOperations::CalcSurface::OptionGaussData;
    using Distribution = gaussian_surface::marginal::Distribution;
    options.colocated_cokriging = data.getColocatedCokriging();
    options.estimate_correlation = data.getEstimateCorrelation();
    options.correlation_coefficient = data.getCorrelationCoefficient();
    if (data.getDistribution() == Data::Distribution::GAUSSIAN)
        return;

    if (data.getDistribution() == Data::Distribution::NORMAL) {
        options.distribution = Distribution::normal;
        options.mean = data.getNormalMean();
        options.standard_deviation = data.getStandardDeviation();
        options.estimate_normal = data.getEstimateNormal();
    } else {
        options.distribution = Distribution::empirical;
    }
    if (data.getMinimumMode() != Data::BoundMode::AUTOMATIC)
        options.minimum = data.getDistributionMinimum();
    if (data.getMaximumMode() != Data::BoundMode::AUTOMATIC)
        options.maximum = data.getDistributionMaximum();
    options.minimum_relative = data.getMinimumMode() == Data::BoundMode::RELATIVE;
    options.maximum_relative = data.getMaximumMode() == Data::BoundMode::RELATIVE;
}

sgs::Options sgsOptions(const GeoOperations::CalcSurface::OptionGaussData &data)
{
    using Data = GeoOperations::CalcSurface::OptionGaussData;
    sgs::Options options;
    options.seed = data.getSeedEnable() ? data.getSeed() : QRandomGenerator::global()->generate64();
    options.kriging = data.getKriging() == Data::Kriging::ORDINARY
        ? sgs::Kriging::ordinary : sgs::Kriging::simple;
    options.mean = data.getResidualMean();
    const auto radius = data.getSearchRadius();
    options.search = {{radius, radius, 1}};
    options.max_neighbors = data.getMaxNeighbors();
    applyDistribution(data, options);
    return options;
}

surface_grfs::Options grfsOptions(const GeoOperations::CalcSurface::OptionGaussData &data)
{
    using Data = GeoOperations::CalcSurface::OptionGaussData;
    surface_grfs::Options options;
    options.kriging = data.getGrfsKriging() == Data::Kriging::ORDINARY
        ? surface_grfs::Kriging::ordinary : surface_grfs::Kriging::simple;
    options.search_mode = data.getSearchMode() == Data::SearchMode::LOCAL
        ? surface_grfs::SearchMode::local : surface_grfs::SearchMode::global;
    options.max_neighbors = data.getGrfsMaxNeighbors();
    options.approximate_search = data.getApproximateSearch();
    options.simulation_extent_factor = data.getSimulationExtentFactor();
    if (data.getDistribution() == Data::Distribution::GAUSSIAN && data.getMeanEnable())
        options.mean = data.getMean();
    applyDistribution(data, options);
    options.fft_threads = data.getFftThreads();
    options.max_embedding_nodes = data.getMaxEmbeddingNodes();
    options.max_control_points = data.getMaxControlPoints();
    return options;
}
```

Перед расчётом проверьте `form->isValid()`. Выбранную карту найдите по `data.getSecondaryVariable()` и передайте её вектор как `secondary`. Если совместный кригинг выключен, передайте пустой вектор. Проверяйте наличие выбранной карты при каждом запуске. Замените полуоси и угол поиска SGS параметрами внешней анизотропии, если она включена.

```cpp
// Ветка SGS
const auto opt = sgsOptions(data);
const auto heights = sgs::simulate_surface_cells(cellGrid, base, weightedPoints,
                                                 covariance, opt, {}, secondary);
```

```cpp
// Ветка GRFS
const auto opt = grfsOptions(data);
const auto seed = data.getSeedEnable() ? data.getSeed() : QRandomGenerator::global()->generate64();
const surface_grfs::Simulator sim(nodeGrid, covariance, points, trend, opt, secondary);
const auto heights = sim.generate(seed);
```

При включённом `data.getMinMax()` приложение отдельно проверяет абсолютные отметки результата по `getMinMax_Min()` и `getMinMax_Max()`. Границы распределения уже учтены алгоритмом.

## Минимальный пример

```cpp
#include <gaussian_surface/simulator.h>

gaussian_surface::Surface createSurface()
{
    using namespace gaussian_surface;
    Surface geometry;
    geometry.nx = 64;
    geometry.ny = 64;
    geometry.minx = geometry.miny = 0;
    geometry.maxx = geometry.maxy = 10000;
    geometry.grid.assign(geometry.nx * geometry.ny, qreal(0));

    const std::vector<Point> points{
        {1000, 1000, 2690, 1},
        {8000, 2000, 2720, 1},
        {5000, 8000, 2700, 1}
    };

    VariogramParameters variogram;
    variogram.type = VariogramType::Spherical;
    variogram.totalSill = 1.0;
    variogram.nugget = 0.0001;
    variogram.majorRange = 5000;
    variogram.minorRange = 3000;
    variogram.azimuthDegrees = 30;

    SimulationSettings settings;
    settings.input = InputMode::PointsOnly;
    settings.distribution.type = DistributionType::Normal;
    settings.distribution.estimateNormal = true;
    settings.seed = 32543;

    Simulator simulator(geometry, points, variogram, settings);
    GenerationInfo diagnostics;
    Surface result = simulator.generate(settings.seed, &diagnostics);
    // diagnostics.maximumBindingCorrection — максимальная физическая поправка.
    // diagnostics.maximumPointError — невязка итоговой поверхности в точках.
    return result;
}
```

Нулевая `geometry.grid` в этом примере задаёт только размер массива. Средний
уровень моделирования оценивается по отметкам около 2700. Вдали от точек
поверхность не возвращается к нулевой базовой отметке.

## База и распределение

| Настройка | Значение |
|---|---|
| `input = PointsOnly` | Моделируются абсолютные значения точек. Значения `surface.grid` не задают среднюю поверхность. |
| `input = BaseResiduals` | Моделируются остатки `point.value − base(point.x, point.y)`, затем база прибавляется обратно. |
| `distribution.type = Empirical` | Строится эмпирическое распределение моделируемой величины, выполняются преобразование в нормальные оценки и обратное преобразование. |
| `distribution.type = Normal`, `estimateNormal = true` | По данным оцениваются арифметическое среднее и стандартное отклонение с делением дисперсии на число наблюдений. |
| `distribution.type = Normal`, `estimateNormal = false` | Используются `distribution.mean` и `distribution.standardDeviation` в физических единицах моделируемой величины. |
| `distribution.minimum`, `maximum` | Необязательные границы моделируемой величины. В `BaseResiduals` это границы остатков, а не итоговых отметок. |

В `Empirical` одинаковые значения объединяются в группы с соответствующей
частотой; одна запись после объединения совпадающих координат имеет одну массу
распределения. `Point.weight` в расчёт CDF не входит. По умолчанию границы
эмпирического распределения равны наблюдённым минимуму и максимуму.
Заданные внешние границы управляют хвостами обратного преобразования.
Между табличными значениями и в хвостах используется линейная интерполяция
по вероятности. Если все исходные значения одинаковы, эмпирическое
распределение вырождается в это постоянное значение даже при внешних границах.

В `Normal` без границ преобразование линейное: `(value − mean) / std`.
При заданных границах используется CDF усечённого нормального распределения;
`mean` и `standardDeviation` описывают исходную нормаль до усечения.
Границы не реализованы как простое обрезание уже привязанной поверхности.
Для оценки распределения нужны точки; без точек можно использовать `Normal`
с явно заданными mean/std и `estimateNormal=false`. Нулевая оценённая дисперсия
даёт постоянную моделируемую величину.

`Point.value` остаётся точной абсолютной отметкой во всех режимах.
`Point.weight` меняет вклад в подбор средней формы в гауссовском пространстве.
Общее умножение весов на положительную константу не меняет их относительного
влияния. Нулевой вес исключает точку из подбора тренда, сохраняя её точное
ограничение. Веса не являются погрешностями измерений и не масштабируют отметки.

## Вариограмма и поиск

| Настройка | Назначение |
|---|---|
| `type` | `Spherical`, `Exponential`, `Gaussian` или `Matern32`. |
| `totalSill` | Полная дисперсия в пространстве нормальных оценок; обычный выбор — 1. |
| `nugget` | Часть полной дисперсии: `0 ≤ nugget ≤ totalSill`. Точные данные не смягчаются. |
| `majorRange`, `minorRange` | Положительные дальности по двум осям в единицах X/Y; `minorRange ≤ majorRange`. Для сферической модели — точное обнуление корреляции; для остальных — уровень 5% структурной корреляции. |
| `azimuthDegrees` | По часовой стрелке от +X: при X на восток и Y на север восток соответствует 0°, север −90°. |
| `search.radiusMultiplier` | Полуоси эллипса поиска равны дальностям вариограммы, умноженным на этот коэффициент. |
| `search.mode = Separate` | Отдельный отбор исходных точек и ранее смоделированных узлов. |
| `search.minData`, `maxData` | Минимум и максимум исходных соседей в `Separate`; недостаток относительно минимума вызывает ошибку. |
| `search.maxSimulated` | Максимум ранее смоделированных соседей в `Separate`. |
| `search.mode = Combined` | Общий отбор исходных точек и ранее смоделированных узлов, ограниченный `maxCombined`. Отдельные лимиты не используются. |
| `search.multigrid`, `refinements` | При включении сначала обходятся крупные шаги сетки, затем мелкие: `2^refinements, …, 2, 1`. При `refinements=3`: 8, 4, 2, 1. |

Для воспроизведения заданного распределения оставляйте `totalSill=1`.
Изменение дисперсии нормальных оценок меняет и результат обратного
преобразования; для задания физической амплитуды нормального распределения
используется `distribution.standardDeviation`.
Общее число соседей ограничено 256: это `maxCombined` либо сумма
`maxData + maxSimulated`. Допустимое число сгущений — от 0 до 20.

SGS последовательно вычисляет локальные условные среднее и дисперсию, делает
случайную выборку и добавляет новый узел в доступные соседние данные. Поэтому
ранее смоделированные значения влияют на последующие. Multigrid меняет порядок
обхода, сохраняя конечную размерность сетки.

`kriging = Simple` использует известный средний тренд. `Ordinary` оценивает
локальное среднее через дополнительное условие на сумму весов кригинга.
Обычный кригинг поддерживается только в SGS.

`method = Spectral` выбирает исходный FFT-метод с глобальным обусловливанием.
Настройки локального поиска и multigrid относятся к SGS. Спектральный вариант
полезен для больших регулярных сеток; допустимое циркулянтное вложение
ограничено `Limits::maxEmbeddingNodes`.

## Перенос показанных настроек Petrel

Для отдельного расчёта со скриншота диапазон **0…32** задаётся явно:

```cpp
using namespace gaussian_surface;
VariogramParameters variogram;
variogram.type = VariogramType::Spherical;
variogram.totalSill = 1.0;
variogram.nugget = 0.0001;
variogram.majorRange = variogram.minorRange = 50000;
variogram.azimuthDegrees = 0;

SimulationSettings settings;
settings.distribution.type = DistributionType::Empirical;
settings.distribution.minimum = 0;
settings.distribution.maximum = 32;
settings.kriging = KrigingType::Simple;
settings.search.radiusMultiplier = 2;
settings.search.mode = SearchMode::Combined;
settings.search.maxCombined = 12;
settings.search.multigrid = true;
settings.search.refinements = 3;
settings.seed = 32543;
```

Эти границы не следует переносить в расчёт абсолютных отметок около 2700.
Неактивные поля `Mean=0`, `Std=1` на скриншоте не задают распределение исходной
величины: там выбрано распределение по входным данным.

Общий поиск сохраняет исходные XY. Исторический режим GSLIB `sstrat=1` переносил
данные на узлы; здесь это намеренно не воспроизводится. Алгоритм также имеет
собственные правила преобразования распределения, хвостов и обхода сетки.
Совпадение seed между Petrel и этим модулем не означает одинаковую реализацию.
Источники и ограничения сравнения собраны в
[исследовании SGS в Petrel](petrel-sgs-evidence.md).

## Точные точки и диагностика

Порядок сетки сохранён: `grid[iy * nx + ix]`, слева направо, снизу вверх.
Значение между узлами определяется билинейной интерполяцией.

Нелинейное обратное преобразование узлов само по себе не сохраняет билинейные
значения между ними: `H f(y)` в общем случае не равно `f(H y)`. После обратного
преобразования выполняется физическая привязка. Она минимизирует сумму
квадратов изменений узлов, входящих в ограничения, при точном выполнении
билинейных условий. При наличии границ одновременно учитывается допустимый
интервал; используется итерационное проектирование Дайкстры.
Если внеузловая точка точно равна нижней или верхней границе, все узлы
с положительным билинейным коэффициентом должны лежать на той же границе.
Они фиксируются до решения оставшихся ограничений. Это может создавать
небольшие плоские участки возле экстремальных точек.

Привязка изменяет локальную статистику. Это численная аппроксимация для
нелинейного распределения и локального SGS, а не доказательство точного
воспроизведения условного многомерного распределения Petrel.

`GenerationInfo` содержит максимальную поправку, максимальную остаточную
невязку и число итераций привязки. Большая поправка — повод проверить плотность
сетки, параметры распределения и совместимость данных с границами.
Несовместимые ограничения или отсутствие сходимости вызывают исключение.
Даже если все отметки точек входят в диапазон, несколько точек внутри одной
ячейки могут быть несовместимы с ограничениями её четырёх узлов.

Проверять результат следует по значениям в точках, гистограмме и направленным
вариограммам ансамбля реализаций. Одной визуально похожей карты недостаточно.

## Совместимость и ограничения

Старый конструктор с `CovarianceParameters` сохранён: `surface.grid` в нём
задаёт физическую среднюю поверхность, `standardDeviation` и `nugget` имеют
физические единицы, азимут отсчитывается **против** часовой стрелки от +X.
Перенос параметров в новый API требует изменения единиц дисперсии и знака угла.

`generate()` использует seed настроек нового API; `generate(seed)` позволяет
получать другие реализации без повторной подготовки модели. Для диагностики
используйте `generate(seed, &info)`. Входные данные копируются при создании
объекта; параллельные вызовы `generate` безопасны с отдельным объектом
диагностики для каждого потока. Параллелить рекомендуется независимые
реализации. Обход узлов внутри SGS последовательный.

Модуль работает с конечными значениями на полной прямоугольной сетке.
Даже в `PointsOnly` массив должен иметь размер `nx*ny` и содержать конечные
значения; для задания одной геометрии заполните его нулями.
Маски NoData, разломы и collocated co-kriging не реализованы; co-kriging на
предоставленном скриншоте выключен. Вычислительные ограничения задаются через
`Limits`: число контрольных точек, узлов сетки и узлов FFT-вложения.
