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
и Eigen для обоих алгоритмов. Для GRFS также нужен PocketFFT. Корневая сборка передаёт зависимости через цели алгоритмов.
При отдельной сборке `ui` CMake ищет пакет Eigen3 версии 3.4 или новее и заголовок `pocketfft.h`.
Если у вас есть исходники Eigen, можно указать каталог с `Eigen/Core` напрямую.

```sh
cmake -S ui -B build-ui -G Ninja -DGAUSSIAN_SURFACE_EIGEN_DIR=/path/to/eigen -DGAUSSIAN_SURFACE_POCKETFFT_DIR=/path/to/pocketfft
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

Для самостоятельных алгоритмов из `sgs.h` и `surface_grfs.h` используйте
[OptionGaussForm](../ui/OptionGaussForm.ui). Алгоритм выбирается над вкладками.
При переключении между SGS и GRFS открытая вкладка сохраняется.

| Вкладка | Параметры |
|---|---|
| Вариограмма | Модель, радиус влияния, частичная дисперсия и наггет |
| Настройки | Распределение и его границы, зерно генератора, обрезка готовой поверхности |
| Продвинутые настройки | Для SGS — тип кригинга, среднее отклонение, радиус поиска и число соседей. Для GRFS — тип кригинга, среднее, режим поиска, число соседей, приближённый поиск, расширение FFT, потоки и лимиты |

Пределы ручного ввода в форме приведены в таблице. Они действуют только в интерфейсе.

| Параметр | Диапазон | Ввод |
|---|---|---|
| Соседи SGS и локального GRFS, потоки FFT | 1…256 | Целое число |
| Лимит узлов FFT | 1…1 073 741 824 | Целое число, шаг стрелок 1 048 576 |
| Лимит контрольных точек | 1…1 000 000 | Целое число |
| Зерно генератора | 0…18 446 744 073 709 551 615 | До 20 цифр без разделителей |
| Радиусы влияния и поиска | 0,001…10 000 000 | 3 знака после запятой |
| Частичная дисперсия и наггет | 0…10¹² | 6 знаков, сумма больше нуля |
| Средние и абсолютные границы | −10⁹…10⁹ | 4 знака |
| Стандартное отклонение | 0…10⁹ | 6 знаков |
| Запас для границы распределения | 0…1000 % | 2 знака |
| Расширение FFT | 0…16 | 3 знака, шаг 0,25 |

Если при переключении на проценты прежнее число выходит за пределы 0…1000,
форма подставляет 0 %. При загрузке сохранённых настроек округление на экране
сохраняет точность модели. Если значение выходит за пределы поля, форма
показывает ошибку и возвращает `false` из `isValid()` до исправления.

Виджет создаёт собственную модель и сразу записывает в неё корректные изменения.
Сообщения об ошибках видны под любой вкладкой. Пример подключения в окне
приложения с кнопкой расчёта `runButton` и компоновкой `layout` приведён ниже.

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
Флажок «Проверять диапазон» включает обрезку готовой поверхности после учёта базы или тренда.
Отметки ниже «От» заменяются минимумом, выше «До» — максимумом. Значения внутри
диапазона и пропуски сохраняются. Обрезка может изменить отметки в контрольных точках.

Для каждого алгоритма отдельно выберите вид кригинга («Простой» или
«Обыкновенный») и задайте максимальное число соседей.
В GRFS переключите «Поиск точек» на «Локальный», чтобы изменить «Максимум соседей»
и «Приближённый поиск». Коэффициент «Расширение FFT» равен 1 по умолчанию.
[Описание режимов и ограничений](surface-grfs.md#настройки-кригинга-и-fft).

Раздел «Распределение» общий для SGS и GRFS. Выбор сохраняется при переключении
методов. Для совместимости с предыдущими настройками ключи распределения
остались в группе `grfs/`. При загрузке форма игнорирует старые ключи `cokriging/`.
В режимах «По исходным данным» и «Нормальное» при наличии базы среднее,
разброс и границы относятся к отклонениям от базы.

- [SGS с взвешенными точками и примером оценки](sgs.md#распределение-и-взвешенные-точки)
- [GRFS с билинейными наблюдениями](surface-grfs.md#распределение-высот)

Флажки оценки включают расчёт по текущим данным при запуске. Для разовой подстановки среднего, разброса и границ передайте статистику в форму. При смене данных, базы или метода обновите её. Для SGS одна занятая ячейка даёт одно отклонение, для GRFS используется одно наблюдение на уникальную пару XY.

```cpp
const auto stats = sgs::estimate_statistics(cellGrid, base, weightedPoints);
// Для GRFS используйте surface_grfs::estimate_statistics(nodeGrid, points, trend).
form->setDistributionStatistics(stats.mean, stats.standard_deviation, stats.minimum, stats.maximum);
```

### Подключение к внешнему CalcSurface

[Готовый модуль расчёта SGS и GRFS](../examples/CalcSurface_MainForm_CalculateGauss.cpp)
реализует `DataModel::calculateGauss(GeoSurface &surf, GeoCalc::Solvers::ProgresSender &pgp)`.
В приложении замените старое определение метода вместе с локальными вспомогательными
функциями или подключите этот файл к цели CalcSurface, удалив прежнее определение.
Оставьте только одну реализацию метода. Объявление `DataModel` в примере подключено
через `CalcSurface_MainForm.h`. Если класс объявлен в другом файле, измените первый
`#include`. Тестовые классы из `tests/calcsurface` нужны только в этом репозитории.

Условия подключения проверены на тестовых реализациях интерфейсов со снимков.

- `optionGauss()` возвращает указатель на текущую модель `OptionGaussData`.
  Алгоритм выбирает `getMethod()`. Для SGS и GRFS используются отдельные настройки
  вариограммы, кригинга и числа соседей.
- `m_source->extractDotValues()` возвращает точки с полями `x, y, value, weight`.
  Принимаются точки от первого до последнего узла включительно. SGS учитывает
  положительные веса внутри ячейки. GRFS использует точные XYZ без весов.
- `surf.xMin(), surf.yMin()` задают первый узел. В SGS внешние границы сдвинуты
  на полшага, чтобы центры ячеек совпали с узлами. В GRFS привязка между узлами
  билинейная. `surf.buffer()` служит только для записи. Порядок значений
  `iy * countX + ix`, начиная с нижней строки. Для указателя вызывающая сторона
  выделяет не менее `countX * countY` элементов.
- `m_anizotropy->getRatio()` задаёт отношение малой оси к главной в интервале (0, 1].
  `getAngle()` задаёт азимут в градусах от севера по часовой стрелке. Если в приложении
  угол отсчитывается от оси X против часовой стрелки, используйте `90. - getAngle()`.
  Параметры применены к ковариации обоих методов и эллипсу поиска SGS.
  При отсутствии объекта анизотропии используются равные оси.
- В режиме «Гауссово по вариограмме» базой SGS служит среднее по занятым ячейкам
  после учёта весов или ноль при отсутствии точек. Среднее отклонение задаётся
  отдельно. GRFS при незаданном среднем использует среднее по уникальным XY
  или ноль при отсутствии точек. В нормальном и эмпирическом режимах среднее
  и границы распределения относятся к абсолютным отметкам. Для эмпирического
  закона, автоматической оценки и относительных границ нужны наблюдения.
- Если включён `getMinMax()`, метод обрезает итоговые отметки перед записью.
  Для усечения нормального закона задайте границы распределения.

Внешнее приложение предоставляет `CalcSurface_OptionForm.h` с базовыми классами
и объявление `DataModel`. Переносите `CalcSurface_OptionGaussForm.h`,
`CalcSurface_OptionGaussForm.cpp` и `CalcSurface_OptionGaussForm.ui` из одной версии.
В файле `.ui` оставьте имя класса `OptionGaussForm`, чтобы UIC создал
`Ui::OptionGaussForm`. После переименования обновите включения и перезапустите UIC и MOC.

Поместите рядом с `sgs.h` и `surface_grfs.h` файлы `sgs_clean_struct.h`, `grfs_clean_struct.h`, `grfs_core.h`, [neighbor_search.h](../include/neighbor_search.h) и `surface_statistics.h`. В пути поиска добавьте каталоги с `Eigen/Core`, `Eigen/Cholesky`, `Eigen/SparseCholesky` и `pocketfft.h`.

Для компактных реализаций задайте соответствующие макросы для всей цели CalcSurface.
Форма и метод `calculateGauss` остаются общими при любом сочетании версий.

| Алгоритм | Файл вместо `*_clean_struct.h` | Макрос |
|---|---|---|
| [SGS](sgs.md#компактная-версия-sgs) | `sgs_compact.h` | `GAUSSIAN_SURFACE_USE_COMPACT_SGS` |
| [GRFS](surface-grfs.md#компактная-версия-grfs) | `grfs_compact.h` | `GAUSSIAN_SURFACE_USE_COMPACT_GRFS` |

#### Прогресс и отмена в CalculateGauss

Один вызов запускает только выбранный метод. У каждого вызова своя шкала
`pgp.progress(abort, percent)`. Проценты отражают этапы работы. Их длительность
зависит от сетки, числа точек и модели.

| Доля шкалы | SGS | GRFS |
|---|---|---|
| 0–10% | Проверка параметров и отбор точек | Проверка параметров и отбор точек |
| 10–20% | Усреднение точек по ячейкам и подготовка базы | Начало подготовки ограничений и спектра |
| 20–40% | Обход свободных активных ячеек | Подготовка спектра и системы кригинга |
| 40–90% | Продолжение обхода по числу обработанных ячеек | Генерация поля, кригинг и восстановление отметок |
| 90–95% | Ограничение итоговых отметок, если включено | То же |
| 100% | Поверхность записана | Поверхность записана |

В этой ветке `sgs::Options::progress` получает число готовых ячеек и длину
маршрута. `surface_grfs::Options::progress` сообщает о подготовке плана,
а `surface_grfs::Workspace::progress` о текущей реализации. Оба обработчика GRFS
получают целые проценты своего этапа. Для коротких расчётов и постоянных полей
часть отметок пропускается. Адаптер передаёт каждый процент не более одного раза.

Обработчик `pgp` должен синхронно устанавливать `bool& abort` до возврата из
сигнала. При работе в другом потоке передавайте в UI сам процент по значению,
а запрос отмены считывайте из потокобезопасного флага в потоке расчёта.
Отмена срабатывает на ближайшей отметке. Один вызов FFT или решателя
может завершиться до следующей отметки.

SGS и GRFS заполняют локальный `std::vector<double>&`. При отмене вплоть до
95% метод выбрасывает `std::runtime_error("aborted")` и оставляет `surf` без
изменений. После записи в `surf.buffer()` сигнал 100% только уведомляет об успехе.
При ошибке подготовки, расчёта или записи он не отправляется.

С [автономными заголовками compact-minimal-final](https://github.com/lleyn/gaussian-surface/tree/ca633eb5b89a11ecc6135379d65f01d47a6ffef6)
можно использовать тот же файл `CalculateGauss`. Поместите `sgs_compact.h` и
`grfs_compact.h` в путь поиска вместо обёрток `sgs.h` и `surface_grfs.h`.
Эта версия поддерживает запись по ссылке. Без обработчиков внутри алгоритмов
прогресс и отмена доступны на границах вызовов.

#### Отдельное преобразование настроек

Если в приложении уже есть собственный метод расчёта, можно перенести только преобразование параметров из модели формы. Готовый модуль выше уже включает эту логику.

```cpp
#include "CalcSurface_OptionGaussForm.h"
#include "sgs.h"
#include "surface_grfs.h"
#include <QRandomGenerator>

template<class Options>
void applyDistribution(const GeoOperations::CalcSurface::OptionGaussData &data, Options &options)
{
    using Data = GeoOperations::CalcSurface::OptionGaussData;
    using Distribution = decltype(options.distribution);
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

Перед расчётом проверьте `form->isValid()`. Если включена внешняя анизотропия,
задайте в `opt.search` полуоси и угол поиска SGS до вызова `simulate_surface_cells`.

```cpp
// Ветка SGS
auto opt = sgsOptions(data);
std::vector<double> heights;
sgs::simulate_surface_cells(cellGrid, base, weightedPoints, covariance, heights, opt);
```

```cpp
// Ветка GRFS
const auto opt = grfsOptions(data);
const auto seed = data.getSeedEnable() ? data.getSeed() : QRandomGenerator::global()->generate64();
const surface_grfs::Simulator sim(nodeGrid, covariance, points, trend, opt);
std::vector<double> heights;
sim.generate(seed, heights);
```

При включённом `data.getMinMax()` приложение ограничивает абсолютные отметки результата значениями `getMinMax_Min()` и `getMinMax_Max()`. Границы распределения уже учтены алгоритмом.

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
В `simulator.h` обычный кригинг поддерживается только в SGS.
В [виджете SGS и GRFS](#виджет-sgs-и-grfs) он доступен для обоих алгоритмов.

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

Модуль `simulator.h` работает с конечными значениями на полной прямоугольной сетке.
Даже в `PointsOnly` массив должен иметь размер `nx*ny` и содержать конечные
значения. Для задания одной геометрии заполните его нулями.
Модуль не поддерживает маски NoData, разломы и совместный кригинг.
Через `Limits` можно ограничить число контрольных точек, узлов сетки и узлов FFT-вложения.
