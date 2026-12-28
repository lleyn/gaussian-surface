// Запуск с номером сценария (начиная с 0) даёт отдельный замер пика RSS.
// Без аргументов выполняются все сценарии. Время включает подготовку и одну реализацию.
#include <gaussian_surface/sgs_compact.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef __linux__
#include <sys/resource.h>
#endif

namespace {

struct Scenario {
    std::size_t nx, ny, nz;
    double radius;
    int domains;
};

constexpr Scenario cases[] = {{128, 128, 1, 3, 1},  {256, 256, 1, 8, 1},   {256, 256, 1, 8, 2},
                              {128, 128, 1, 8, 8},  {128, 128, 1, 32, 1},  {128, 128, 1, 89, 1},
                              {128, 128, 1, 90, 1}, {128, 128, 1, 120, 2}, {48, 48, 8, 3, 1},
                              {48, 48, 8, 8, 1},    {48, 48, 8, 8, 2},     {48, 48, 20, 16, 1},
                              {128, 128, 1, 8, 64}, {128, 128, 1, 32, 2}};

long peak_kib() {
#ifdef __linux__
    rusage data{};
    if (getrusage(RUSAGE_SELF, &data) == 0) {
        return data.ru_maxrss;
    }
#endif
    return -1;
}

void run(std::size_t index) {
    const auto& c = cases[index];
    const sgs::Grid grid{c.nx, c.ny, c.nz};
    std::vector<int> regions(grid.size(), 0);
    for (std::size_t i = 0; i < grid.size(); ++i) {
        regions[i] = static_cast<int>(i % static_cast<std::size_t>(c.domains));
    }
    regions.front() = -1;
    const sgs::Covariance model{.05, {{sgs::Kernel::spherical, .95, {{8., 8., 8.}}}}};
    sgs::Options options;
    options.search.ranges = {c.radius, c.radius, c.radius};
    std::vector<double> field;
    std::array<double, 3> times{};
    std::uint64_t checksum = 0;
    for (std::size_t draw = 0; draw < times.size(); ++draw) {
        options.seed = draw;
        const auto start = std::chrono::steady_clock::now();
        sgs::simulate(grid, model, field, options, {}, regions);
        const auto end = std::chrono::steady_clock::now();
        times[draw] = std::chrono::duration<double, std::milli>(end - start).count();
        if (field.size() != grid.size() || !std::isnan(field.front())) {
            throw std::runtime_error("SGS: нарушены размеры или маска");
        }
        // Сравниваем все активные узлы с прежней сборкой в том же окружении.
        for (std::size_t cell = 1; cell < field.size(); ++cell) {
            if (!std::isfinite(field[cell])) {
                throw std::runtime_error("SGS: нечисловое значение");
            }
            std::uint64_t bits = 0;
            static_assert(sizeof(bits) == sizeof(double));
            std::memcpy(&bits, &field[cell], sizeof(bits));
            checksum = (checksum ^ bits) * 1099511628211ULL;
        }
    }
    std::sort(times.begin(), times.end());
    std::cout << index << ',' << c.nx << ',' << c.ny << ',' << c.nz << ',' << c.radius << ',' << c.domains
              << ',' << times[1] << ',' << peak_kib() << ',' << checksum << '\n';
}
} // namespace
int main(int argc, char** argv) {
    if (argc > 2) {
        return 1;
    }
    std::cout << "case,nx,ny,nz,radius,domains,median_ms,peak_kib,checksum\n";
    if (argc == 2) {
        const auto index = std::stoul(argv[1]);
        if (index >= std::size(cases)) {
            return 1;
        }
        run(index);
    } else {
        for (std::size_t i = 0; i < std::size(cases); ++i) {
            run(i);
        }
    }
}
