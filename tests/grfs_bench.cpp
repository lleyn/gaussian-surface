// Один запуск на сценарий, чтобы измерять пиковую память процесса независимо.
#include <gaussian_surface/grfs_compact.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef __linux__
#include <sys/resource.h>
#endif

namespace {
namespace grfs = surface_grfs;
using Clock = std::chrono::steady_clock;

double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

long peak_kib() {
#ifdef __linux__
    rusage data{};
    if (getrusage(RUSAGE_SELF, &data) == 0) {
        return data.ru_maxrss;
    }
#endif
    return -1;
}

void run(std::size_t n, const std::string& mode, std::size_t threads) {
    grfs::Options options;
    options.mean = 0.;
    options.fft_threads = threads;
    const bool local = mode == "local" || mode == "cached";
    if (local) {
        options.search_mode = grfs::SearchMode::local;
    }
    options.cache_local_weights = mode == "cached";
    options.optimize_fft_size = mode == "optimized" || mode == "fallback";
    const auto kernel = mode == "fft" ? grfs::Kernel::exponential : grfs::Kernel::spherical;
    grfs::Covariance model{.05, {{kernel, .95, 12., 6., 30.}}};
    if (mode == "fallback") {
        model = {0., {{grfs::Kernel::gaussian, 1., 12., 8., 35.}}};
    }

    std::vector<grfs::Point> points;
    const std::size_t side = (std::min)(n, std::size_t{10});
    for (std::size_t j = 0; j < side; ++j) {
        for (std::size_t i = 0; i < side; ++i) {
            const auto x = (2 * i + 1) * n / (2 * side);
            const auto y = (2 * j + 1) * n / (2 * side);
            points.push_back(
                {static_cast<double>(x), static_cast<double>(y), std::sin(.4 * static_cast<double>(i + j))});
        }
    }

    const auto start = Clock::now();
    const grfs::Simulator simulator({n, n}, model, points, {}, options);
    const auto prepare_ms = elapsed(start);
    const auto prepared = Clock::now();
    const auto copy = simulator;
    const auto copy_ms = elapsed(prepared);

    grfs::Workspace work;
    std::vector<double> times;
    // Контроль структуры и значений выполняется вне измеряемого участка.
    std::uint64_t checksum = 0;
    for (std::uint64_t seed = 41; seed <= 48; ++seed) {
        const auto begin = Clock::now();
        const auto values = mode == "fresh" ? copy.generate(seed) : copy.generate(seed, work);
        if (seed != 41) {
            times.push_back(elapsed(begin));
        }
        if (values.size() != n * n) {
            throw std::runtime_error("Размер результата GRFS");
        }
        for (const auto& p : points) {
            if (values[static_cast<std::size_t>(p.y) * n + static_cast<std::size_t>(p.x)] != p.value) {
                throw std::runtime_error("Нарушена привязка GRFS");
            }
        }
        for (double z : values) {
            if (!std::isfinite(z)) {
                throw std::runtime_error("Переполнение GRFS");
            }
            std::uint64_t bits = 0;
            static_assert(sizeof(bits) == sizeof(z));
            std::memcpy(&bits, &z, sizeof(bits));
            checksum = (checksum ^ bits) * 1099511628211ULL;
        }
    }
    std::sort(times.begin(), times.end());
    const auto info = simulator.info();
    const auto report = simulator.diagnostics();
    std::cout
        << "n,mode,threads,nx,ny,correction,fallback,cache_B,prep_ms,copy_ms,gen_ms,checksum,peak_kib\n";
    std::cout << n << ',' << mode << ',' << threads << ',' << info.embedding_nx << ',' << info.embedding_ny
              << ',' << static_cast<int>(report.correction) << ',' << report.fft_fallback << ','
              << report.cache_bytes << ',' << prepare_ms << ',' << copy_ms << ',' << times[times.size() / 2]
              << ',' << checksum << ',' << peak_kib() << '\n';
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 4) {
            std::cerr << "grfs_bench N {global|fresh|optimized|fft|fallback|local|cached} threads\n";
            return EXIT_FAILURE;
        }
        const std::size_t n = std::stoul(argv[1]);
        const std::string mode(argv[2]);
        const std::vector<std::string> modes{"global",   "fresh", "optimized", "fft",
                                             "fallback", "local", "cached"};
        if (n < 10 || n > 2048 || std::find(modes.begin(), modes.end(), mode) == modes.end()) {
            throw std::invalid_argument("Размер сетки должен быть от 10 до 2048. Проверьте режим расчёта.");
        }
        run(n, mode, std::stoul(argv[3]));
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return EXIT_FAILURE;
    }
}
