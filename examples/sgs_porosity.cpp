#include "gaussian_surface/sgs.hpp"

#include <array>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <vector>

int main() {
    // Synthetic reservoir. Coordinates in metres, porosity as a volume fraction.
    constexpr std::size_t nx = 36, ny = 24, nz = 3;
    const sgs::Grid grid{nx, ny, nz, {0, 0, 0}, {25, 25, 2}};

    struct Well {
        std::size_t i, j;
        std::array<double, nz> porosity;
    };
    const std::array<Well, 4> wells{{
        {5, 7, {0.12, 0.13, 0.15}}, {28, 7, {0.21, 0.22, 0.20}},
        {13, 18, {0.16, 0.18, 0.17}}, {30, 19, {0.14, 0.15, 0.13}}
    }};
    std::vector<sgs::CellData> hard;
    std::vector<bool> is_well(nx * ny * nz);
    for (const auto& well : wells) {
        for (std::size_t k = 0; k < nz; ++k) {
            const auto cell = grid.index(well.i, well.j, k);
            hard.push_back({cell, well.porosity[k]});
            is_well[cell] = true;
        }
    }

    // Independent reference population for this exercise, already at cell support.
    const auto scores = sgs::NormalScores::fit({
        0.08, 0.10, 0.12, 0.13, 0.14, 0.15, 0.15, 0.16, 0.16, 0.17,
        0.17, 0.18, 0.18, 0.19, 0.20, 0.21, 0.22, 0.23, 0.25
    });
    const sgs::Ellipsoid ranges{{300, 105, 6}, 65, 0, 0};
    const sgs::Covariance model{0.03, {{sgs::Kernel::spherical, 0.97, ranges}}};
    sgs::Options options;
    options.search = sgs::Ellipsoid{{400, 160, 8}, 65, 0, 0};
    options.max_neighbors = 16;
    options.kriging = sgs::Kriging::simple;
    options.seed = 17;
    const auto first = sgs::simulate(grid, model, options, hard, {}, &scores);
    options.seed = 18;
    const auto second = sgs::simulate(grid, model, options, hard, {}, &scores);

    std::cout << "i,j,k,x_m,y_m,z_m,is_well,phi_seed17,phi_seed18\n"
              << std::setprecision(17);
    for (std::size_t k = 0; k < nz; ++k) {
        for (std::size_t j = 0; j < ny; ++j) {
            for (std::size_t i = 0; i < nx; ++i) {
                const auto cell = grid.index(i, j, k);
                std::cout << i << ',' << j << ',' << k << ','
                          << 25 * i << ',' << 25 * j << ',' << 2 * k << ','
                          << is_well[cell] << ',' << first[cell] << ','
                          << second[cell] << '\n';
            }
        }
    }
    return std::cout ? 0 : 1;
}
