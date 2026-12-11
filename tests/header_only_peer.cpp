#include <Eigen/Core>
#include <pocketfft_hdronly.h>

#include <gaussian_surface/simulator.h>

#include <cstdint>
#include <vector>

namespace header_only_peer {

gaussian_surface::Surface generate(const gaussian_surface::Simulator& simulator,
                                   std::uint64_t seed) {
    return simulator.generate(seed);
}

gaussian_surface::Simulator makeSimulator(
    const gaussian_surface::Surface& surface,
    const std::vector<gaussian_surface::Point>& points,
    const gaussian_surface::CovarianceParameters& covariance) {
    return gaussian_surface::Simulator(surface, points, covariance);
}

} // namespace header_only_peer
