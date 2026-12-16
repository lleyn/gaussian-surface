#ifndef GAUSSIAN_SURFACE_DISTRIBUTION_HPP
#define GAUSSIAN_SURFACE_DISTRIBUTION_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

namespace gaussian_surface::marginal {

enum class Distribution { gaussian, empirical, normal };

struct Statistics {
    double mean, standard_deviation, minimum, maximum;
};

inline void require(bool valid, const char* message) {
    if (!valid) throw std::invalid_argument(message);
}

template<class Options>
inline void validate(const Options& options) {
    require(options.distribution == Distribution::gaussian ||
            options.distribution == Distribution::normal || options.distribution == Distribution::empirical,
            "Distribution: invalid distribution");
    require(options.distribution != Distribution::gaussian || (!options.minimum && !options.maximum),
            "Distribution: distribution bounds require normal or empirical mode");
}

inline Statistics statistics(const std::vector<double>& data) {
    require(!data.empty(), "Distribution: estimating a distribution requires control points");
    const auto ends = std::minmax_element(data.begin(), data.end());
    // Center before accumulating to retain small variations at large datums.
    long double sum = 0;
    for (double z : data) sum += static_cast<long double>(z) - data.front();
    const long double mean = data.front() + sum / data.size();
    long double norm = 0;
    for (double z : data) norm = std::hypot(norm, z - mean);
    const double sd = static_cast<double>(norm / std::sqrt(static_cast<long double>(data.size())));
    require(std::isfinite(mean) && std::isfinite(sd), "Distribution: statistics overflow");
    return {static_cast<double>(mean), sd, *ends.first, *ends.second};
}

// Both algorithms estimate Pearson correlation in their simulation space.
// Subtract a reference before centering to resolve small variations on a large datum.
inline double correlation(const std::vector<double>& x, const std::vector<double>& y) {
    require(x.size() == y.size() && x.size() >= 2, "Correlation requires at least two paired observations");
    long double mx = 0., my = 0.;
    for (std::size_t i = 0; i < x.size(); ++i) {
        mx += static_cast<long double>(x[i]) - x.front();
        my += static_cast<long double>(y[i]) - y.front();
    }
    mx /= x.size();
    my /= x.size();
    long double xx = 0., yy = 0., xy = 0.;
    for (std::size_t i = 0; i < x.size(); ++i) {
        const auto dx = static_cast<long double>(x[i]) - x.front() - mx;
        const auto dy = static_cast<long double>(y[i]) - y.front() - my;
        xx += dx*dx;
        yy += dy*dy;
        xy += dx*dy;
    }
    require(xx > 0. && yy > 0., "Correlation requires variation in both paired variables");
    const double rho = static_cast<double>(xy / (std::sqrt(xx) * std::sqrt(yy)));
    require(std::isfinite(rho), "Correlation overflow");
    return std::clamp(rho, -1., 1.);
}

class ScoreTransform {
    std::vector<double> values_, ranks_;
    double mean_ = 0., sd_ = 1.;
    double cdf_start_ = 0., mass_ = 1.;
    bool reflected_ = false, truncated_ = false;

    static double cdf(double z) { return 0.5 * std::erfc(-z / std::sqrt(2.)); }

    static double quantile(double p) {
        // Work in the smaller tail to avoid cancellation near probability one.
        if (p == 0.5) return 0.;
        const double tail = p < 0.5 ? p : 1. - p;
        double a = -39., b = 0.;
        for (int i = 0; i < 56; ++i) {
            const double mid = (a+b)*0.5;
            if (cdf(mid) < tail) a = mid;
            else b = mid;
        }
        return p < 0.5 ? a : -a;
    }

    static double blend(double a, double b, double t) {
        return (1.-t)*a + t*b;
    }

public:
    double lower = -std::numeric_limits<double>::infinity();
    double upper = std::numeric_limits<double>::infinity();

    template<class Options>
    ScoreTransform(const Options& opt, std::vector<double> data) {
        const bool empirical = opt.distribution == Distribution::empirical;
        const bool relative = (opt.minimum && opt.minimum_relative) || (opt.maximum && opt.maximum_relative);
        Statistics stats{};
        if (empirical || relative || opt.estimate_normal) stats = statistics(data);
        const auto bound = [&](double value, bool percent, bool low) {
            if (percent) {
                require(value >= 0., "Distribution: relative expansion must be nonnegative");
                const double margin = (stats.maximum - stats.minimum) * (value / 100.);
                value = low ? stats.minimum - margin : stats.maximum + margin;
            }
            require(std::isfinite(value), "Distribution: invalid distribution bound");
            return value;
        };
        if (opt.minimum) lower = bound(*opt.minimum, opt.minimum_relative, true);
        else if (empirical) lower = stats.minimum;
        if (opt.maximum) upper = bound(*opt.maximum, opt.maximum_relative, false);
        else if (empirical) upper = stats.maximum;
        require(lower <= upper, "Distribution: reversed distribution bounds");
        for (double z : data)
            require(z >= lower && z <= upper, "Distribution: observation outside distribution bounds");

        if (empirical) {
            std::sort(data.begin(), data.end());
            // A repeated value has a single score at the midpoint of its rank interval.
            for (std::size_t i = 0; i < data.size();) {
                std::size_t j = i+1;
                while (j < data.size() && data[j] == data[i]) ++j;
                values_.push_back(data[i]);
                ranks_.push_back((static_cast<double>(i) + static_cast<double>(j)) / (2.*data.size()));
                i = j;
            }
            return;
        }

        mean_ = opt.estimate_normal ? stats.mean : std::optional<double>(opt.mean).value_or(0.);
        sd_ = opt.estimate_normal ? stats.standard_deviation : opt.standard_deviation;
        require(std::isfinite(sd_) && sd_ >= 0., "Distribution: invalid standard deviation");
        if (sd_ == 0.) {
            require(mean_ >= lower && mean_ <= upper, "Distribution: constant mean outside bounds");
            for (double z : data) require(z == mean_, "Distribution: zero deviation conflicts with controls");
            return;
        }
        truncated_ = opt.minimum || opt.maximum;
        if (!truncated_) return;
        require(lower < upper, "Distribution: truncated normal requires a nonempty interval");
        // Reflect positive intervals into the left tail, including e.g. [9,10].
        reflected_ = lower > mean_;
        const double a = (lower-mean_)/sd_, b = (upper-mean_)/sd_;
        cdf_start_ = cdf(reflected_ ? -b : a);
        mass_ = cdf(reflected_ ? -a : b) - cdf_start_;
        require(mass_ > 0., "Distribution: unresolved truncated normal probability");
    }

    // Only observed quantities are passed through the forward transform.
    double forward(double z) const {
        if (!values_.empty()) {
            const auto it = std::lower_bound(values_.begin(), values_.end(), z);
            require(it != values_.end() && *it == z, "Distribution: empirical score requires a sample value");
            return quantile(ranks_[static_cast<std::size_t>(it - values_.begin())]);
        }
        if (sd_ == 0.) return 0.;
        const double score = (z - mean_) / sd_;
        if (!truncated_) return score;
        const double p = (cdf(reflected_ ? -score : score) - cdf_start_) / mass_;
        // Finite endpoint scores keep the kriging right-hand side finite.
        const double q = quantile(std::clamp(p, 1.e-15, 1.-1.e-15));
        return reflected_ ? -q : q;
    }

    double inverse(double score) const {
        if (!values_.empty()) {
            if (values_.size() == 1) return values_.front();
            const double p = cdf(score);
            const auto i = static_cast<std::size_t>(std::lower_bound(ranks_.begin(), ranks_.end(), p) - ranks_.begin());
            const double a = i ? ranks_[i-1] : 0.;
            const double b = i < ranks_.size() ? ranks_[i] : 1.;
            return std::clamp(blend(i ? values_[i-1] : lower, i < values_.size() ? values_[i] : upper,
                                    (p-a)/(b-a)), lower, upper);
        }
        if (!truncated_) return mean_ + sd_*score;
        const double p = cdf_start_ + mass_*cdf(reflected_ ? -score : score);
        const double q = quantile(p);
        return std::clamp(mean_ + sd_*(reflected_ ? -q : q), lower, upper);
    }
};

} // namespace gaussian_surface::marginal

#endif // GAUSSIAN_SURFACE_DISTRIBUTION_HPP
