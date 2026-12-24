#ifndef QUANT_ENGINE_YIELD_CURVE_HPP
#define QUANT_ENGINE_YIELD_CURVE_HPP

#include "interpolation.hpp"

#include <cmath>
#include <stdexcept>
#include <vector>

namespace quant {

/**
 * Continuously compounded zero rates, linear in maturity between nodes and flat outside.
 * The zero rate is a continuous function of T. The instantaneous forward
 * f(T) = z(T) + T z'(T) jumps at each node, which is the known cost of this scheme.
 */
class YieldCurve {
public:
    YieldCurve(const std::vector<double>& tenors, const std::vector<double>& zero_rates)
        : axis_(tenors, "Yield curve tenors"), zero_rates_(zero_rates) {
        if (zero_rates_.size() != axis_.size())
            throw std::invalid_argument("Tenors and zero rates must have the same size.");
        for (double z : zero_rates_)
            if (!std::isfinite(z)) throw std::invalid_argument("Zero rates must be finite.");
    }

    static YieldCurve flat(double rate) { return YieldCurve({1.0}, {rate}); }

    double get_rate(double T) const noexcept { return interpolate(zero_rates_, T); }

    double get_discount_factor(double T) const noexcept { return std::exp(-get_rate(T) * T); }

    // Average forward rate over [t1, t2]: the rate that makes DF(t2) = DF(t1) * exp(-f (t2 - t1)).
    double get_forward_rate(double t1, double t2) const {
        if (!(t2 > t1) || t1 < 0.0) throw std::invalid_argument("Forward rate needs 0 <= t1 < t2.");
        return (get_rate(t2) * t2 - get_rate(t1) * t1) / (t2 - t1);
    }

    // Generic in the node type, so the AAD tape can differentiate through the interpolation.
    template <class Real>
    Real interpolate(const std::vector<Real>& node_values, double T) const noexcept {
        const Bracket b = axis_.locate(T);
        return node_values[b.lo] * (1.0 - b.w) + node_values[b.hi] * b.w;
    }

    const std::vector<double>& tenors() const noexcept { return axis_.nodes(); }
    const std::vector<double>& zero_rates() const noexcept { return zero_rates_; }

private:
    Axis axis_;
    std::vector<double> zero_rates_;
};

}  // namespace quant

#endif  // QUANT_ENGINE_YIELD_CURVE_HPP
