#ifndef QUANT_ENGINE_YIELD_CURVE_HPP
#define QUANT_ENGINE_YIELD_CURVE_HPP

#include <vector>
#include <algorithm>
#include <stdexcept>
#include <cmath>

namespace quant {

class YieldCurve {
private:
    std::vector<double> tenors_;     // Time to maturity in years (e.g., 0.083 for 1M, 1.0 for 1Y)
    std::vector<double> zero_rates_; // Continuously compounded zero rates

public:
    /**
     * Constructs a Yield Curve from market data points.
     */
    YieldCurve(const std::vector<double>& tenors, const std::vector<double>& zero_rates)
        : tenors_(tenors), zero_rates_(zero_rates) 
    {
        if (tenors_.size() != zero_rates_.size() || tenors_.empty()) {
            throw std::invalid_argument("Tenors and zero rates must be equal in size and non-empty.");
        }
        // Note: For absolute production safety, we would also verify tenors are strictly increasing.
    }

    /**
     * Linearly interpolates the zero rate for a given time to maturity (T).
     * Flat extrapolation is used for times outside the curve's provided nodes.
     */
    double get_rate(double T) const noexcept {
        // Flat extrapolation on the left
        if (T <= tenors_.front()) return zero_rates_.front();
        
        // Flat extrapolation on the right
        if (T >= tenors_.back())  return zero_rates_.back();

        // Binary search to find the correct interpolation interval [t0, t1]
        auto it = std::lower_bound(tenors_.begin(), tenors_.end(), T);
        std::size_t idx = std::distance(tenors_.begin(), it);

        double t0 = tenors_[idx - 1];
        double t1 = tenors_[idx];
        double r0 = zero_rates_[idx - 1];
        double r1 = zero_rates_[idx];

        // Linear interpolation formula
        return r0 + (r1 - r0) * ((T - t0) / (t1 - t0));
    }

    /**
     * Calculates the zero-coupon discount factor P(0, T).
     * This is the present value of $1 received at time T.
     */
    double get_discount_factor(double T) const noexcept {
        double r = get_rate(T);
        return std::exp(-r * T);
    }
};

} // namespace quant

#endif // QUANT_ENGINE_YIELD_CURVE_HPP