#ifndef QUANT_ENGINE_VOLATILITY_SURFACE_HPP
#define QUANT_ENGINE_VOLATILITY_SURFACE_HPP

#include "interpolation.hpp"
#include "math_utils.hpp"
#include "yield_curve.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace quant {

// Nodes at which the surface admits static arbitrage.
struct ArbitrageReport {
    std::size_t calendar_violations{0};   // total variance falls with maturity
    std::size_t butterfly_violations{0};  // call price is not convex in strike
    bool clean() const noexcept { return calendar_violations == 0 && butterfly_violations == 0; }
};

/**
 * Implied volatility on a (maturity, strike) grid, bilinear inside, flat outside.
 *
 * Bilinear interpolation is fast, local and never leaves the range of the quotes, but it
 * does not guarantee an arbitrage-free surface: the slope in strike jumps at each node,
 * and a downward jump implies a negative risk-neutral density there. check_arbitrage()
 * reports where that happens. It diagnoses; it does not repair.
 */
class VolatilitySurface {
public:
    VolatilitySurface(const std::vector<double>& tenors, const std::vector<double>& strikes,
                      const std::vector<std::vector<double>>& vol_matrix)
        : tenors_(tenors, "Volatility surface tenors"),
          strikes_(strikes, "Volatility surface strikes") {
        if (vol_matrix.size() != tenors_.size())
            throw std::invalid_argument("Volatility matrix needs one row per tenor.");
        vols_.reserve(tenors_.size() * strikes_.size());
        for (const auto& row : vol_matrix) {
            if (row.size() != strikes_.size())
                throw std::invalid_argument("Volatility matrix needs one column per strike.");
            for (double v : row) {
                if (!std::isfinite(v) || v <= 0.0)
                    throw std::invalid_argument("Volatilities must be finite and positive.");
                vols_.push_back(v);
            }
        }
    }

    static VolatilitySurface flat(double vol) { return VolatilitySurface({1.0}, {1.0}, {{vol}}); }

    double get_volatility(double T, double K) const noexcept { return interpolate(vols_, T, K); }

    template <class Real>
    Real interpolate(const std::vector<Real>& node_vols, double T, double K) const noexcept {
        const Bracket t = tenors_.locate(T);
        const Bracket k = strikes_.locate(K);
        const std::size_t n = strikes_.size();
        const Real early = node_vols[t.lo * n + k.lo] * (1.0 - k.w) + node_vols[t.lo * n + k.hi] * k.w;
        const Real late = node_vols[t.hi * n + k.lo] * (1.0 - k.w) + node_vols[t.hi * n + k.hi] * k.w;
        return early * (1.0 - t.w) + late * t.w;
    }

    /**
     * Calendar: total variance sigma^2 T must not fall along constant forward moneyness.
     * Butterfly: the undiscounted call must be convex in strike at each quoted strike,
     * tested with strikes a small distance h either side, which is where the kink bites.
     */
    ArbitrageReport check_arbitrage(double spot, const YieldCurve& discount,
                                    const YieldCurve& dividend) const {
        if (!(spot > 0.0)) throw std::invalid_argument("Spot must be positive.");
        ArbitrageReport report;
        const auto forward = [&](double T) {
            return spot * std::exp((discount.get_rate(T) - dividend.get_rate(T)) * T);
        };
        const auto call = [&](double T, double K) {
            const double F = forward(T);
            const double sd = get_volatility(T, K) * std::sqrt(T);
            const double d1 = std::log(F / K) / sd + 0.5 * sd;
            return F * math::norm_cdf(d1) - K * math::norm_cdf(d1 - sd);
        };
        const auto& Ts = tenors_.nodes();
        const auto& Ks = strikes_.nodes();
        for (std::size_t i = 0; i < Ts.size(); ++i) {
            for (std::size_t j = 0; j < Ks.size(); ++j) {
                if (i + 1 < Ts.size()) {
                    const double K_next = Ks[j] * forward(Ts[i + 1]) / forward(Ts[i]);
                    const double v0 = get_volatility(Ts[i], Ks[j]);
                    const double v1 = get_volatility(Ts[i + 1], K_next);
                    if (v1 * v1 * Ts[i + 1] < v0 * v0 * Ts[i] - 1e-12) ++report.calendar_violations;
                }
                if (j > 0 && j + 1 < Ks.size()) {
                    const double h = 0.01 * std::min(Ks[j] - Ks[j - 1], Ks[j + 1] - Ks[j]);
                    const double fly =
                        call(Ts[i], Ks[j] - h) - 2.0 * call(Ts[i], Ks[j]) + call(Ts[i], Ks[j] + h);
                    if (fly < -1e-12 * spot) ++report.butterfly_violations;
                }
            }
        }
        return report;
    }

    const std::vector<double>& tenors() const noexcept { return tenors_.nodes(); }
    const std::vector<double>& strikes() const noexcept { return strikes_.nodes(); }
    const std::vector<double>& vols() const noexcept { return vols_; }  // row-major: [tenor][strike]

private:
    Axis tenors_;
    Axis strikes_;
    std::vector<double> vols_;
};

}  // namespace quant

#endif  // QUANT_ENGINE_VOLATILITY_SURFACE_HPP
