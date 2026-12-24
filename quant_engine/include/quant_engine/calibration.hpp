#ifndef QUANT_ENGINE_CALIBRATION_HPP
#define QUANT_ENGINE_CALIBRATION_HPP

#include "aad_pricer.hpp"
#include "pde_solver.hpp"
#include "yield_curve.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

// From market quotes to model inputs: par yields to a zero curve, option prices to volatilities.

namespace quant {

/// Price per unit face of a bond paying coupon/2 every half year, counted back from maturity.
inline double coupon_bond_price(const YieldCurve& curve, double maturity, double coupon) {
    double price = curve.get_discount_factor(maturity);
    const int payments = static_cast<int>(std::ceil(2.0 * maturity - 1e-9));
    for (int k = 0; k < payments; ++k)
        price += 0.5 * coupon * curve.get_discount_factor(maturity - 0.5 * k);
    return price;
}

/**
 * Bootstraps zero rates from US Treasury par yields.
 *
 * Up to six months the quote is a simple yield: DF = 1 / (1 + y T). Beyond that it is the
 * coupon at which a semiannual bond is worth par. Working outwards one maturity at a time,
 * the only unknown is the newest zero rate; earlier coupons are discounted on the part of
 * the curve already built, and coupons between the last two nodes by the same linear
 * interpolation the finished curve uses. The result therefore reprices every input to par.
 */
inline YieldCurve bootstrap_par_curve(const std::vector<double>& maturities, const std::vector<double>& par_yields) {
    if (maturities.empty() || maturities.size() != par_yields.size())
        throw std::invalid_argument("Need one par yield per maturity.");
    std::vector<double> nodes, zeros;
    for (std::size_t i = 0; i < maturities.size(); ++i) {
        const double T = maturities[i], y = par_yields[i];
        if (!(T > 0.0) || !std::isfinite(y) || 1.0 + y * T <= 0.0)
            throw std::invalid_argument("Par curve needs positive maturities and finite yields.");
        nodes.push_back(T);
        zeros.push_back(T <= 0.5 ? std::log1p(y * T) / T : y);
        if (T <= 0.5) continue;
        if (std::fabs(2.0 * T - std::round(2.0 * T)) > 1e-9)
            throw std::invalid_argument("Maturities beyond six months must be whole half years.");
        const auto excess = [&](double z) {
            zeros.back() = z;
            return coupon_bond_price(YieldCurve(nodes, zeros), T, y) - 1.0;
        };
        double z0 = y - 1e-3, z1 = y, f0 = excess(z0), f1 = excess(z1);
        for (int k = 0; k < 50 && std::fabs(f1) > 1e-15 && f1 != f0; ++k) {  // secant
            const double z2 = z1 - f1 * (z1 - z0) / (f1 - f0);
            z0 = z1; f0 = f1;
            z1 = z2; f1 = excess(z1);
        }
        if (!(std::fabs(f1) < 1e-12)) throw std::runtime_error("Par curve bootstrap did not converge.");
    }
    return YieldCurve(nodes, zeros);
}

namespace detail {

/**
 * Solves price(sigma) = target for an increasing price(). Newton steps use the given vega,
 * which may be approximate; a bracket is kept, and any step that leaves it becomes a bisection.
 * Returns NaN if no volatility in [0.1%, 500%] reproduces the target.
 */
template <class Price, class Vega>
double solve_volatility(Price&& price, Vega&& vega, double target, double guess, double tolerance) {
    double low = 1e-3, high = 5.0;
    if (!(target >= price(low)) || !(target <= price(high))) return std::numeric_limits<double>::quiet_NaN();
    double sigma = std::clamp(guess, low, high);
    for (int i = 0; i < 100; ++i) {
        const double error = price(sigma) - target;
        if (std::fabs(error) <= tolerance) return sigma;
        (error > 0.0 ? high : low) = sigma;
        if (high - low < 1e-14) return sigma;
        const double newton = sigma - error / vega(sigma);
        sigma = newton > low && newton < high ? newton : 0.5 * (low + high);  // also handles NaN
    }
    return sigma;
}

inline double black_scholes_vega(double S, double K, double T, double r, double q, double sigma) {
    const double sd = sigma * std::sqrt(T);
    const double d1 = (std::log(S / K) + (r - q) * T) / sd + 0.5 * sd;
    return S * std::exp(-q * T) * math::norm_pdf(d1) * std::sqrt(T);
}

}  // namespace detail

/// Black-Scholes implied volatility. NaN when the price is outside the no-arbitrage range.
inline double implied_volatility(double price, double S, double K, double T, double r, double q, OptionType type) {
    detail::require_smooth_point(S, K, T);
    // Start at the volatility of maximum vega (Manaster and Koehler), from which Newton converges.
    const double guess = std::max(0.05, std::sqrt(2.0 * std::fabs(std::log(S / K) + (r - q) * T) / T));
    return detail::solve_volatility(
        [&](double v) { return black_scholes(S, K, T, r, q, v, type); },
        [&](double v) { return detail::black_scholes_vega(S, K, T, r, q, v); }, price, guess, 1e-13 * S);
}

/**
 * Volatility at which the American solver reproduces a quoted American price. Starts from the
 * European implied volatility and uses the European vega for the steps: the premium depends
 * only weakly on volatility, so a few PDE solves are enough. NaN at or below intrinsic value,
 * where immediate exercise is optimal and the price says nothing about volatility.
 */
inline double american_implied_volatility(double price, double S, double K, double T, double r, double q,
                                          OptionType type, const PdeSettings& settings = {}) {
    detail::require_smooth_point(S, K, T);
    const double intrinsic = std::max(0.0, (type == OptionType::Call ? 1.0 : -1.0) * (S - K));
    if (!(price > intrinsic + 1e-9 * S)) return std::numeric_limits<double>::quiet_NaN();
    const double european = implied_volatility(price, S, K, T, r, q, type);
    return detail::solve_volatility(
        [&](double v) { return AmericanPDESolver::solve(S, K, T, r, q, v, type, settings).price; },
        [&](double v) { return detail::black_scholes_vega(S, K, T, r, q, v); }, price,
        std::isfinite(european) ? european : 0.3, 1e-7 * S);
}

}  // namespace quant

#endif  // QUANT_ENGINE_CALIBRATION_HPP
