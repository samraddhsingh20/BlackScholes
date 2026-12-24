#ifndef QUANT_ENGINE_AAD_PRICER_HPP
#define QUANT_ENGINE_AAD_PRICER_HPP

#include "aad_tape.hpp"
#include "contracts.hpp"
#include "volatility_surface.hpp"
#include "yield_curve.hpp"

#include <stdexcept>
#include <vector>

namespace quant {

/**
 * Black-Scholes-Merton written once for any number type. With Real = double it is a plain
 * scalar pricer; with Real = aad::Var<...> the same source line by line fills the tape.
 */
template <class Real>
Real black_scholes(const Real& S, const Real& K, const Real& T, const Real& r, const Real& q,
                   const Real& sigma, OptionType type) {
    using math::norm_cdf;
    using std::exp;
    using std::log;
    using std::sqrt;
    const Real w(type == OptionType::Call ? 1.0 : -1.0);
    const Real sd = sigma * sqrt(T);
    const Real d1 = (log(S / K) + (r - q) * T) / sd + Real(0.5) * sd;
    const Real d2 = d1 - sd;
    return w * (S * exp(-(q * T)) * norm_cdf(w * d1) - K * exp(-(r * T)) * norm_cdf(w * d2));
}

struct AadGreeks {
    double price;
    // First order, from the value part of the adjoints
    double delta, dual_delta, theta, rho, dividend_rho, vega;
    // Second order, d/dS of the row above, from the tangent part of the same adjoints
    double gamma, charm, vanna;
};

namespace detail {
inline void require_smooth_point(double S, double K, double T) {
    // At T = 0 the payoff has a kink and the derivatives do not exist.
    if (!(S > 0.0) || !(K > 0.0) || !(T > 0.0))
        throw std::invalid_argument("AAD Greeks need S > 0, K > 0 and T > 0.");
}
}  // namespace detail

// All Greeks above from one recording and one backward sweep.
inline AadGreeks aad_greeks(double S, double K, double T, double r, double q, double sigma,
                            OptionType type) {
    detail::require_smooth_point(S, K, T);
    if (!(sigma > 0.0)) throw std::invalid_argument("AAD Greeks need sigma > 0.");
    using aad::Dual;
    using Real = aad::Var<Dual>;
    auto& tape = aad::Tape<Dual>::active();
    tape.clear();

    const Real s = Real::input(Dual(S, 1.0));  // the tangent direction is spot
    const Real k = Real::input(K), t = Real::input(T), rate = Real::input(r);
    const Real div = Real::input(q), vol = Real::input(sigma);
    const Real price = black_scholes(s, k, t, rate, div, vol, type);
    tape.propagate(price.index());

    AadGreeks g{};
    g.price = price.value().v;
    g.delta = s.adjoint().v;
    g.dual_delta = k.adjoint().v;
    g.theta = -t.adjoint().v;
    g.rho = rate.adjoint().v;
    g.dividend_rho = div.adjoint().v;
    g.vega = vol.adjoint().v;
    g.gamma = s.adjoint().d;
    g.charm = -t.adjoint().d;
    g.vanna = vol.adjoint().d;
    return g;
}

struct MarketRisk {
    double price;
    double delta;
    std::vector<double> discount_nodes;  // dP / d(zero rate i)
    std::vector<double> dividend_nodes;  // dP / d(dividend yield i)
    std::vector<double> vol_nodes;       // dP / d(vol[tenor][strike]), row-major
};

/**
 * Bucketed risk: sensitivity to every quote on both curves and the whole surface, by
 * recording the interpolation as well as the pricing formula. This is where reverse mode
 * pays off: one sweep, however many quotes there are.
 */
inline MarketRisk aad_market_risk(double S, double K, double T, OptionType type,
                                  const YieldCurve& discount, const YieldCurve& dividend,
                                  const VolatilitySurface& surface) {
    detail::require_smooth_point(S, K, T);
    using Real = aad::Var<double>;
    auto& tape = aad::Tape<double>::active();
    tape.clear();

    const auto inputs = [](const std::vector<double>& xs) {
        std::vector<Real> out;
        out.reserve(xs.size());
        for (double x : xs) out.push_back(Real::input(x));
        return out;
    };
    const auto adjoints = [](const std::vector<Real>& xs) {
        std::vector<double> out;
        out.reserve(xs.size());
        for (const Real& x : xs) out.push_back(x.adjoint());
        return out;
    };

    const Real s = Real::input(S);
    const std::vector<Real> rates = inputs(discount.zero_rates());
    const std::vector<Real> divs = inputs(dividend.zero_rates());
    const std::vector<Real> vols = inputs(surface.vols());

    const Real price = black_scholes(s, Real(K), Real(T), discount.interpolate(rates, T),
                                     dividend.interpolate(divs, T), surface.interpolate(vols, T, K), type);
    tape.propagate(price.index());
    return {price.value(), s.adjoint(), adjoints(rates), adjoints(divs), adjoints(vols)};
}

}  // namespace quant

#endif  // QUANT_ENGINE_AAD_PRICER_HPP
