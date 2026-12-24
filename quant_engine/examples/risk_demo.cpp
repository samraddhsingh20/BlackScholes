// A worked example: price one option, get its Greeks and bucketed risk by AAD, then the
// American price of the same contract.
#include "aad_pricer.hpp"
#include "pde_solver.hpp"

#include <cstdio>

int main() {
    using namespace quant;
    const YieldCurve rates({0.5, 1.0, 2.0}, {0.040, 0.045, 0.050});
    const YieldCurve dividends({1.0}, {0.010});
    const VolatilitySurface surface({0.5, 1.0, 2.0}, {90, 100, 110},
                                    {{0.26, 0.22, 0.20}, {0.25, 0.22, 0.205}, {0.24, 0.22, 0.21}});
    const double S = 100, K = 104, T = 1.25;

    const double r = rates.get_rate(T), q = dividends.get_rate(T), vol = surface.get_volatility(T, K);
    std::printf("European put  S=%g K=%g T=%g   r=%.4f q=%.4f vol=%.4f\n\n", S, K, T, r, q, vol);

    const AadGreeks g = aad_greeks(S, K, T, r, q, vol, OptionType::Put);
    std::printf("One tape, one backward sweep\n  price %.6f\n  delta %.6f   gamma %.6f   vega %.6f\n"
                "  theta %.6f   rho %.6f   vanna %.6f   charm %.6f\n\n",
                g.price, g.delta, g.gamma, g.vega, g.theta, g.rho, g.vanna, g.charm);

    const MarketRisk m = aad_market_risk(S, K, T, OptionType::Put, rates, dividends, surface);
    std::printf("Rate risk by curve node (per unit)\n");
    for (std::size_t i = 0; i < m.discount_nodes.size(); ++i)
        std::printf("  %4.1fy %12.6f\n", rates.tenors()[i], m.discount_nodes[i]);
    std::printf("Vega by surface node (per unit), rows = maturity, columns = strike\n        ");
    for (double k : surface.strikes()) std::printf("%12.0f", k);
    for (std::size_t i = 0; i < surface.tenors().size(); ++i) {
        std::printf("\n  %4.1fy ", surface.tenors()[i]);
        for (std::size_t j = 0; j < surface.strikes().size(); ++j)
            std::printf("%12.6f", m.vol_nodes[i * surface.strikes().size() + j]);
    }

    const AmericanResult a = AmericanPDESolver::solve(S, K, T, OptionType::Put, rates, dividends, surface);
    std::printf("\n\nAmerican put on the same market\n  price %.6f = European %.6f + early-exercise premium %.6f\n"
                "  delta %.6f   gamma %.6f   exercise below S = %.2f today\n",
                a.price, a.european_closed_form, a.early_exercise_premium, a.delta, a.gamma, a.exercise_boundary);
}
